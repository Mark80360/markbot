"""``markbot gateway`` group: background gateway lifecycle.

Provides start / stop / restart / status subcommands plus the
foreground run loop extracted from ``markbot.cli.commands``.
"""
from __future__ import annotations

import asyncio
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import typer

from markbot import __logo__
from markbot.cli.daemon import (
    RESTART_MARKER_FRESH_S,
    RESTART_POLL_INTERVAL_S,
    _gateway_paths,
    consume_restart_marker,
    consume_restart_sentinel,
    is_process_running,
    read_pid,
    read_restart_sentinel,
    remove_pid,
    rotate_stale_gateway_log,
    spawn_detached_restarter,
    start_daily_log_rotation,
    start_daemon,
    terminate_process,
    write_gateway_params,
    write_restart_marker,
)
from markbot.cli.runtime import make_provider
from markbot.cli.ui import console, make_section_helpers, markbot_banner
from markbot.config.paths import get_cron_dir
from markbot.utils.helpers import sync_workspace_templates

app = typer.Typer(
    name="gateway",
    help="Manage the markbot gateway service (start/stop/restart/status).",
)


@app.command("start")
def start(
    port: int = typer.Option(18790, "--port", "-p", help="Gateway port"),
    workspace: str | None = typer.Option(None, "--workspace", "-w", help="Workspace directory"),
    config: str | None = typer.Option(None, "--config", "-c", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    daemon: bool = typer.Option(True, "--daemon/--foreground", "-d", help="Run as daemon (background)"),
):
    """Start the Markbot gateway service."""
    markbot_banner()

    existing_pid = read_pid()
    if existing_pid and is_process_running(existing_pid):
        console.print(f"[yellow]Gateway is already running (PID: {existing_pid})[/yellow]")
        console.print("Use [cyan]markbot gateway stop[/cyan] to stop it first.")
        raise typer.Exit(1)

    # Pre-flight: detect port conflicts before spawning the daemon so we
    # don't leave a stale PID file behind.
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
    except OSError:
        console.print(
            f"[red]✗ Port {port} is already in use.[/red] "
            "Stop the other process or use [cyan]--port[/cyan] to pick a different one."
        )
        raise typer.Exit(1)
    finally:
        probe.close()

    if daemon:
        start_daemon(port, workspace, config, verbose)
    else:
        run_gateway_foreground(port, workspace, config, verbose)


def run_gateway_foreground(port: int, workspace: str | None, config: str | None, verbose: bool) -> None:
    """Run the gateway in foreground mode."""
    import sys

    from loguru import logger

    from markbot.config.loader import load_config
    from markbot.log.core import setup_logging
    from markbot.runtime import GATEWAY_FEATURES, build_runtime

    # Detect daemon mode: stderr has been redirected to the log file
    # (via os.dup2 on Unix or subprocess redirection on Windows).  In
    # this mode we use stderr as the sole loguru sink and disable Rich
    # colour output so no raw ANSI codes leak into the log file.
    stderr_is_log = not sys.stderr.isatty()
    if stderr_is_log:
        console.no_color = True
        # Daemon mode: stdout/stderr point at gateway.log.  Rotate a
        # previous-day log left over from a direct --foreground launch
        # (``gateway start`` already did this in the parent) and start
        # the midnight watcher that renames gateway.log to <date>.log.
        rotate_stale_gateway_log()
        start_daily_log_rotation()

    setup_logging(
        verbose=verbose,
        log_file=_gateway_paths()["log_file"],
        stderr_is_log=stderr_is_log,
    )

    config_path_str = config
    config_path = Path(config) if config else None
    config = load_config(config_path)
    if workspace:
        config.agents.defaults.workspace = workspace

    # Persist startup params so the detached restarter (used during
    # agent self-restart) can relaunch the gateway with the same
    # arguments.  See markbot.cli.daemon.spawn_detached_restarter.
    write_gateway_params(
        port=port,
        workspace=workspace,
        config=config_path_str,
        verbose=verbose,
    )

    # If the previous gateway instance left a restart marker (i.e. it
    # shut down via the sentinel path), record the timestamp so the
    # bootstrap layer can inject a "you were restarted mid-task" hint
    # into the next session's context.  We use an environment variable
    # rather than a module-level flag so the value is visible to the
    # ``SessionBootstrap`` instance owned by ``AgentLoop`` without
    # introducing a new import-time dependency between those layers.
    marker = consume_restart_marker()
    if marker and "written_at" in marker:
        import os as _os
        _os.environ["MARKBOT_LAST_RESTART_AT"] = str(marker["written_at"])
        if marker.get("reason"):
            _os.environ["MARKBOT_LAST_RESTART_REASON"] = str(marker["reason"])
        logger.info(
            "Gateway restarted (marker reason={}, age={:.1f}s); "
            "bootstrap will inject resume hint for fresh sessions within {}s",
            marker.get("reason") or "unspecified",
            time.time() - float(marker["written_at"]),
            RESTART_MARKER_FRESH_S,
        )

    console.print(f"{__logo__} Starting MarkBot gateway on port {port}...")

    sync_workspace_templates(config.workspace_path)

    # Full gateway profile: channels + cron runner + heartbeat + dream + curator.
    # Process lifecycle (daemon, sentinel, asyncio race) stays here.
    runtime = build_runtime(config, GATEWAY_FEATURES, make_provider=make_provider)
    agent = runtime.agent
    channels = runtime.channels
    cron = runtime.cron
    heartbeat = runtime.heartbeat
    hb_cfg = config.gateway.heartbeat

    if channels is None:
        raise RuntimeError("GATEWAY_FEATURES requires ChannelManager")

    if channels.enabled_channels:
        console.print(f"[green]✓[/green] Channels enabled: {', '.join(channels.enabled_channels)}")
    else:
        console.print("[yellow]Warning: No channels enabled[/yellow]")

    if cron is not None:
        cron_status = cron.status()
        if cron_status["jobs"] > 0:
            console.print(f"[green]✓[/green] Cron: {cron_status['jobs']} scheduled jobs")

    if heartbeat is not None:
        console.print(f"[green]✓[/green] Heartbeat: every {hb_cfg.interval_s}s")

    async def run():
        # Top-level task handles; initialised to None so the finally
        # block below can safely reference them even if setup fails
        # before they're created.
        sentinel_task = None
        agent_task = None
        channels_task = None
        try:
            await runtime.start_cron()

            # Dream is system-triggered only.  The is_busy_fn guard
            # ensures it never fires while a conversation is in
            # progress (requirement: no concurrent dream + chat).
            dream_service = await runtime.start_dream()
            if dream_service is not None:
                console.print(
                    f"[green]✓[/green] Dream: cron={config.tools.memory.dream_cron}"
                )

            await runtime.start_heartbeat()

            curator = await runtime.start_curator(interval_hours=6)
            if curator is not None:
                console.print("[green]✓[/green] Skill curator: interval=6h")

            # Clear any stale sentinel from a previous run before
            # starting the watcher — otherwise a leftover sentinel
            # would trigger an immediate self-restart loop.
            consume_restart_sentinel()

            async def _sentinel_watcher():
                """Poll for a restart sentinel and trigger graceful shutdown."""
                while True:
                    await asyncio.sleep(RESTART_POLL_INTERVAL_S)
                    payload = read_restart_sentinel()
                    if payload is not None:
                        return payload

            sentinel_task = asyncio.create_task(_sentinel_watcher())
            agent_task = asyncio.create_task(agent.run())
            channels_task = asyncio.create_task(channels.start_all())

            # Race the main loop against the sentinel watcher.  If the
            # sentinel wins we trigger graceful shutdown; if the agent
            # loop crashes unexpectedly we restart it instead of taking
            # the entire gateway offline.
            shutdown = False
            while not shutdown:
                done, pending = await asyncio.wait(
                    [t for t in (agent_task, channels_task, sentinel_task)
                     if t is not None and not t.done()],
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if sentinel_task is not None and sentinel_task in done and not sentinel_task.cancelled():
                    payload = sentinel_task.result()
                    if payload:
                        mode = payload.get("mode", "restart")
                        reason = payload.get("reason") or "unspecified"
                        old_pid = read_pid()
                        restarter_pid = None
                        if mode == "restart":
                            restarter_pid = spawn_detached_restarter(payload, old_pid)
                            try:
                                write_restart_marker(reason=reason)
                            except Exception:
                                pass
                            logger.info(
                                    "Restart sentinel detected (reason={}); detached "
                                    "restarter spawned (pid={}), initiating graceful shutdown",
                                    reason,
                                    restarter_pid,
                            )
                        else:
                            logger.info(
                                    "Stop sentinel detected (reason={}); initiating "
                                    "graceful shutdown (no restarter will be spawned)",
                                    reason,
                            )
                        agent.stop()
                        try:
                            await asyncio.wait_for(agent_task, timeout=10.0)
                        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                            pass
                    shutdown = True
                elif agent_task is not None and agent_task in done and not agent_task.cancelled():
                    # Agent loop crashed outside of a sentinel-triggered
                    # shutdown.  Restart it — a single agent crash should
                    # not take channels, cron, and heartbeats offline.
                    exc = agent_task.exception()
                    if exc is not None:
                        logger.exception(
                            "AgentLoop.run() exited with exception (will restart): {}",
                            exc,
                        )
                        console.print(
                            f"[yellow]⚠ Agent loop crashed ({type(exc).__name__}), restarting...[/yellow]"
                        )
                    else:
                        logger.warning(
                            "AgentLoop.run() exited cleanly outside of sentinel path; restarting"
                        )
                        console.print(
                            "[yellow]⚠ Agent loop exited unexpectedly, restarting...[/yellow]"
                        )
                    agent_task = asyncio.create_task(agent.run())
                    # Loop back to wait again — only break on sentinel.
                else:
                    # channels_task completed (crash or clean exit).
                    # Without channels the gateway can't receive messages,
                    # so shut down — the finally block handles cleanup.
                    if channels_task is not None and not channels_task.cancelled():
                        exc = channels_task.exception()
                        if exc is not None:
                            logger.exception(
                                "channels.start_all() exited with exception: {}", exc,
                            )
                        else:
                            logger.warning("channels.start_all() exited unexpectedly")
                    shutdown = True
        except KeyboardInterrupt:
            console.print("\nShutting down...")
        except Exception:
            import traceback
            console.print("\n[red]Error: Gateway crashed unexpectedly[/red]")
            console.print(traceback.format_exc())
        finally:
            # Cancel any still-running top-level tasks so the finally
            # block below can drain services cleanly.
            for t in [sentinel_task, agent_task, channels_task]:
                if t is not None and not t.done():
                    t.cancel()
            for t in [sentinel_task, agent_task, channels_task]:
                if t is None or t.done():
                    continue
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            await runtime.stop()

    asyncio.run(run())


@app.command("stop")
def stop(
    force: bool = typer.Option(False, "--force", "-f", help="Force kill the process"),
):
    """Stop the MarkBot gateway service."""
    markbot_banner()

    section, kv, divider = make_section_helpers()

    console.print()

    pid = read_pid()
    if not pid:
        section("Status", "yellow")
        console.print("  [yellow]○ Gateway is not running (no PID file found)[/yellow]")
        divider()
        console.print()
        raise typer.Exit(0)

    if not is_process_running(pid):
        remove_pid()
        section("Status", "yellow")
        console.print("  [yellow]○ Gateway is not running (stale PID file removed)[/yellow]")
        divider()
        console.print()
        raise typer.Exit(0)

    section("Status", "cyan")
    kv("State", f"[bold cyan]● STOPPING[/bold cyan] (PID: {pid})")
    kv("Action", "Force kill" if force else "Graceful terminate")
    console.print()

    if terminate_process(pid, force):
        remove_pid()
        section("Status", "green")
        kv("State", "[bold green]● STOPPED[/bold green]")
        divider()
        console.print()
        raise typer.Exit(0)

    section("Status", "red")
    kv("State", "[bold red]● FAILED[/bold red]")
    console.print("  [yellow]Gateway did not stop gracefully. Use --force to kill it.[/yellow]")
    divider()
    console.print()
    raise typer.Exit(1)


@app.command("restart")
def restart(
    port: int = typer.Option(18790, "--port", "-p", help="Gateway port"),
    workspace: str | None = typer.Option(None, "--workspace", "-w", help="Workspace directory"),
    config: str | None = typer.Option(None, "--config", "-c", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    force: bool = typer.Option(False, "--force", "-f", help="Force kill before restart"),
):
    """Restart the Markbot gateway service."""
    markbot_banner()

    section, kv, divider = make_section_helpers()

    console.print()

    pid = read_pid()

    if pid and is_process_running(pid):
        section("Stop", "cyan")
        kv("PID", str(pid))
        kv("Action", "Force kill" if force else "Graceful terminate")
        divider()

        if terminate_process(pid, force):
            remove_pid()
            section("Stop", "green")
            kv("State", "[bold green]● STOPPED[/bold green]")
            divider()
        else:
            remove_pid()
            section("Stop", "red")
            kv("State", "[bold red]● FAILED[/bold red]")
            console.print("  [red]Gateway did not stop gracefully. Use --force to kill it.[/red]")
            divider()
            raise typer.Exit(1)
    else:
        if pid:
            remove_pid()
        section("Stop", "yellow")
        console.print("  [yellow]○ Gateway was not running[/yellow]")
        divider()

    start_daemon(port, workspace, config, verbose)


@app.command("status")
def status():
    """Check the status of the MarkBot gateway service."""
    from rich.text import Text

    from markbot.config.loader import load_config

    markbot_banner()

    config = load_config()
    workspace = config.workspace_path

    # ── Gather all data ─────────────────────────────────────────────────────
    pid = read_pid()
    running = False
    proc = None
    if pid:
        running = is_process_running(pid)
        if running:
            try:
                import psutil
                proc = psutil.Process(pid)
            except Exception:
                proc = None

    _has_psutil = False
    cpu_cores = cpu_logical = cpu_pct = 0
    mem_used_gb = mem_total_gb = mem_pct = 0
    try:
        import psutil as _ps
        _has_psutil = True
        cpu_cores = _ps.cpu_count(logical=False) or 0
        cpu_logical = _ps.cpu_count(logical=True) or 0
        cpu_pct = _ps.cpu_percent(interval=0.1)
        mem = _ps.virtual_memory()
        mem_total_gb = mem.total / (1024**3)
        mem_used_gb = mem.used / (1024**3)
        mem_pct = mem.percent
    except Exception:
        pass

    enabled_channels = []
    channels_config = config.channels
    if channels_config:
        for ch in ["feishu", "email", "dingtalk", "weixin", "qq"]:
            sec = getattr(channels_config, ch, None)
            if sec is None:
                continue
            if isinstance(sec, dict) and sec.get("enabled"):
                enabled_channels.append(ch)
            elif hasattr(sec, "enabled") and getattr(sec, "enabled"):
                enabled_channels.append(ch)

    cron_jobs = active_jobs = 0
    cron_path = get_cron_dir(workspace) / "jobs.json"
    if cron_path.exists():
        try:
            data = json.loads(cron_path.read_text())
            jobs = data.get("jobs", [])
            cron_jobs = len(jobs)
            active_jobs = sum(1 for j in jobs if j.get("enabled", True))
        except Exception:
            pass

    log_exists = _gateway_paths()["log_file"].exists()
    log_size_kb = 0.0
    log_mtime = ""
    if log_exists:
        _log_file = _gateway_paths()["log_file"]
        log_size_kb = _log_file.stat().st_size / 1024
        log_mtime = datetime.fromtimestamp(_log_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")

    mcp_count = len(config.tools.mcp_servers) if config.tools.mcp_servers else 0

    # ─ Skills ──────────────────────────────────────────────────────────────
    from markbot.skills.core.loader import SkillLoader
    skill_loader = SkillLoader(workspace)
    all_skills = skill_loader.load_all()
    skill_count = len(all_skills)

    def dir_info(path: Path, pattern="*") -> str:
        if not path.exists():
            return "[red]✗[/red] missing"
        count = len(list(path.glob(pattern)))
        size_kb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024
        return f"[green]✓[/green] {count} files ({size_kb:.0f} KB)"

    ws_raw = str(workspace)
    home_str = str(Path.home())
    if ws_raw.startswith(home_str + "/"):
        ws_str = "~" + ws_raw[len(home_str):]
    else:
        ws_str = ws_raw

    # ── Render ─────────────────────────────────────────────────────────────
    console.print()

    section, kv, divider = make_section_helpers()

    # ─ Process ──────────────────────────────────────────────────────────────
    section("Process", "green" if running else "red")
    if running and proc:
        try:
            uptime = datetime.now() - datetime.fromtimestamp(proc.create_time())
            days, r = divmod(uptime.seconds, 3600)
            hours, minutes = divmod(r, 60)
            uptime_str = f"{days}d {hours}h {minutes}m" if days else f"{hours}h {minutes}m"
            line = Text.from_markup(f"  [bold green]●  RUNNING[/bold green]   [dim]PID {pid}  |  Uptime {uptime_str}[/dim]")
        except Exception:
            line = Text.from_markup(f"  [bold green]●  RUNNING[/bold green]   [dim]PID {pid}  |  (psutil error)[/dim]")
    elif running:
        line = Text.from_markup(f"  [bold green]●  RUNNING[/bold green]   [dim]PID {pid}  |  (psutil not installed)[/dim]")
    else:
        line = Text.from_markup("  [bold red]●  STOPPED[/bold red]   [dim]Gateway is not running[/dim]")
    console.print(line)

    divider()

    # ─ System ────────────────────────────────────────────────────────────────
    section("System", "cyan")
    kv("OS", f"{platform.system()} {platform.release()}")
    kv("Python", platform.python_version())
    kv("Hostname", platform.node())
    if _has_psutil:
        kv("CPU", f"{cpu_cores} cores / {cpu_logical} logical  |  {cpu_pct:.0f}% used")
        kv("RAM", f"{mem_used_gb:.1f} / {mem_total_gb:.1f} GB  |  {mem_pct:.0f}% used")
    else:
        console.print("  [dim]CPU & RAM metrics unavailable  (run: pip install psutil)[/dim]")

    divider()

    # ─ Workspace ─────────────────────────────────────────────────────────────
    section("Workspace", "blue")
    kv("Path", ws_str)
    kv("Memory", dir_info(workspace / "memory"))
    kv("Sessions", dir_info(workspace / "sessions", "*.jsonl"))
    kv("Cron", dir_info(get_cron_dir(workspace), "*.json"))

    divider()

    # ─ Runtime ───────────────────────────────────────────────────────────────
    section("Runtime", "magenta")
    if config.agents.defaults.model_chain:
        for i, model in enumerate(config.agents.defaults.model_chain):
            kv("Model Chain" if i == 0 else "", model)
    else:
        kv("Model Chain", "[not configured]")
    kv("Context Window", f"{config.agents.defaults.context_window_tokens} tokens")
    hb_on = config.gateway.heartbeat.enabled
    kv("Heartbeat", f"[green]●[/green] Enabled every {config.gateway.heartbeat.interval_s}s" if hb_on else "[yellow]○[/yellow] Disabled")
    kv("Channels", f"{len(enabled_channels)} Enabled  ({', '.join(enabled_channels) or 'none'})")
    kv("Cron Jobs", f"[yellow]{active_jobs}[/yellow] / {cron_jobs} Active")

    divider()

    # ─ Log File ──────────────────────────────────────────────────────────
    section("Log File", "yellow" if log_exists else "dim")
    if log_exists:
        kv("Path", str(_gateway_paths()["log_file"]))
        kv("Size", f"{log_size_kb:.1f} KB")
        kv("Modified", log_mtime)
    else:
        console.print(Text.from_markup("  [dim]No log file found[/dim]"))

    divider()

    # ─ Servers & Skills ────────────────────────────────────────────────────
    section("Servers & Skills", "cyan")
    kv("MCP Servers", str(mcp_count))
    kv("Skills", str(skill_count))

    divider()
    console.print()
