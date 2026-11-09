"""Daemon / pid-file helpers for the gateway and agent services.

Extracted from ``markbot.cli.commands``. Owns:

- pid-file location, read/write/cleanup
- cross-platform process liveness + termination
- foreground-to-daemon handoff (used by ``markbot gateway start``)
- restart sentinel coordination (agent self-restart support)

This module is public API surface (importable from other modules),
but its primary consumer is the ``markbot gateway`` group command.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import typer

from markbot.cli.ui import console, make_section_helpers

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROCESS_STOP_RETRIES = 10
PROCESS_STOP_WAIT_INTERVAL = 0.5
DAEMON_STARTUP_WAIT = 0.5

# ---------------------------------------------------------------------------
# Gateway / agent log + pid file locations
# ---------------------------------------------------------------------------
#
# Resolved lazily inside the helpers so the ``markbot.config.paths``
# import side-effects (creating the directories) only fire when needed.

def _gateway_paths():
    from markbot.config.paths import get_gateway_dir, get_logs_dir

    pid_dir = get_gateway_dir()
    return {
        "pid_dir": pid_dir,
        "pid_file": pid_dir / "gateway.pid",
        "log_file": pid_dir / "gateway.log",
        "agent_log_dir": get_logs_dir(),
        "agent_log_file": get_logs_dir() / "agent.log",
    }


# ---------------------------------------------------------------------------
# Daily gateway log rotation
# ---------------------------------------------------------------------------
#
# The gateway daemon's stdout/stderr point at ``gateway.log``.  To keep
# that file small and to preserve logs across restarts:
#
#   1. At startup, a ``gateway.log`` last written on a *previous* day is
#      renamed to ``<YYYY-MM-DD>.log`` and a fresh ``gateway.log`` is
#      opened in append mode (same-day restarts keep appending instead
#      of truncating).
#   2. While the daemon runs, a background watcher redirects stdout /
#      stderr via ``os.dup2`` just after midnight, renames the old log
#      to ``<YYYY-MM-DD>.log`` and reopens ``gateway.log``.
#   3. Dated logs older than ``LOG_RETENTION_DAYS`` are deleted.

LOG_ROTATION_CHECK_INTERVAL_S = 30.0
LOG_RETENTION_DAYS = 30
_DATED_LOG_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(_\d+)?\.log$")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _unique_dated_log_path(date_str: str) -> Path:
    """Return ``<date>.log`` in the gateway dir, adding a _N suffix if taken."""
    paths = _gateway_paths()
    candidate = paths["pid_dir"] / f"{date_str}.log"
    suffix = 1
    while candidate.exists():
        candidate = paths["pid_dir"] / f"{date_str}_{suffix}.log"
        suffix += 1
    return candidate


def _redirect_stdout_stderr(handle) -> None:
    """Point fds 1 and 2 at the given open file object."""
    os.dup2(handle.fileno(), 1)
    os.dup2(handle.fileno(), 2)


def rotate_stale_gateway_log() -> Path | None:
    """Rename a previous-day ``gateway.log`` to ``<date>.log`` at startup.

    Called before the daemon opens the log file for appending.  Returns
    the rename target, or None when there was nothing to rotate.
    """
    paths = _gateway_paths()
    log = paths["log_file"]
    try:
        if not log.exists() or log.stat().st_size == 0:
            return None
        mtime_date = datetime.fromtimestamp(log.stat().st_mtime).strftime("%Y-%m-%d")
        if mtime_date >= _today_str():
            return None
        target = _unique_dated_log_path(mtime_date)
        log.rename(target)
        return target
    except OSError:
        return None


def _rotate_active_gateway_log(date_str: str) -> Path | None:
    """Rotate ``gateway.log`` to ``<date>.log`` while the daemon is running.

    The daemon holds fds 1/2 on the log file, and Windows refuses to
    rename an open file — so stdout/stderr are first redirected to a
    temp file, the rename happens handle-free, and the fds are then
    pointed back at a fresh ``gateway.log``.  Lines written during that
    window are appended to the dated file afterwards.
    """
    paths = _gateway_paths()
    log = paths["log_file"]
    if not log.exists():
        return None

    tmp_path = paths["pid_dir"] / "gateway.log.rotating"
    try:
        tmp = open(tmp_path, "a", encoding="utf-8")
        _redirect_stdout_stderr(tmp)
        tmp.close()

        target = _unique_dated_log_path(date_str)
        log.rename(target)

        fresh = open(log, "a", encoding="utf-8")
        _redirect_stdout_stderr(fresh)
        fresh.close()

        # Fold anything written into the temp file during the redirect
        # window into the dated log, then clean up.
        try:
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                buffered = tmp_path.read_text(encoding="utf-8", errors="replace")
                with open(target, "a", encoding="utf-8") as dated:
                    dated.write(buffered)
            tmp_path.unlink()
        except OSError:
            pass
        return target
    except OSError:
        # Best-effort: make sure fds 1/2 point at *some* file again.
        try:
            fallback = open(log, "a", encoding="utf-8")
            _redirect_stdout_stderr(fallback)
            fallback.close()
        except OSError:
            pass
        return None


def cleanup_dated_gateway_logs() -> None:
    """Delete dated gateway logs older than ``LOG_RETENTION_DAYS`` days."""
    paths = _gateway_paths()
    cutoff = time.time() - LOG_RETENTION_DAYS * 86400
    try:
        for entry in paths["pid_dir"].iterdir():
            if not _DATED_LOG_RE.match(entry.name):
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()
            except OSError:
                continue
    except OSError:
        pass


def start_daily_log_rotation() -> None:
    """Start the background watcher that rotates ``gateway.log`` at midnight.

    Only meaningful in daemon mode, where stdout/stderr are redirected
    to the log file.  The watcher polls the wall clock; when the date
    changes it renames ``gateway.log`` to the day it was opened and
    reopens a fresh ``gateway.log``.  A same-day restart appends to the
    existing file, so the stored date stays accurate.
    """
    state = {"date": _today_str()}
    cleanup_dated_gateway_logs()

    def _watch() -> None:
        while True:
            time.sleep(LOG_ROTATION_CHECK_INTERVAL_S)
            try:
                today = _today_str()
                if today == state["date"]:
                    continue
                _rotate_active_gateway_log(state["date"])
                state["date"] = today
                cleanup_dated_gateway_logs()
            except Exception:
                # Never let the watcher take the daemon down.
                continue

    threading.Thread(target=_watch, name="gateway-log-rotator", daemon=True).start()


# ---------------------------------------------------------------------------
# Pid file helpers
# ---------------------------------------------------------------------------


def ensure_pid_dir() -> None:
    paths = _gateway_paths()
    paths["pid_dir"].mkdir(parents=True, exist_ok=True)


def read_pid() -> int | None:
    paths = _gateway_paths()
    if not paths["pid_file"].exists():
        return None
    try:
        return int(paths["pid_file"].read_text().strip())
    except (ValueError, OSError):
        return None


def write_pid(pid: int) -> None:
    ensure_pid_dir()
    paths = _gateway_paths()
    paths["pid_file"].write_text(str(pid))


def remove_pid() -> None:
    paths = _gateway_paths()
    if paths["pid_file"].exists():
        paths["pid_file"].unlink()


def is_process_running(pid: int) -> bool:
    """Check if a process is running (cross-platform)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if handle == 0:
                return False

            exit_code = wintypes.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                kernel32.CloseHandle(handle)
                return exit_code.value == 259  # STILL_ACTIVE

            kernel32.CloseHandle(handle)
            return True
        else:
            os.kill(pid, 0)
            return True
    except (OSError, ProcessLookupError):
        return False
    except Exception:
        return False


def terminate_process(pid: int, force: bool = False) -> bool:
    """Terminate a process by PID (cross-platform).

    Args:
        pid: Process ID to terminate.
        force: If True, use SIGKILL (Unix) or force terminate (Windows).
              If False, use SIGTERM (Unix) or graceful terminate (Windows).

    Returns:
        True if process was terminated successfully, False otherwise.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_TERMINATE = 0x0001
            handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)

            if handle == 0:
                return False

            exit_code = wintypes.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                if exit_code.value != 259:  # Not STILL_ACTIVE
                    kernel32.CloseHandle(handle)
                    return True

            kernel32.TerminateProcess(handle, 1 if force else 0)
            kernel32.CloseHandle(handle)
        else:
            if force:
                os.kill(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGTERM)

        for _ in range(PROCESS_STOP_RETRIES):
            time.sleep(PROCESS_STOP_WAIT_INTERVAL)
            if not is_process_running(pid):
                return True

        return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Daemon start (foreground -> background handoff)
# ---------------------------------------------------------------------------


def start_daemon(port: int, workspace: str | None, config_path: str | None, verbose: bool) -> None:
    """Start the gateway as a daemon process (cross-platform)."""
    from markbot.cli.groups.gateway import run_gateway_foreground

    ensure_pid_dir()
    # A previous-day gateway.log is renamed to <date>.log before we
    # open a fresh one; a same-day log stays and is appended to below.
    rotate_stale_gateway_log()
    paths = _gateway_paths()
    log_file_path = paths["log_file"]

    section, kv, divider = make_section_helpers()

    console.print()

    if sys.platform == "win32":
        # Windows: use subprocess
        cmd = [
            sys.executable, "-m", "markbot",
            "gateway", "start",
            "--port", str(port),
            "--foreground",
        ]

        if workspace:
            cmd.extend(["--workspace", workspace])
        if config_path:
            cmd.extend(["--config", config_path])
        if verbose:
            cmd.append("--verbose")

        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )

        with open(log_file_path, "a") as log_file:
            process = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
                cwd=str(Path.cwd()),
            )

        time.sleep(DAEMON_STARTUP_WAIT)

        if process.poll() is not None:
            section("Status", "red")
            console.print("  [red]✗[/red] Failed to start gateway daemon")
            console.print()
            raise typer.Exit(1)

        write_pid(process.pid)
        section("Status", "green")
        kv("State", "[bold green]● RUNNING[/bold green]")
        kv("PID", str(process.pid))
        divider()
        console.print()

    else:
        # Linux/Unix: use os.fork()
        pid = os.fork()
        if pid > 0:
            write_pid(pid)
            section("Status", "green")
            kv("State", "[bold green]● RUNNING[/bold green]")
            kv("PID", str(pid))
            kv("Log File", str(log_file_path))
            divider()
            console.print()
            return

        os.setsid()
        sys.stdin.close()
        ensure_pid_dir()
        with open(log_file_path, "a") as log_file:
            os.dup2(log_file.fileno(), sys.stdout.fileno())
            os.dup2(log_file.fileno(), sys.stderr.fileno())
        try:
            run_gateway_foreground(port, workspace, config_path, verbose)
        except Exception as e:
            print(f"Gateway failed: {e}", file=sys.stderr)
            sys.exit(1)


# ---------------------------------------------------------------------------
# Restart sentinel — coordination for agent self-restart
# ---------------------------------------------------------------------------
#
# Why a sentinel file rather than letting the agent's exec tool run
# ``markbot gateway restart`` directly:
#
#   When the agent invokes ``markbot gateway restart`` via the exec tool,
#   the restart process becomes a child of the gateway process.  On
#   Windows, ``TerminateProcess`` on the gateway drags the restart
#   child down with it (shared console / pipe), so the "start" leg of
#   the restart never executes — the gateway dies but nothing brings it
#   back.
#
# The sentinel decouples the two phases:
#   1. Agent writes a sentinel file containing the restarter params.
#   2. The gateway's foreground loop polls for the sentinel; on sight
#      it spawns a *detached* restarter process (independent process
#      group / new session) and then exits gracefully through its
#      normal finally block (channels drained, handoff saved, etc).
#   3. The detached restarter waits for the old PID to disappear,
#      then calls ``markbot gateway start`` to bring the gateway back.


RESTART_SENTINEL_FILENAME = "restart.sentinel"
GATEWAY_PARAMS_FILENAME = "gateway.params.json"
RESTART_MARKER_FILENAME = "restart.marker"
RESTART_POLL_INTERVAL_S = 1.0
RESTART_RESTARTER_WAIT_S = 2.0
RESTART_RESTARTER_MAX_WAIT_S = 30.0
# If a restart marker is younger than this many seconds, the bootstrap
# layer treats the next session as a "post-restart resume" and injects
# a system hint nudging the agent to confirm continuation of the
# interrupted task.
RESTART_MARKER_FRESH_S = 600.0  # 10 minutes


def restart_marker_path() -> Path:
    paths = _gateway_paths()
    return paths["pid_dir"] / RESTART_MARKER_FILENAME


def write_restart_marker(reason: str = "") -> Path:
    """Drop a marker so the next gateway start knows it followed a restart.

    The marker carries a timestamp; the bootstrap layer reads it on
    startup and, if fresh, injects a "you were restarted mid-task"
    system hint into the next session's context.
    """
    ensure_pid_dir()
    path = restart_marker_path()
    path.write_text(
        json.dumps({"reason": reason, "written_at": time.time()}),
        encoding="utf-8",
    )
    return path


def consume_restart_marker() -> dict | None:
    """Read and delete the restart marker, returning its payload (or None)."""
    path = restart_marker_path()
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        payload = None
    try:
        path.unlink()
    except OSError:
        pass
    return payload


def sentinel_path() -> Path:
    paths = _gateway_paths()
    return paths["pid_dir"] / RESTART_SENTINEL_FILENAME


def gateway_params_path() -> Path:
    paths = _gateway_paths()
    return paths["pid_dir"] / GATEWAY_PARAMS_FILENAME


def write_gateway_params(
    *,
    port: int,
    workspace: str | None,
    config: str | None,
    verbose: bool,
) -> Path:
    """Persist the gateway's startup parameters.

    The detached restarter reads this file to know how to relaunch the
    gateway with the same arguments as the original invocation.  Written
    once at gateway start, never modified during the run.
    """
    ensure_pid_dir()
    path = gateway_params_path()
    payload = {
        "port": port,
        "workspace": workspace,
        "config": config,
        "verbose": verbose,
        "written_at": time.time(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def read_gateway_params() -> dict | None:
    """Return the persisted gateway startup parameters, or None."""
    path = gateway_params_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_restart_sentinel(
    *,
    reason: str = "",
    mode: str = "restart",
) -> Path:
    """Create a sentinel file instructing the gateway to self-restart.

    The sentinel only carries a reason/mode/timestamp; the actual restart
    parameters are read from ``gateway.params.json`` (written once at
    gateway start).  This keeps the writer side trivial — e.g. the
    exec tool interceptor doesn't need to know the gateway's port or
    workspace.

    ``mode`` is either ``"restart"`` (default — a detached restarter
    will bring the gateway back) or ``"stop"`` (gateway stays down
    after graceful shutdown).
    """
    ensure_pid_dir()
    path = sentinel_path()
    payload = {
        "mode": mode,
        "reason": reason,
        "written_at": time.time(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def read_restart_sentinel() -> dict | None:
    """Return the sentinel payload, or None if no sentinel is present."""
    path = sentinel_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def consume_restart_sentinel() -> dict | None:
    """Atomically read and delete the sentinel, returning its payload."""
    path = sentinel_path()
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        payload = None
    try:
        path.unlink()
    except OSError:
        pass
    return payload


def spawn_detached_restarter(payload: dict | None, old_pid: int | None) -> int | None:
    """Spawn a detached process that restarts the gateway after old_pid exits.

    The restarter is detached so it survives the gateway's death.  Its
    job is simple: poll old_pid, wait for it to disappear, then invoke
    ``markbot gateway start`` with the original parameters (read from
    ``gateway.params.json`` written at gateway start; the optional
    ``payload`` argument overrides those params if provided).

    Returns the restarter PID on success, None on failure.
    """
    # Prefer explicit override payload; fall back to the persisted params.
    if payload and "port" in payload:
        params = payload
    else:
        params = read_gateway_params() or {}
    port = params.get("port", 18790)
    workspace = params.get("workspace")
    config = params.get("config")
    verbose = bool(params.get("verbose", False))

    # Build a small inline restarter script.  We keep it portable
    # between Windows and POSIX by writing it as a Python one-liner
    # invoked via ``python -c``.
    restarter_code = (
        "import sys, time, subprocess, os\n"
        f"old_pid = {old_pid!r}\n"
        f"port = {port!r}\n"
        f"workspace = {workspace!r}\n"
        f"config = {config!r}\n"
        f"verbose = {verbose!r}\n"
        f"wait_s = {RESTART_RESTARTER_WAIT_S!r}\n"
        f"max_wait_s = {RESTART_RESTARTER_MAX_WAIT_S!r}\n"
        "deadline = time.time() + max_wait_s\n"
        "def alive(pid):\n"
        "    if not pid: return False\n"
        "    if sys.platform == 'win32':\n"
        "        import ctypes\n"
        "        from ctypes import wintypes\n"
        "        k = ctypes.windll.kernel32\n"
        "        h = k.OpenProcess(0x1000, False, pid)\n"
        "        if not h: return False\n"
        "        ec = wintypes.DWORD()\n"
        "        got = k.GetExitCodeProcess(h, ctypes.byref(ec))\n"
        "        k.CloseHandle(h)\n"
        "        return bool(got) and ec.value == 259\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
        "while alive(old_pid) and time.time() < deadline:\n"
        "    time.sleep(0.5)\n"
        "time.sleep(wait_s)\n"
        "cmd = [sys.executable, '-m', 'markbot', 'gateway', 'start',\n"
        "       '--port', str(port)]\n"
        "if workspace: cmd.extend(['--workspace', workspace])\n"
        "if config: cmd.extend(['--config', config])\n"
        "if verbose: cmd.append('--verbose')\n"
        "subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    )

    cmd = [sys.executable, "-c", restarter_code]

    try:
        if sys.platform == "win32":
            creationflags = (
                subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.DETACHED_PROCESS
                | subprocess.CREATE_NO_WINDOW
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        return proc.pid
    except Exception:
        return None
