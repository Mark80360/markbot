import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from loguru import logger

from markbot.log.filter import default_filter
from markbot.log.format import console_format, file_format


class InterceptHandler(logging.Handler):
    """Bridge stdlib logging records into loguru.

    Install via::

        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    After this, *all* stdlib ``logging.getLogger(...)`` output is routed
    through loguru's sinks, filters and formatters.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


_NOISY_THIRD_PARTY_LOGGERS = (
    "websockets",
    "urllib3",
    "httpcore",
    "httpx",
    "asyncio",
    "lark",
    "lark_oapi",
    "openai",
)


def _silence_noisy_third_party() -> None:
    """Raise chatty third-party stdlib loggers to WARNING level.

    These libraries emit large volumes of DEBUG traffic (raw HTTP
    frames, websocket binary dumps, selector events, connection
    lifecycle) that, when bridged into loguru via
    :class:`InterceptHandler`, flood the log with meaningless
    ``logging:callHandlers`` lines.  Genuine warnings and errors
    still surface.
    """
    for name in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def setup_logging(
    *,
    level: str = "INFO",
    console_level: Optional[str] = None,
    log_file: Optional[Path] = None,
    verbose: bool = False,
    install_exception_hooks: bool = True,
    stderr_is_log: bool = False,
) -> None:
    """Initialise the unified logging subsystem.

    Must be called once at application startup, **before** any other
    markbot module emits log messages.

    Parameters
    ----------
    level:
        Minimum log level for the *console* sink (e.g. ``"INFO"``,
        ``"DEBUG"``).  Ignored when *verbose* is ``True`` or
        *console_level* is provided.
    console_level:
        Explicit log level for the *console* sink, overrides *level*.
        Useful when the console should be quieter than the default
        (e.g. ``"WARNING"`` for CLI interactive mode).
    log_file:
        Optional path for the file sink.  When provided a second sink is
        added with ``level="DEBUG"`` and file-rotation settings.
        Ignored when *stderr_is_log* is ``True``.
    verbose:
        Shortcut for ``level="DEBUG"``.
    install_exception_hooks:
        Whether to install ``sys.excepthook`` / ``threading.excepthook``
        so that unhandled exceptions are captured by loguru.
    stderr_is_log:
        Set to ``True`` when stderr has already been redirected to the
        intended log file (e.g. daemon mode via ``os.dup2``).  In this
        mode a single no-color sink is attached to stderr and the
        separate file sink is skipped — writing to the same file through
        two independent buffers causes interleaved and garbled output.
    """
    logger.remove()

    if verbose:
        effective_level = "DEBUG"
    elif console_level is not None:
        effective_level = console_level
    else:
        effective_level = level

    if stderr_is_log:
        # Daemon mode: stderr is already redirected to the log file.
        # Use it as the sole sink with the plain file format so loguru
        # and direct library writes share the same fd / buffer.
        logger.add(
            sys.stderr,
            level="DEBUG",
            format=file_format,
            colorize=False,
            backtrace=True,
            diagnose=True,
            catch=True,
            filter=default_filter,
        )
    elif sys.stderr.isatty():
        # Foreground mode: coloured console sink for the terminal.
        logger.add(
            sys.stderr,
            level=effective_level,
            format=console_format,
            colorize=True,
            backtrace=True,
            diagnose=True,
            catch=True,
            filter=default_filter,
        )

    if log_file is not None and not stderr_is_log:
        logger.add(
            log_file,
            level="DEBUG",
            format=file_format,
            colorize=False,
            rotation="00:00",  # rotate daily at midnight
            retention="7 days",
            backtrace=True,
            diagnose=True,
            catch=True,
            encoding="utf-8",
            filter=default_filter,
        )

    _silence_noisy_third_party()
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    if install_exception_hooks:
        _install_exception_hooks()

    logger.info(
        "Logging configured: level={}, backtrace=True, diagnose=True",
        effective_level,
    )


def _install_exception_hooks() -> None:
    def handle_exception(exc_type, exc_value, exc_traceback):
        logger.exception(
            "Unhandled exception: {}:{}",
            exc_type.__name__,
            exc_value,
            exc_info=(exc_type, exc_value, exc_traceback),
        )

    def thread_exception_hook(args):
        logger.exception(
            "Unhandled exception in thread {}: {}:{}",
            args.thread.name if args.thread else "unknown",
            args.exc_type.__name__,
            args.exc_value,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = handle_exception
    threading.excepthook = thread_exception_hook
    logger.info("Global exception hooks installed")


def get_logger(name: str = ""):
    """Return a logger bound with a *component* tag.

    Usage::

        from markbot.log import get_logger
        logger = get_logger("TaskTracker")

        logger.info("Created task {}: {}", task.id, title)
        # → 2025-05-14 12:00:00 | INFO     | markbot.session.task_tracker:func:123 - Created task abc: Hello

    The ``component`` field is available in the loguru record as
    ``record["extra"]["component"]`` and can be used in custom formats
    or filters.
    """
    if name:
        return logger.bind(component=name)
    return logger
