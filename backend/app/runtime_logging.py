from __future__ import annotations

import faulthandler
import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from . import config


logger = logging.getLogger(__name__)

_LOG_FILE_NAME = "backend.log"
_FATAL_LOG_FILE_NAME = "backend-fatal.log"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MAX_LOG_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 5

_CONFIG_LOCK = threading.Lock()
_FAULTHANDLER_STREAM: TextIO | None = None


def backend_log_path(logs_root: str | Path | None = None) -> Path:
    root = Path(logs_root) if logs_root is not None else config.LOGS_ROOT
    return root / _LOG_FILE_NAME


def fatal_log_path(logs_root: str | Path | None = None) -> Path:
    root = Path(logs_root) if logs_root is not None else config.LOGS_ROOT
    return root / _FATAL_LOG_FILE_NAME


def _logger_has_handler(target: logging.Logger, log_path: Path) -> bool:
    resolved = log_path.resolve()
    for handler in target.handlers:
        base_name = getattr(handler, "baseFilename", None)
        if base_name and Path(base_name).resolve() == resolved:
            return True
    return False


def _logger_has_console_handler(target: logging.Logger) -> bool:
    for handler in target.handlers:
        if isinstance(handler, logging.StreamHandler) and getattr(handler, "baseFilename", None) is None:
            stream = getattr(handler, "stream", None)
            if stream in (sys.stdout, sys.stderr, None):
                return True
    return False


def _build_file_handler(log_path: Path) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        log_path,
        maxBytes=_MAX_LOG_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def _build_console_handler() -> logging.StreamHandler:
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def _install_faulthandler(logs_root: Path) -> None:
    global _FAULTHANDLER_STREAM

    fatal_path = fatal_log_path(logs_root)
    fatal_path.parent.mkdir(parents=True, exist_ok=True)

    if _FAULTHANDLER_STREAM is not None and Path(_FAULTHANDLER_STREAM.name).resolve() == fatal_path.resolve():
        return

    if _FAULTHANDLER_STREAM is not None:
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            _FAULTHANDLER_STREAM.close()
        except Exception:
            pass

    _FAULTHANDLER_STREAM = fatal_path.open("a", encoding="utf-8", buffering=1)
    try:
        faulthandler.enable(file=_FAULTHANDLER_STREAM, all_threads=True)
    except Exception:
        logger.exception("Failed to enable faulthandler logging at %s", fatal_path)


def configure_logging(logs_root: str | Path | None = None) -> Path:
    config.ensure_layout()
    root = Path(logs_root) if logs_root is not None else config.LOGS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    log_path = backend_log_path(root)

    with _CONFIG_LOCK:
        file_handler = _build_file_handler(log_path)
        console_handler = _build_console_handler()

        root_logger = logging.getLogger()
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        if not _logger_has_handler(root_logger, log_path):
            root_logger.addHandler(file_handler)
        if not _logger_has_console_handler(root_logger):
            root_logger.addHandler(console_handler)

        for logger_name in ("uvicorn.error", "uvicorn.access"):
            target = logging.getLogger(logger_name)
            if not _logger_has_handler(target, log_path):
                target.addHandler(file_handler)

        _install_faulthandler(root)

    return log_path
