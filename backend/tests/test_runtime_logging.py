from __future__ import annotations

import logging
from pathlib import Path


def test_configure_logging_creates_backend_and_fatal_logs(tmp_path):
    from backend.app.runtime_logging import backend_log_path, configure_logging, fatal_log_path

    log_path = configure_logging(tmp_path)

    assert log_path == backend_log_path(tmp_path)
    assert Path(log_path).parent == tmp_path
    assert Path(log_path).exists()
    assert fatal_log_path(tmp_path).exists()


def test_configure_logging_adds_console_handler(tmp_path):
    from backend.app.runtime_logging import _logger_has_console_handler, configure_logging

    configure_logging(tmp_path)

    assert _logger_has_console_handler(logging.getLogger()) is True
