"""logging_setup: the log file, crash hooks, Qt messages, helper processes and clean teardown."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import qWarning

from whisp.app import logging_setup


@pytest.fixture
def logs(qapp, tmp_path: Path) -> Iterator[Path]:
    before = (sys.excepthook, threading.excepthook, sys.unraisablehook, logging.getLogger().level)
    log_file = logging_setup.setup_logging(tmp_path / "logs")
    try:
        yield log_file
    finally:
        logging_setup.shutdown_logging()
        assert (sys.excepthook, threading.excepthook, sys.unraisablehook, logging.getLogger().level) == before


def read(log_file: Path) -> str:
    logging_setup.flush_logs()
    return log_file.read_text(encoding="utf-8")


def test_log_file_and_startup_summary(logs: Path) -> None:
    logging.getLogger("whisp.test").info("hello from the test")
    text = read(logs)
    assert "hello from the test" in text
    assert "Whisp " in text and "starting" in text
    assert "Python " in text and "Qt " in text
    assert "Windows" in text
    crash = (logs.parent / "crash.log").read_text(encoding="utf-8")
    assert crash.startswith("--- Whisp ")


def test_the_log_shows_the_users_folder_as_a_tilde(qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    log_file = logging_setup.setup_logging(tmp_path / "logs")
    try:
        text = read(log_file)
    finally:
        logging_setup.shutdown_logging()
    assert "Logging to ~\\logs\\whisp.log" in text
    assert str(tmp_path).lower() not in text.lower()


def test_uncaught_exceptions_are_logged_with_tracebacks(logs: Path) -> None:
    try:
        raise ValueError("main thread trouble")
    except ValueError:
        sys.excepthook(*sys.exc_info())

    def explode() -> None:
        raise ZeroDivisionError("worker trouble")

    worker = threading.Thread(target=explode, name="whisp-test-worker")
    worker.start()
    worker.join()
    text = read(logs)
    assert "ValueError: main thread trouble" in text
    assert "Unhandled exception in thread whisp-test-worker" in text
    assert "ZeroDivisionError: worker trouble" in text


def test_qt_messages_are_logged(logs: Path) -> None:
    qWarning("qt says hello")
    assert "qt says hello" in read(logs)


def test_noisy_libraries_are_quietened(logs: Path) -> None:
    logging.getLogger("httpx").info("GET http://127.0.0.1:11434/api/chat 200")
    assert "api/chat" not in read(logs)


def test_hang_dump_goes_to_the_crash_log(logs: Path) -> None:
    logging_setup.dump_all_threads("test dump")
    crash = (logs.parent / "crash.log").read_text(encoding="utf-8")
    assert "test dump" in crash
    assert "test_hang_dump_goes_to_the_crash_log" in crash


def test_windows_version_is_readable() -> None:
    assert logging_setup.windows_version().startswith("Windows")


# -- helper processes ------------------------------------------------------------------------------------------


class Collect(logging.Handler):
    """Keeps every record, where a helper process's handler would send it on to the app process."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_a_helper_process_logs_through_one_handler_and_appends_crashes(tmp_path: Path) -> None:
    before = (sys.excepthook, threading.excepthook, sys.unraisablehook, logging.getLogger().level)
    root_handlers = list(logging.getLogger().handlers)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    crash_log = logs_dir / logging_setup.CRASH_FILE
    earlier = "x" * (logging_setup.CRASH_MAX_BYTES + 1) + "\n"  # big enough for the app process to rotate it
    crash_log.write_text(earlier, encoding="utf-8")
    collect = Collect()

    logging_setup.setup_helper_logging(collect, role="speech helper", logs_dir=logs_dir, level=logging.INFO)
    try:
        assert logging.getLogger().handlers == [collect]
        assert logging_setup.active_logs_dir() == logs_dir
        logging.getLogger("whisp.test").debug("too much detail")
        logging.getLogger("whisp.test").info("hello from a helper")
        logging.getLogger("httpx").info("GET http://127.0.0.1:11434/api/chat 200")
        try:
            raise ValueError("helper trouble")
        except ValueError:
            sys.excepthook(*sys.exc_info())

        def explode() -> None:
            raise ZeroDivisionError("helper worker trouble")

        worker = threading.Thread(target=explode, name="whisp-test-worker")
        worker.start()
        worker.join()
    finally:
        logging_setup.shutdown_logging()

    messages = [record.getMessage() for record in collect.records]
    assert "hello from a helper" in messages
    assert "too much detail" not in messages
    assert not any("api/chat" in message for message in messages)
    crashes = [record for record in collect.records if record.name == "whisp.crash"]
    assert [record.exc_info[0] for record in crashes if record.exc_info] == [ValueError, ZeroDivisionError]
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook, logging.getLogger().level) == before
    assert logging.getLogger().handlers == root_handlers
    assert logging_setup.active_logs_dir() is None
    assert not crash_log.with_name(f"{logging_setup.CRASH_FILE}.1").exists()
    text = crash_log.read_text(encoding="utf-8")
    assert text.startswith(earlier)
    assert re.fullmatch(r"--- Whisp \S+ speech helper started [\d: -]+ \(pid \d+\) ---\n", text[len(earlier) :])


def test_helper_logging_never_imports_qt(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import logging, sys
        from pathlib import Path
        from whisp.app import logging_setup
        logs_dir = Path(sys.argv[1])
        logging_setup.setup_helper_logging(
            logging.NullHandler(), role="speech helper", logs_dir=logs_dir, level=logging.INFO
        )
        logging.getLogger("whisp.test").warning("hello")
        logging_setup.shutdown_logging()
        print(sorted(name for name in sys.modules if name.partition(".")[0] == "PySide6"))
        """
    )
    env = {**os.environ, "PYTHONPATH": str(Path(logging_setup.__file__).parents[2])}
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip() == "[]"
    assert "speech helper started" in (tmp_path / logging_setup.CRASH_FILE).read_text(encoding="utf-8")
