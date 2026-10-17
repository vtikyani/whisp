"""SpeechHelper with real helper processes running the fakes in tests/helpers/fake_speech.py.

Every test starts its own helpers (a start takes about a third of a second) and shuts them down. The last
test, marked ``gpu`` and ``models``, runs the real Parakeet v2 model on the GPU in a helper, started from a
fresh Python process as the app would start it.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from helpers import broken_speech_helper, fake_speech
from helpers.fake_speech import audio
from whisp.core import hardware
from whisp.core.asr import gpu
from whisp.core.asr import helper as helper_module
from whisp.core.asr.engine import MSG_CLOSED, EngineError, EngineLost, EngineSpec
from whisp.core.asr.gpu import GpuInfo
from whisp.core.asr.helper import (
    HELPER_NAME,
    MSG_CLOSING,
    MSG_HELPER_FAILED,
    MSG_HELPER_START_FAILED,
    RemoteEngine,
    SpeechHelper,
)

CUDA_LIBRARIES = ("cudart64_13.dll", "onnxruntime_providers_cuda.dll", "nvcuda.dll")
NVIDIA = hardware.NvidiaInfo("617.42", 617, "NVIDIA Test GPU", 12282, 10000)
TEST_HARDWARE = hardware.Hardware(
    gpus=(hardware.GpuAdapter("nvidia", "NVIDIA Test GPU", 12282),), nvidia=NVIDIA, logical_cpus=8, performance_cores=4
)
GPU_FAILED = GpuInfo(True, "NVIDIA Test GPU", 12282, False, gpu.MSG_GPU_FAILED)
NO_NVIDIA = GpuInfo(False, None, None, False, gpu.MSG_NO_NVIDIA)
HELPER_MAIN = helper_module._helper_main
"""What a helper process runs, for tests that put it back after replacing it."""

_SYNCHRONIZE = 0x00100000
_WAIT_TIMEOUT = 0x00000102
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_kernel32.WaitForSingleObject.restype = wintypes.DWORD
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.GetCurrentProcess.argtypes = []
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_kernel32.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_kernel32.GetProcessHandleCount.restype = wintypes.BOOL

_FRESH_PROCESS_TOOLS = f"""
import ctypes, json, os, sys
from ctypes import wintypes

kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def cuda_libraries():
    return [name for name in {CUDA_LIBRARIES!r} if kernel32.GetModuleHandleW(name)]


def process_alive(pid):
    handle = kernel32.OpenProcess({_SYNCHRONIZE}, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == {_WAIT_TIMEOUT}
    finally:
        kernel32.CloseHandle(handle)
"""
"""Defined for every script ``run_fresh`` runs."""


def process_alive(pid: int) -> bool:
    handle = _kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        return False  # gone, handles and all
    try:
        return _kernel32.WaitForSingleObject(handle, 0) == _WAIT_TIMEOUT
    finally:
        _kernel32.CloseHandle(handle)


def handle_count() -> int:
    """How many handles this process has open."""
    count = wintypes.DWORD()
    assert _kernel32.GetProcessHandleCount(_kernel32.GetCurrentProcess(), ctypes.byref(count))
    return count.value


def run_fresh(script: str, *args: str, timeout: float = 120.0) -> dict[str, Any]:
    """Run ``script`` in a fresh Python process, which has loaded nothing yet, and return the JSON it prints last.

    The script can use ``cuda_libraries()`` (the CUDA libraries loaded in its process) and ``process_alive(pid)``.
    """
    env = {**os.environ, "PYTHONPATH": str(Path(helper_module.__file__).parents[3])}
    command = [sys.executable, "-c", _FRESH_PROCESS_TOOLS + textwrap.dedent(script), *args]
    proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        time.sleep(0.02)


def records_of(caplog: pytest.LogCaptureFixture, start: str) -> list[logging.LogRecord]:
    """The captured records whose message starts with ``start``."""
    return [record for record in caplog.records if record.getMessage().startswith(start)]


@pytest.fixture
def make_helper() -> Iterator[Callable[..., SpeechHelper]]:
    made: list[SpeechHelper] = []

    def make(**options: Any) -> SpeechHelper:
        options.setdefault("loader", fake_speech.load)
        options.setdefault("gpu_check", fake_speech.check_gpu)
        helper = SpeechHelper(**options)
        made.append(helper)
        return helper

    yield make
    for helper in made:
        helper.shutdown()


@pytest.fixture
def nvidia_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """A PC with an NVIDIA card that only a CUDA check (in the helper) can judge."""
    monkeypatch.setattr(gpu, "precheck", lambda: None)
    monkeypatch.setattr(hardware, "detect", lambda: TEST_HARDWARE)
    monkeypatch.setattr(hardware, "refresh", lambda: TEST_HARDWARE)


@pytest.fixture
def unstartable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every helper fails as it starts, as one would whose packaged build lacks a module."""
    monkeypatch.setattr(helper_module, "_helper_main", broken_speech_helper.helper_main)


# -- loading and recognising ------------------------------------------------------------------------------------------


def test_the_loader_and_gpu_check_must_be_module_level_functions() -> None:
    def local_loader(spec: EngineSpec) -> Any:
        raise AssertionError("never runs")

    with pytest.raises((pickle.PicklingError, AttributeError)):
        SpeechHelper(loader=local_loader)
    with pytest.raises((pickle.PicklingError, AttributeError)):
        SpeechHelper(gpu_check=lambda refresh: fake_speech.GPU_READY)


def test_a_model_loads_and_recognises_in_the_helper(
    make_helper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_precheck() -> GpuInfo:
        raise AssertionError("the load's answer should have filled the GPU cache")

    monkeypatch.setattr(gpu, "precheck", no_precheck)
    helper = make_helper()
    assert helper.pid is None

    engine = helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=True, notice="Fake notice"))

    assert (engine.device, engine.device_name, engine.variant, engine.notice) == (
        "cuda",
        "Fake GPU",
        "gpu",
        "Fake notice",
    )
    assert helper.gpu_info() == fake_speech.GPU_READY  # from the load's answer: no check of its own
    pid = helper.pid
    assert pid is not None and pid != os.getpid() and process_alive(pid)
    assert helper.ping() == pid
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")
    assert engine.transcribe(audio(), "auto") == ("8000 samples", None)

    started = time.monotonic()
    engine.close()
    assert time.monotonic() - started < helper_module.EXIT_WAIT_S
    assert helper.pid is None and not process_alive(pid)
    with pytest.raises(EngineError) as closed:
        engine.transcribe(audio(), "en")
    assert str(closed.value) == MSG_CLOSED and not isinstance(closed.value, EngineLost)
    engine.close()  # twice is fine


def test_the_helpers_log_records_reach_the_app_log(make_helper, tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    fake_logger = logging.getLogger(fake_speech.__name__)
    fake_logger.setLevel(logging.INFO)  # this logger here wants no DEBUG records
    try:
        helper = make_helper()
        engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
        pid = helper.pid
        engine.transcribe(audio(fake_speech.LOG), "en")
    finally:
        fake_logger.setLevel(logging.NOTSET)

    records = {record.getMessage(): record for record in caplog.records if record.name == fake_speech.__name__}
    assert "Fake engine: a detail" not in records
    news = records["Fake engine: some news"]
    assert news.levelno == logging.INFO and news.threadName == HELPER_NAME
    assert news.process == pid != os.getpid()
    failure = records["Fake engine: something failed"]
    assert failure.levelno == logging.ERROR and failure.threadName == HELPER_NAME
    assert failure.exc_text.startswith("Traceback (most recent call last)")
    assert failure.exc_text.endswith("ValueError: fake trouble")
    assert "ValueError: fake trouble" in caplog.text


def test_a_load_error_keeps_its_message_and_the_helper_stays_for_a_retry(make_helper, tmp_path: Path) -> None:
    helper = make_helper()
    with pytest.raises(EngineError) as failed:
        helper.load_engine(fake_speech.spec(tmp_path / "broken", load_error="Some of the model's files are missing."))
    assert type(failed.value) is EngineError and str(failed.value) == "Some of the model's files are missing."

    pid = helper.pid
    assert pid is not None
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    assert helper.pid == pid
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_a_recognition_error_is_reported_and_the_helper_keeps_serving(make_helper, tmp_path: Path) -> None:
    helper = make_helper()
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    pid = helper.pid

    with pytest.raises(RuntimeError) as failed:
        engine.transcribe(audio(fake_speech.FAIL), "en")

    assert str(failed.value) == "RuntimeError: CUDA error: an illegal memory access was encountered"
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")
    assert helper.pid == pid


def test_loading_another_model_ends_the_helper_of_the_first(make_helper, tmp_path: Path) -> None:
    helper = make_helper()
    first = helper.load_engine(fake_speech.spec(tmp_path / "first"))
    first_pid = helper.pid

    second = helper.load_engine(fake_speech.spec(tmp_path / "second"))

    assert helper.pid not in (None, first_pid) and not process_alive(first_pid)
    with pytest.raises(EngineError) as closed:
        first.transcribe(audio(), "en")
    assert str(closed.value) == MSG_CLOSED
    assert second.transcribe(audio(), "en") == ("8000 samples", "en")


# -- a helper that dies -------------------------------------------------------------------------------------------


def test_a_helper_that_dies_while_recognising_is_lost(make_helper, tmp_path: Path, caplog) -> None:
    helper = make_helper()
    spec = fake_speech.spec(tmp_path / "model")
    engine = helper.load_engine(spec)
    pid = helper.pid

    with pytest.raises(EngineLost) as lost:
        engine.transcribe(audio(fake_speech.CRASH), "en")

    assert str(lost.value) == MSG_HELPER_FAILED
    assert helper.pid is None and not process_alive(pid)
    assert f"Speech helper ended unexpectedly (pid {pid}, exit code 0x00000007)" in caplog.messages
    with pytest.raises(EngineLost):
        engine.transcribe(audio(), "en")  # gone for good
    engine.close()

    again = helper.load_engine(spec)
    assert helper.pid not in (None, pid)
    assert again.transcribe(audio(), "en") == ("8000 samples", "en")


def test_a_helper_that_dies_loading_a_model_is_lost_and_nothing_is_tried_again(
    make_helper, nvidia_card, tmp_path: Path, caplog
) -> None:
    caplog.set_level(logging.INFO)
    helper = make_helper()
    assert helper.gpu_info() == fake_speech.GPU_READY  # checked in a helper that lingers for the load
    pid = helper.pid

    with pytest.raises(EngineLost) as lost:
        helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=True, crash_on_cuda_load=True))

    assert str(lost.value) == MSG_HELPER_FAILED
    assert helper.pid is None and not process_alive(pid)
    assert len(records_of(caplog, "Speech helper started")) == 1  # no second helper to load it on the CPU
    assert helper.gpu_info() == fake_speech.GPU_READY  # what the crash says about the GPU is the caller's call
    assert helper.pid is None

    engine = helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=False))
    assert (engine.device, engine.notice) == ("cpu", None)
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_a_helper_that_dies_while_starting_fails_at_once_and_leaves_nothing_behind(
    make_helper, unstartable, caplog
) -> None:
    helper = make_helper()  # it would wait START_TIMEOUT_S (a minute) for a helper that never says it's ready

    started = time.monotonic()
    with pytest.raises(EngineError) as failed:
        helper.ping()

    assert time.monotonic() - started < 15.0
    assert type(failed.value) is EngineError and str(failed.value) == MSG_HELPER_START_FAILED
    assert helper.pid is None
    assert len(records_of(caplog, "Speech helper ended unexpectedly")) == 1
    before = handle_count()
    for _ in range(10):
        with pytest.raises(EngineError):
            helper.ping()
    assert handle_count() - before < 5  # a handle left behind by each start would make it 10 or more


def test_a_helper_killed_through_its_job_takes_its_engine_with_it(make_helper, tmp_path: Path) -> None:
    helper = make_helper()
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    assert engine.transcribe(audio(fake_speech.MODULES), "en") == ("", None)  # no Qt in the helper
    pid = helper.pid

    helper._job.terminate()  # what Windows does to everything in the job when Whisp's handle closes

    wait_for(lambda: not process_alive(pid))
    with pytest.raises(EngineLost) as lost:
        engine.transcribe(audio(), "en")
    assert str(lost.value) == MSG_HELPER_FAILED  # Whisp didn't end it, so it failed


# -- closing ------------------------------------------------------------------------------------------------------


def test_shutdown_ends_a_busy_helper_at_once(make_helper, tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO)
    helper = make_helper()
    spec = fake_speech.spec(tmp_path / "model")
    engine = helper.load_engine(spec)
    pid = helper.pid
    outcome: list[tuple[BaseException, float]] = []

    def recognise() -> None:
        try:
            engine.transcribe(audio(fake_speech.SLEEP, 60.0), "en")
        except BaseException as exc:
            outcome.append((exc, time.monotonic()))

    worker = threading.Thread(target=recognise, name="test-recognise")
    worker.start()
    wait_for(lambda: "Fake engine: sleeping" in caplog.messages)

    started = time.monotonic()
    helper.shutdown()
    assert time.monotonic() - started < 1.0
    worker.join(5.0)

    assert not worker.is_alive()
    [(error, when)] = outcome
    assert isinstance(error, EngineLost) and str(error) == MSG_CLOSING
    assert when - started < 2.0
    assert helper.pid is None and not process_alive(pid)
    with pytest.raises(EngineError) as closing:
        helper.load_engine(spec)
    assert str(closing.value) == MSG_CLOSING
    helper.shutdown()  # twice is fine


def test_shutdown_ends_a_helper_that_is_still_starting(make_helper, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper_module, "_helper_main", fake_speech.start_slowly)
    helper = make_helper()
    outcome: list[BaseException] = []

    def ping() -> None:
        try:
            helper.ping()
        except BaseException as exc:
            outcome.append(exc)

    starter = threading.Thread(target=ping, name="test-start")
    starter.start()
    wait_for(lambda: helper.pid is not None)  # running, and waited for until it says it's ready
    pid = helper.pid

    started = time.monotonic()
    helper.shutdown()
    starter.join(10.0)

    assert not starter.is_alive() and time.monotonic() - started < 5.0
    [error] = outcome
    assert type(error) is EngineError and str(error) == MSG_CLOSING
    assert helper.pid is None
    wait_for(lambda: not process_alive(pid))


def test_shutdown_during_a_gpu_check_in_a_helper_of_its_own_ends_both_helpers(
    make_helper, nvidia_card, tmp_path: Path, caplog
) -> None:
    caplog.set_level(logging.INFO)
    helper = make_helper(gpu_check=fake_speech.check_gpu_slowly)  # a check that takes a minute
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))  # on the CPU
    model_pid = helper.pid
    answers: list[GpuInfo] = []
    asking = threading.Thread(target=lambda: answers.append(helper.gpu_info()), name="test-gpu-info")
    asking.start()
    wait_for(lambda: bool(records_of(caplog, "Fake GPU check: waiting")))
    [check] = records_of(caplog, "Fake GPU check: waiting")

    started = time.monotonic()
    helper.shutdown()
    asking.join(10.0)

    assert not asking.is_alive() and time.monotonic() - started < 5.0
    assert answers == [GPU_FAILED]
    assert check.process not in (model_pid, os.getpid())
    wait_for(lambda: not process_alive(check.process) and not process_alive(model_pid))
    assert helper.pid is None
    with pytest.raises(EngineLost) as lost:
        engine.transcribe(audio(), "en")
    assert str(lost.value) == MSG_CLOSING


# -- the GPU ------------------------------------------------------------------------------------------------------


def test_gpu_info_takes_the_precheck_answer_without_starting_a_helper(
    make_helper, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = GpuInfo(False, None, None, False, gpu.MSG_NO_NVIDIA)
    calls: list[int] = []
    monkeypatch.setattr(gpu, "precheck", lambda: calls.append(1) or answer)
    helper = make_helper()

    assert helper.gpu_info() == answer
    assert helper.gpu_info() == answer
    assert calls == [1]
    assert helper.pid is None


def test_gpu_info_asks_the_helper_once_and_the_helper_then_ends_by_itself(
    make_helper, nvidia_card, monkeypatch: pytest.MonkeyPatch
) -> None:
    refreshed: list[int] = []
    monkeypatch.setattr(hardware, "refresh", lambda: refreshed.append(1) or TEST_HARDWARE)
    helper = make_helper(linger_s=0.3)

    assert helper.gpu_info() == fake_speech.GPU_READY
    pid = helper.pid
    assert pid is not None  # it lingers for a model load...
    wait_for(lambda: helper.pid is None)  # ...and ends when none comes
    wait_for(lambda: not process_alive(pid))

    assert helper.gpu_info() == fake_speech.GPU_READY  # remembered
    assert helper.pid is None  # so no helper started for it
    assert helper.refresh_gpu() == fake_speech.GPU_REFRESHED  # the helper checks again (refresh=True)
    assert refreshed == [1]
    assert helper.gpu_info() == fake_speech.GPU_REFRESHED


def test_a_helper_that_dies_checking_the_gpu_means_no_gpu_for_the_session(make_helper, nvidia_card, caplog) -> None:
    helper = make_helper(gpu_check=fake_speech.crash_checking_gpu)

    assert helper.gpu_info() == GPU_FAILED
    assert helper.gpu_info() == GPU_FAILED

    assert helper.pid is None
    assert sum("ended unexpectedly" in message for message in caplog.messages) == 1  # no second crash


def test_a_load_right_after_a_gpu_check_reuses_its_helper(make_helper, nvidia_card, tmp_path: Path) -> None:
    helper = make_helper(linger_s=0.5)
    helper.gpu_info()
    pid = helper.pid

    engine = helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=True))

    assert helper.pid == pid
    time.sleep(1.0)  # well past the linger time: a helper with an engine stays
    assert helper.pid == pid and process_alive(pid)
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_the_linger_time_running_out_while_a_load_waits_changes_nothing(
    make_helper, nvidia_card, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """The lingering helper's time runs out while a GPU check holds it and a load waits for its turn."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(fake_speech.GPU_CHECK_SECONDS, "3")
    spec = fake_speech.spec(tmp_path / "model")
    helper = make_helper(linger_s=1.0, gpu_check=fake_speech.check_gpu_slowly)
    pid = helper.ping()  # it lingers for a second from now
    checking = threading.Thread(target=helper.refresh_gpu, name="test-check")
    checking.start()
    wait_for(lambda: bool(records_of(caplog, "Fake GPU check: waiting")))
    engines: list[RemoteEngine] = []
    loading = threading.Thread(target=lambda: engines.append(helper.load_engine(spec)), name="test-load")
    loading.start()

    checking.join(20.0)
    loading.join(20.0)

    [engine] = engines
    assert helper.pid == pid and process_alive(pid)  # the model went into the lingering helper
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_the_gpu_check_runs_in_a_helper_of_its_own_next_to_a_model_on_the_cpu(
    make_helper, nvidia_card, tmp_path: Path, caplog
) -> None:
    caplog.set_level(logging.INFO)
    helper = make_helper(linger_s=60.0)  # a check helper that lingered would still be there
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    model_pid = helper.pid

    assert helper.gpu_info() == fake_speech.GPU_READY
    assert helper.refresh_gpu() == fake_speech.GPU_REFRESHED

    checked_in = [record.process for record in records_of(caplog, "Fake GPU check")]
    assert len(set(checked_in)) == 2 and not {model_pid, os.getpid()} & set(checked_in)
    assert not any(process_alive(pid) for pid in checked_in)  # each ended as soon as it had answered
    assert helper.pid == model_pid and process_alive(model_pid)
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_a_gpu_check_that_crashes_next_to_a_model_on_the_cpu_leaves_the_model_alone(
    make_helper, nvidia_card, tmp_path: Path, caplog
) -> None:
    helper = make_helper(gpu_check=fake_speech.crash_checking_gpu)
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    model_pid = helper.pid

    assert helper.gpu_info() == GPU_FAILED
    assert helper.gpu_info() == GPU_FAILED  # kept for the session: no second crash

    assert len(records_of(caplog, "Speech helper ended unexpectedly")) == 1
    assert helper.pid == model_pid
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_the_gpu_check_runs_in_the_helper_of_a_model_on_the_gpu(
    make_helper, nvidia_card, tmp_path: Path, caplog
) -> None:
    caplog.set_level(logging.INFO)
    helper = make_helper()
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=True))

    assert helper.refresh_gpu() == fake_speech.GPU_REFRESHED

    assert [record.process for record in records_of(caplog, "Fake GPU check (refresh=True)")] == [helper.pid]
    assert engine.transcribe(audio(), "en") == ("8000 samples", "en")


def test_the_precheck_answers_without_waiting_for_a_request_in_progress(
    make_helper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(gpu, "precheck", lambda: NO_NVIDIA)
    monkeypatch.setattr(hardware, "refresh", lambda: TEST_HARDWARE)
    helper = make_helper()
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model"))
    outcome: list[BaseException] = []

    def recognise() -> None:
        try:
            engine.transcribe(audio(fake_speech.SLEEP, 60.0), "en")
        except BaseException as exc:
            outcome.append(exc)

    recognising = threading.Thread(target=recognise, name="test-recognise")
    recognising.start()
    wait_for(lambda: "Fake engine: sleeping" in caplog.messages)

    assert helper.gpu_info() == NO_NVIDIA
    assert helper.refresh_gpu() == NO_NVIDIA
    assert recognising.is_alive()  # both answered while the minute-long recognition went on

    helper.shutdown()
    recognising.join(10.0)
    assert not recognising.is_alive() and isinstance(outcome[0], EngineLost)


def test_a_gpu_answer_given_when_no_helper_could_start_is_kept_until_one_starts(
    make_helper, nvidia_card, unstartable, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    helper = make_helper()

    assert helper.gpu_info() == GPU_FAILED
    assert helper.gpu_info() == GPU_FAILED  # kept: no second helper was started for it
    assert len(records_of(caplog, "Speech helper ended unexpectedly")) == 1

    monkeypatch.setattr(helper_module, "_helper_main", HELPER_MAIN)  # helpers can start again...
    assert helper.gpu_info() == GPU_FAILED  # ...but none has, so the answer stands
    assert helper.pid is None
    pid = helper.ping()
    assert helper.gpu_info() == fake_speech.GPU_READY  # once one has, the GPU is checked again, in it
    assert helper.pid == pid


def test_refresh_gpu_drops_a_gpu_answer_given_when_no_helper_could_start(
    make_helper, nvidia_card, unstartable, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = make_helper()
    assert helper.gpu_info() == GPU_FAILED

    monkeypatch.setattr(helper_module, "_helper_main", HELPER_MAIN)
    assert helper.refresh_gpu() == fake_speech.GPU_REFRESHED
    assert helper.gpu_info() == fake_speech.GPU_REFRESHED


# -- CUDA stays out of the app process -------------------------------------------------------------------------------


def test_the_app_process_loads_no_cuda_library() -> None:
    """A fresh process imports what the app imports, checks the GPU the app's way and runs the VAD on the CPU."""
    result = run_fresh(
        """
        import numpy as np
        import whisp.core.session, whisp.core.asr.service
        from whisp.core.asr import gpu
        from whisp.core.asr.helper import SpeechHelper
        from whisp.core.vad import SileroVad

        SpeechHelper()
        gpu.precheck()
        SileroVad()(np.zeros(512, dtype=np.float32))
        print(json.dumps({"cuda": cuda_libraries()}))
        """
    )
    assert result == {"cuda": []}


@pytest.mark.gpu
@pytest.mark.models
def test_a_real_helper_runs_parakeet_on_the_gpu_and_cuda_stays_out_of_the_app_process(
    shared_models_dir: Path, tmp_path: Path, qapp
) -> None:
    """Started from a fresh process, as the app starts it: earlier GPU tests may have loaded CUDA into this one."""
    from helpers.speech import concat, silence, synthesize
    from whisp.core.asr.catalog import PARAKEET_V2
    from whisp.core.asr.manager import ModelManager

    models = ModelManager(shared_models_dir)
    if not models.is_installed(PARAKEET_V2.id, "gpu"):
        pytest.skip("Parakeet TDT 0.6B v2 isn't in the shared model cache")
    installed = models.installed_variants(PARAKEET_V2.id)
    folders = {variant: str(models.model_path(PARAKEET_V2.id, variant)) for variant in installed}
    sentence = "Please send the quarterly report to Maria before the meeting on Thursday afternoon."
    speech_file = tmp_path / "speech.npy"
    np.save(speech_file, concat(silence(0.3), synthesize(sentence), silence(0.3)))

    result = run_fresh(
        """
        from pathlib import Path

        import numpy as np
        from whisp.core.asr.catalog import PARAKEET_V2
        from whisp.core.asr.engine import EngineSpec
        from whisp.core.asr.helper import SpeechHelper

        folders = {variant: Path(folder) for variant, folder in json.loads(sys.argv[1]).items()}
        speech = np.load(sys.argv[2])
        result = {"app_pid": os.getpid(), "cuda_before": cuda_libraries()}
        helper = SpeechHelper()
        try:
            engine = helper.load_engine(EngineSpec(PARAKEET_V2, folders, use_cuda=True))
            result["engine"] = [engine.device, engine.variant, engine.notice]
            result["cuda_ready"] = helper.gpu_info().cuda_ready
            result["text"], result["language"] = engine.transcribe(speech, "auto")
            result["cuda_while_loaded"] = cuda_libraries()
            result["helper_pid"] = helper.pid
            engine.close()
            result["helper_after_close"] = [helper.pid, process_alive(result["helper_pid"])]
        finally:
            helper.shutdown()
        result["cuda_after"] = cuda_libraries()
        print(json.dumps(result))
        """,
        json.dumps(folders),
        str(speech_file),
        timeout=600.0,
    )

    assert result["engine"] == ["cuda", "gpu", None]
    assert result["cuda_ready"]
    assert result["language"] == "en"
    expected = set(re.sub(r"[^\w\s']", " ", sentence.lower()).split())
    heard = set(re.sub(r"[^\w\s']", " ", result["text"].lower()).split())
    assert len(expected - heard) <= 1, result["text"]
    assert result["helper_pid"] not in (None, result["app_pid"])
    assert result["helper_after_close"] == [None, False]  # closing the model ended its helper
    assert result["cuda_before"] == result["cuda_while_loaded"] == result["cuda_after"] == []
