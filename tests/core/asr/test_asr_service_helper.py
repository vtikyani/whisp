"""AsrService with a real speech helper process (the fake engines of tests/helpers/fake_speech.py run inside it).

These cover the paths that cross the process boundary, which the fakes in test_asr_service.py can't: the helper
the service makes and ends itself, a helper that dies while loading onto the GPU or that is ended from outside,
and an idle unload that really ends the helper.
"""

from __future__ import annotations

import ctypes
import os
import signal
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from ctypes import wintypes
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from helpers import fake_speech
from whisp.core.asr import gpu
from whisp.core.asr import service as service_module
from whisp.core.asr.catalog import PARAKEET_V2, ModelInfo
from whisp.core.asr.helper import SpeechHelper
from whisp.core.asr.service import MSG_GPU_LOST, AsrService
from whisp.core.types import AsrResult, EngineState, Segment
from whisp.storage.settings import SettingsStore

WAIT_MS = 15_000
MODEL_ID = PARAKEET_V2.id

_SYNCHRONIZE = 0x00100000
_WAIT_TIMEOUT = 0x00000102
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_kernel32.WaitForSingleObject.restype = wintypes.DWORD
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL


def process_alive(pid: int) -> bool:
    handle = _kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        return False  # gone, handles and all
    try:
        return _kernel32.WaitForSingleObject(handle, 0) == _WAIT_TIMEOUT
    finally:
        _kernel32.CloseHandle(handle)


class FakeModels(QObject):
    """The parts of ModelManager the service uses: Parakeet v2, both variants, installed in one folder, which also
    holds what the fake engine is to do (``fake_speech.spec``)."""

    changed = Signal()

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder
        self.retained: Counter[str] = Counter()
        self._lock = threading.Lock()

    def model_info(self, model_id: str) -> ModelInfo:
        if model_id != MODEL_ID:
            raise KeyError(model_id)
        return PARAKEET_V2

    def installed_variants(self, model_id: str) -> list[str]:
        return [variant.key for variant in self.model_info(model_id).variants]

    def model_path(self, model_id: str, variant: str) -> Path:
        return self.folder

    def retain(self, model_id: str, variant: str) -> bool:
        with self._lock:
            self.retained[model_id] += 1
        return True

    def release(self, model_id: str) -> None:
        with self._lock:
            self.retained[model_id] -= 1


class Results:
    """Collects segment callbacks."""

    def __init__(self) -> None:
        self.items: list[AsrResult] = []
        self._lock = threading.Lock()

    def callback(self, result: AsrResult) -> None:
        with self._lock:
            self.items.append(result)

    def count(self) -> int:
        with self._lock:
            return len(self.items)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def segment(index: int) -> Segment:
    return Segment("session", index, fake_speech.audio(), 400, False)


@pytest.fixture
def make_service(
    settings_store: SettingsStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Callable[..., AsrService]]:
    monkeypatch.setattr(service_module, "SHUTDOWN_WAIT_S", 0.5)
    monkeypatch.setattr(service_module, "IDLE_CHECK_S", 0.02)
    # No real GPU here: what the GPU can do is left to the fake check in the helper ("ready").
    monkeypatch.setattr(gpu, "precheck", lambda: None)
    # The service makes its own SpeechHelper, as in the app; this one runs the fakes instead of the real model.
    monkeypatch.setattr(
        service_module, "SpeechHelper", lambda: SpeechHelper(loader=fake_speech.load, gpu_check=fake_speech.check_gpu)
    )
    services: list[AsrService] = []

    def make(*, clock: Callable[[], float] = time.monotonic, **behaviour: object) -> AsrService:
        folder = tmp_path / "model"
        fake_speech.spec(folder, **behaviour)  # writes what the fake engine does when it loads
        service = AsrService(settings_store, FakeModels(folder), clock=clock)
        services.append(service)
        service.start()
        return service

    yield make
    for service in services:
        service.shutdown()


def wait_state(qtbot: QtBot, service: AsrService, state: EngineState) -> None:
    qtbot.waitUntil(lambda: service.status.state is state, timeout=WAIT_MS)


def helper_pid(service: AsrService) -> int | None:
    assert service._helper is not None  # the service made its own
    return service._helper.pid


def recognise(qtbot: QtBot, service: AsrService, index: int) -> AsrResult:
    results = Results()
    service.submit(segment(index), results.callback)
    qtbot.waitUntil(lambda: results.count() == 1, timeout=WAIT_MS)
    return results.items[0]


def test_the_model_runs_in_a_helper_that_the_service_ends_on_shutdown(qtbot: QtBot, make_service) -> None:
    service = make_service()
    wait_state(qtbot, service, EngineState.READY)
    status = service.status
    assert (status.device, status.device_name, status.message) == ("cuda", fake_speech.GPU_READY.name, None)
    pid = helper_pid(service)
    assert pid is not None and pid != os.getpid() and process_alive(pid)

    result = recognise(qtbot, service, 0)
    assert (result.text, result.error) == ("8000 samples", None)
    assert helper_pid(service) == pid  # the GPU check's helper was reused for the model: one helper in all

    service.shutdown()
    assert helper_pid(service) is None
    qtbot.waitUntil(lambda: not process_alive(pid), timeout=WAIT_MS)


def test_a_helper_that_dies_loading_onto_the_gpu_leaves_the_model_on_the_cpu_for_good(
    qtbot: QtBot, make_service
) -> None:
    service = make_service(crash_on_cuda_load=True)
    wait_state(qtbot, service, EngineState.READY)
    status = service.status
    assert (status.device, status.message) == ("cpu", MSG_GPU_LOST)
    pid = helper_pid(service)
    assert pid is not None

    result = recognise(qtbot, service, 0)
    assert (result.text, result.error) == ("8000 samples", None)
    # The model isn't loaded again (that used to happen at the first segment, which then waited seconds for it).
    assert helper_pid(service) == pid
    assert (service.status.state, service.status.device, service.status.message) == (
        EngineState.READY,
        "cpu",
        MSG_GPU_LOST,
    )


def test_a_helper_ended_from_outside_is_replaced_and_the_gpu_is_kept(qtbot: QtBot, make_service) -> None:
    service = make_service()
    wait_state(qtbot, service, EngineState.READY)
    pid = helper_pid(service)
    assert pid is not None

    os.kill(pid, signal.SIGTERM)  # as Task Manager's "End task" would
    qtbot.waitUntil(lambda: not process_alive(pid), timeout=WAIT_MS)

    result = recognise(qtbot, service, 0)
    assert (result.text, result.error) == ("8000 samples", None)  # no words lost
    new_pid = helper_pid(service)
    assert new_pid is not None and new_pid != pid
    status = service.status
    assert (status.state, status.device, status.message) == (EngineState.READY, "cuda", None)


def test_an_idle_unload_ends_the_helper_and_the_next_segment_starts_a_new_one(
    qtbot: QtBot, make_service, settings_store: SettingsStore
) -> None:
    clock = Clock()
    settings_store.update({"transcription": {"unload_after_minutes": 1}})
    service = make_service(clock=clock)
    wait_state(qtbot, service, EngineState.READY)
    pid = helper_pid(service)
    assert pid is not None

    clock.now += 61
    wait_state(qtbot, service, EngineState.UNLOADED)
    assert helper_pid(service) is None
    qtbot.waitUntil(lambda: not process_alive(pid), timeout=WAIT_MS)  # its memory really is given back

    result = recognise(qtbot, service, 0)
    assert (result.text, result.error) == ("8000 samples", None)
    new_pid = helper_pid(service)
    assert new_pid is not None and new_pid != pid
    assert (service.status.state, service.status.device) == (EngineState.READY, "cuda")
