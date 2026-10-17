"""Fakes for the speech helper tests, run inside a real helper process.

``SpeechHelper`` runs its loader and GPU check in a child process, which finds them by name, so they live
here at module level (the child gets the test's ``sys.path``, ``tests/`` included). Like the real ones, they
import nothing from Qt::

    from helpers import fake_speech

    helper = SpeechHelper(loader=fake_speech.load, gpu_check=fake_speech.check_gpu)
    engine = helper.load_engine(fake_speech.spec(tmp_path / "model", use_cuda=True, notice="..."))
    engine.transcribe(fake_speech.audio(fake_speech.FAIL), "en")   # raises in the helper

What a load does is written to a file in the model's folder (see ``spec``). What the engine does with audio
is chosen by its first sample (see ``audio``); any other audio is "recognised" as its length. The GPU checks
log that they ran, so a test can tell from the record's ``process`` which helper ran them, and
``start_slowly`` stands in for ``helper._helper_main`` to make a helper slow to start.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from whisp.core.asr import helper
from whisp.core.asr.catalog import PARAKEET_V2
from whisp.core.asr.engine import EngineError, EngineSpec
from whisp.core.asr.gpu import GpuInfo

if TYPE_CHECKING:
    from multiprocessing.connection import PipeConnection

log = logging.getLogger(__name__)

BEHAVIOUR_FILE = "fake-engine.json"
CRASH_EXIT_CODE = 7

CRASH = 9001.0
"""The helper process dies on the spot, as a native crash would end it."""
FAIL = 9002.0
"""Recognition raises, as a CUDA error would; the helper survives."""
SLEEP = 9003.0
"""Recognition takes as many seconds as the second sample says."""
LOG = 9004.0
"""Logs a DEBUG and an INFO record, and an exception with its traceback."""
MODULES = 9005.0
"""The text is the PySide6 modules loaded in the helper, comma-separated ("" when there are none)."""

GPU_READY = GpuInfo(True, "Fake GPU", 8192, True, "Fake GPU · ready")
GPU_REFRESHED = GpuInfo(True, "Fake GPU", 8192, True, "Fake GPU · checked again")
GPU_CHECK_SECONDS = "WHISP_FAKE_GPU_CHECK_SECONDS"
"""Environment variable: how long ``check_gpu_slowly`` takes, in seconds (set it before the helper starts)."""
SLOW_START_S = 60.0
"""How long a helper whose target is ``start_slowly`` takes to say it's ready."""


def spec(folder: Path, *, use_cuda: bool = False, **behaviour: object) -> EngineSpec:
    """A spec for ``load`` whose model "lives" in ``folder``. ``behaviour`` is what the load then does:
    ``crash_on_load``, ``crash_on_cuda_load`` (bools), ``load_error`` (a message), ``notice`` (the engine's)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / BEHAVIOUR_FILE).write_text(json.dumps(behaviour), encoding="utf-8")
    return EngineSpec(PARAKEET_V2, {"gpu": folder, "cpu": folder}, use_cuda=use_cuda)


def audio(action: float = 0.0, *values: float) -> np.ndarray:
    """Half a second of audio: the action (or 0.0 for none), then its values, then silence."""
    samples = np.zeros(8000, dtype=np.float32)
    samples[: 1 + len(values)] = (action, *values)
    return samples


def load(spec: EngineSpec) -> FakeEngine:
    """The fake loader, run in the helper."""
    behaviour = json.loads((spec.folders["cpu"] / BEHAVIOUR_FILE).read_text(encoding="utf-8"))
    if behaviour.get("crash_on_load") or (spec.use_cuda and behaviour.get("crash_on_cuda_load")):
        log.warning("Fake engine: crashing while loading")
        os._exit(CRASH_EXIT_CODE)
    if "load_error" in behaviour:
        raise EngineError(behaviour["load_error"])
    log.info("Fake engine loaded on the %s", "GPU" if spec.use_cuda else "CPU")
    return FakeEngine(spec, behaviour.get("notice"))


class FakeEngine:
    """An ``AsrEngine`` that recognises nothing: see the actions above."""

    def __init__(self, spec: EngineSpec, notice: str | None) -> None:
        self.device = "cuda" if spec.use_cuda else "cpu"
        self.device_name = GPU_READY.name if spec.use_cuda else "CPU"
        self.variant = "gpu" if spec.use_cuda else "cpu"
        self.notice = notice

    def transcribe(self, samples: np.ndarray, language: str) -> tuple[str, str | None]:
        action = float(samples[0])
        if action == CRASH:
            os._exit(CRASH_EXIT_CODE)
        if action == FAIL:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if action == SLEEP:
            log.info("Fake engine: sleeping")
            time.sleep(float(samples[1]))
        if action == LOG:
            log.debug("Fake engine: a detail")
            log.info("Fake engine: some news")
            try:
                raise ValueError("fake trouble")
            except ValueError:
                log.exception("Fake engine: something failed")
        if action == MODULES:
            return ",".join(sorted(name for name in sys.modules if name.partition(".")[0] == "PySide6")), None
        return f"{samples.size} samples", None if language == "auto" else language

    def close(self) -> None:
        log.info("Fake engine closed")


def check_gpu(refresh: bool) -> GpuInfo:
    """The fake GPU check, run in the helper: a ready GPU, described differently when checked again."""
    log.info("Fake GPU check (refresh=%s)", refresh)
    return GPU_REFRESHED if refresh else GPU_READY


def check_gpu_slowly(refresh: bool) -> GpuInfo:
    """``check_gpu`` after a wait: ``GPU_CHECK_SECONDS`` says how long, else a minute."""
    seconds = float(os.environ.get(GPU_CHECK_SECONDS, "60"))
    log.info("Fake GPU check: waiting %.1f s", seconds)
    time.sleep(seconds)
    return check_gpu(refresh)


def crash_checking_gpu(refresh: bool) -> GpuInfo:
    """A GPU check that takes the helper down with it, as a broken driver can."""
    os._exit(CRASH_EXIT_CODE)


def start_slowly(conn: PipeConnection, options: helper.HelperOptions) -> None:
    """A helper process that waits ``SLOW_START_S`` before it gets going (tests make it ``helper._helper_main``)."""
    time.sleep(SLOW_START_S)
    helper._helper_main(conn, options)
