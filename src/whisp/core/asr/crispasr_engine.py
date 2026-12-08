"""CrispAsrEngine: load a GGUF speech model with CrispASR and turn audio into text.

This is the engine for models whose catalog entry says ``runtime="crispasr"`` (today: Cohere Transcribe 2
Nano). ``engine.load_engine`` picks it; the helper process and the service see the same ``AsrEngine`` as
for the ONNX models. Where the native libraries come from: ``crispasr_runtime``.

Loading
-------
The GGUF is opened with ``crispasr.Session(..., backend="cohere_v2")``. On the GPU the CUDA build from the
downloaded pack is used (``crispasr_runtime.CUDA_PACK``), otherwise the CPU build that ships with Whisp.
CrispASR starts its CUDA backend only if the driver and the pack's libraries work, and otherwise runs the
model on the CPU without saying so, so after opening, the engine asks ggml which devices exist. If the GPU
was asked for but isn't there, the model is opened again on the CPU and ``notice`` says why, like the ONNX
engine. Before trying the GPU the engine checks what it can know cheaply: an NVIDIA card with a recent
enough driver, the pack on disk, and free graphics memory.

What the model does with audio
------------------------------
* The language is detected by the model unless Whisp is told one it supports (``languages`` in the catalog).
* Transcripts are verbatim ("um", "you know" stay): CrispASR's Python ``Session`` has no switch for the
  model's clean mode, and clean mode dropped words in testing ("domain controller" became "main
  controller"). Whisp's own text rules remove fillers when the setting is on (``core/text/rules.py``).
* Word timestamps are computed (the Session turns them on) and ignored.
* Audio is cut at quiet moments into passes of at most ``MAX_PASS_S``; the model's own limit is 35 s.

Silence
-------
Like Whisper, the model transcribes noise (its model card says so), so a result of ``CHECK_MAX_WORDS`` or
fewer words is double-checked with the bundled Silero VAD and dropped if the audio holds no speech
(``engine.VoiceCheck``; see "Whisper and silence" in ``engine.py``).
"""

from __future__ import annotations

import ctypes
import gc
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from whisp.core import hardware
from whisp.core.asr import crispasr_runtime
from whisp.core.asr.engine import (
    CPU,
    CPU_NAME,
    CUDA,
    CUT_SEARCH_S,
    MIN_SAMPLES,
    MSG_CLOSED,
    MSG_FILES_MISSING,
    MSG_GPU_INACTIVE,
    MSG_GPU_LOAD_FAILED,
    MSG_GPU_LOW_MEMORY,
    MSG_GPU_NO_VARIANT,
    MSG_LOAD_FAILED,
    MSG_NO_MEMORY,
    MSG_NOT_INSTALLED,
    EngineError,
    EngineSpec,
    VoiceCheck,
    _clean_audio,
    _pad,
    _speech_like,
    _split_long,
)
from whisp.core.text.scripts import join_spoken
from whisp.core.types import SAMPLE_RATE

log = logging.getLogger(__name__)

BACKEND = "cohere_v2"
"""CrispASR's name for the Cohere Transcribe 2 runtime (the GGUF says so too; naming it skips a guess)."""
MAX_PASS_S = 34.0
"""Longer audio is cut at quiet moments and recognised in parts; the model takes 35 s at a time."""
CHECK_MAX_WORDS = 3
CHECK_MAX_CHARS = 16
"""Results this short are checked for speech (see the module docstring). Both limits apply: Chinese, Japanese and
Korean have no spaces, so a long sentence in them is one "word" and only its length says it isn't a noise result."""
GGML_DEVICE_TYPE_GPU = 1

MSG_GPU_NO_NVIDIA = "No NVIDIA graphics card found, so the model runs on the CPU."
MSG_GPU_DRIVER_OLD = (
    "Your NVIDIA driver is too old for this model on the GPU (needs {minimum} or newer). "
    "Update it from nvidia.com. Using the CPU."
)
MSG_GPU_NO_PACK = "The GPU libraries for this model aren't downloaded, so it runs on the CPU."
MSG_NO_LIBRARY = "Whisp's speech library for this model is missing. Reinstall Whisp."


class CrispAsrEngine:
    """A GGUF speech model loaded in CrispASR. See the module docstring."""

    def __init__(self, spec: EngineSpec) -> None:
        self._spec = spec
        self._info = spec.model
        self._threads = spec.cpu_threads or max(1, hardware.detect().performance_cores)
        self._session: Any = None
        self._device = CPU
        self._device_name = CPU_NAME
        self._variant = ""
        self._notice: str | None = None
        self._voice = VoiceCheck()
        self._max_pass = int(MAX_PASS_S * SAMPLE_RATE)
        self._load()

    # -- AsrEngine ---------------------------------------------------------------------------

    @property
    def device(self) -> str:
        return self._device

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def notice(self) -> str | None:
        return self._notice

    @notice.setter
    def notice(self, value: str | None) -> None:
        self._notice = value

    def transcribe(self, samples: np.ndarray, language: str) -> tuple[str, str | None]:
        session = self._session
        if session is None:
            raise EngineError(MSG_CLOSED)
        audio = _clean_audio(samples)
        forced = self._forced_language(language)
        if audio.size == 0:
            return "", self._result_language(language)
        texts: list[str] = []
        for piece in _split_long(audio, self._max_pass, int(CUT_SEARCH_S * SAMPLE_RATE)):
            text = self._transcribe_one(_pad(piece, MIN_SAMPLES), forced)
            if text:
                texts.append(text)
        text = join_spoken(texts)
        if not any(ch.isalnum() for ch in text):
            text = ""  # punctuation alone isn't something anyone said
        elif _is_short(text) and not self._voice.has_speech(audio):
            log.info("Dropped a %d-word result: the audio has no speech in it", len(text.split()))
            text = ""
        return text, self._result_language(language)

    def close(self) -> None:
        session, self._session = self._session, None
        self._voice.close()
        if session is not None:
            try:
                session.close()
            except Exception:
                log.exception("Closing the CrispASR session failed")
            del session
            gc.collect()

    # -- recognising -------------------------------------------------------------------------

    def _transcribe_one(self, samples: npt.NDArray[np.float32], language: str | None) -> str:
        segments = self._session.transcribe(samples, sample_rate=SAMPLE_RATE, language=language)
        return " ".join(part for part in (segment.text.strip() for segment in segments) if part)

    def warm_up(self) -> None:
        """Run the model once on silence and on speech-like sound of a few lengths.

        The first run on a fresh session pays for the backend's set-up (CUDA kernels and graphs, memory
        pools); doing it here keeps it out of the first dictation.
        """
        if self._session is None:
            return
        started = time.perf_counter()
        self._transcribe_one(np.zeros(MIN_SAMPLES, dtype=np.float32), None)
        for index, seconds in enumerate((2.0, 5.0)):
            self._transcribe_one(_speech_like(seconds, seed=index), None)
        log.info("Warmed up %s in %.0f ms", self._info.id, (time.perf_counter() - started) * 1000)

    # -- loading -------------------------------------------------------------------------------

    def _load(self) -> None:
        folders = self._spec.folders
        attempts: list[tuple[str, bool]] = []
        if self._spec.use_cuda:
            if "gpu" in folders:
                attempts.append(("gpu", True))
            else:
                self._notice = MSG_GPU_NO_VARIANT
        cpu_variant = "cpu" if "cpu" in folders else "gpu" if "gpu" in folders else None
        if cpu_variant is None:
            raise EngineError(MSG_NOT_INSTALLED)
        attempts.append((cpu_variant, False))
        for variant, cuda in attempts:
            if cuda:
                obstacle = self._cuda_obstacle(variant)
                if obstacle is not None:
                    self._notice = obstacle
                    continue
            started = time.perf_counter()
            try:
                session, gpu_name = self._open(variant, cuda)
            except Exception as exc:
                if not cuda:
                    raise _load_error(exc) from exc
                log.exception("Loading %s (%s) on the GPU failed", self._info.id, variant)
                self._notice = MSG_GPU_LOAD_FAILED
                gc.collect()
                continue
            if cuda and gpu_name is None:
                log.warning("CrispASR didn't start a CUDA device for %s; trying the CPU", self._info.id)
                self._notice = MSG_GPU_INACTIVE
                session.close()
                del session
                gc.collect()
                continue
            self._session = session
            self._variant = variant
            self._device = CUDA if cuda else CPU
            self._device_name = (gpu_name or "NVIDIA GPU") if cuda else CPU_NAME
            log.info(
                "Loaded %s (%s files) on %s in %.1f s%s",
                self._info.id,
                variant,
                self._device_name if cuda else f"the CPU ({self._threads} threads)",
                time.perf_counter() - started,
                f"; {self._notice}" if self._notice else "",
            )
            return
        raise EngineError(MSG_LOAD_FAILED)

    def _cuda_obstacle(self, variant: str) -> str | None:
        """Why the GPU can't be used for this variant right now, or None."""
        nvidia = hardware.detect().nvidia
        if nvidia is None:
            return MSG_GPU_NO_NVIDIA
        if not crispasr_runtime.nvidia_driver_ok(nvidia.driver_major):
            return MSG_GPU_DRIVER_OLD.format(minimum=crispasr_runtime.MIN_DRIVER_MAJOR)
        if not crispasr_runtime.pack_installed():
            return MSG_GPU_NO_PACK
        weights = sum(f.size for f in self._info.variant(variant).files)
        need_mb = crispasr_runtime.vram_needed_mb(weights)
        free_mb = hardware.nvidia_free_vram_mb()
        if free_mb is not None and free_mb < need_mb:
            log.warning("Only %d MB of VRAM free; %s needs about %d MB", free_mb, self._info.id, need_mb)
            return MSG_GPU_LOW_MEMORY.format(free=free_mb / 1024, need=need_mb / 1024)
        return None

    def _open(self, variant: str, cuda: bool) -> tuple[Any, str | None]:
        """Open the GGUF. Returns the session and the name of the CUDA device it can use (None if there's none)."""
        gguf = self._gguf_path(variant)
        lib_path, cuda_build = crispasr_runtime.resolve_library(cuda)
        try:
            import crispasr
        except ImportError as exc:
            log.error("The crispasr package is missing: %s", exc)
            raise EngineError(MSG_NO_LIBRARY) from exc
        session = crispasr.Session(
            str(gguf), lib_path=lib_path, n_threads=self._threads, backend=BACKEND, use_gpu=cuda and cuda_build
        )
        return session, _cuda_device_name(session, lib_path) if cuda else None

    def _gguf_path(self, variant: str) -> Path:
        folder = self._spec.folders[variant]
        for item in self._info.variant(variant).files:
            if item.path.endswith(".gguf"):
                path = folder / item.path
                if not path.is_file():
                    raise FileNotFoundError(path)
                return path
        raise FileNotFoundError(f"{self._info.id} has no GGUF file")

    # -- languages -------------------------------------------------------------------------------

    def _forced_language(self, language: str) -> str | None:
        """The language to make the model use; None = let it detect."""
        return language if language != "auto" and language in self._info.languages else None

    def _result_language(self, language: str) -> str | None:
        """The model detects the language but doesn't report it, so only a language Whisp set is known."""
        return self._forced_language(language)


def _is_short(text: str) -> bool:
    return len(text.split()) <= CHECK_MAX_WORDS and len(text) <= CHECK_MAX_CHARS


def _cuda_device_name(session: Any, lib_path: str | None) -> str | None:
    """Name of a CUDA device in ggml's registry, or None. Asked of the libraries that opened the session."""
    libs: list[Any] = [getattr(session, "_lib", None)]
    if lib_path:
        for name in ("ggml.dll", "ggml-base.dll"):
            try:
                libs.append(ctypes.CDLL(str(Path(lib_path).with_name(name))))
            except OSError:
                continue
    return _gpu_device_name([lib for lib in libs if lib is not None])


def _gpu_device_name(libs: list[Any]) -> str | None:
    """Description of the first GPU in ggml's device list, or None.

    The four functions come from different DLLs on Windows (the device registry is in ``ggml.dll``, a device's
    type and description in ``ggml-base.dll``) and from one library elsewhere, so each is looked up in turn.
    """

    def find(name: str) -> Any:
        return next((getattr(lib, name) for lib in libs if hasattr(lib, name)), None)

    count, get = find("ggml_backend_dev_count"), find("ggml_backend_dev_get")
    kind, describe = find("ggml_backend_dev_type"), find("ggml_backend_dev_description")
    if None in (count, get, kind, describe):
        log.warning("ggml's device list isn't available in the CrispASR libraries")
        return None
    try:
        count.restype = ctypes.c_size_t
        get.argtypes = [ctypes.c_size_t]
        get.restype = ctypes.c_void_p
        kind.argtypes = [ctypes.c_void_p]
        kind.restype = ctypes.c_int
        describe.argtypes = [ctypes.c_void_p]
        describe.restype = ctypes.c_char_p
        for index in range(int(count())):
            device = get(index)
            if kind(device) == GGML_DEVICE_TYPE_GPU:
                return (describe(device) or b"NVIDIA GPU").decode("utf-8", "replace")
    except (AttributeError, OSError, ctypes.ArgumentError) as exc:
        log.warning("Couldn't list ggml's devices: %s", exc)
    return None


def _load_error(exc: Exception) -> EngineError:
    if isinstance(exc, EngineError):
        return exc
    log.error("Loading the speech model failed: %s: %s", type(exc).__name__, exc)
    text = str(exc).lower()
    if isinstance(exc, MemoryError) or "bad allocation" in text or "out of memory" in text:
        return EngineError(MSG_NO_MEMORY)
    if isinstance(exc, FileNotFoundError):
        return EngineError(MSG_FILES_MISSING)
    return EngineError(MSG_LOAD_FAILED)
