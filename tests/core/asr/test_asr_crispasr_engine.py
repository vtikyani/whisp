"""CrispAsrEngine (Cohere Transcribe 2 Nano) and how ``load_engine`` picks it, with a fake ``crispasr`` package.

The real library needs a model file and, for the GPU, an NVIDIA card; these tests drive every decision the
engine makes around it: which build is loaded, which device it says it runs on and why, how audio is cut,
which language is asked for, and when a result is dropped as noise.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from whisp.core import hardware
from whisp.core.asr import crispasr_engine, crispasr_runtime, engine
from whisp.core.asr.catalog import COHERE_NANO, PARAKEET_V2
from whisp.core.asr.crispasr_engine import CrispAsrEngine
from whisp.core.asr.engine import EngineError, EngineSpec, OnnxAsrEngine, load_engine
from whisp.core.types import SAMPLE_RATE

GGUF = COHERE_NANO.variant("cpu").files[0].path


@dataclass
class FakeSegment:
    text: str


@dataclass
class FakeSession:
    """What ``crispasr.Session`` is to the engine: it opens, transcribes numpy audio, closes."""

    model_path: str
    lib_path: str | None
    n_threads: int
    backend: str
    use_gpu: bool
    calls: list[tuple[int, str | None]] = field(default_factory=list)
    closed: bool = False
    replies: list[str] = field(default_factory=list)
    _lib: object = None

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000, *, language: str | None = None):
        assert sample_rate == SAMPLE_RATE and pcm.dtype == np.float32
        assert np.isfinite(pcm).all(), "the model must never see NaN or infinity"
        self.calls.append((pcm.size, language))
        return [FakeSegment(self.replies.pop(0) if self.replies else "hello there world")]

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> list[FakeSession]:
    """Replace the ``crispasr`` package. Every opened session is appended to the returned list."""
    opened: list[FakeSession] = []

    def session(model_path, lib_path=None, n_threads=4, backend=None, *, use_gpu=None, **_kw) -> FakeSession:
        made = FakeSession(model_path, lib_path, n_threads, backend, bool(use_gpu))
        opened.append(made)
        return made

    module = types.ModuleType("crispasr")
    module.Session = session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "crispasr", module)
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware((), None, 8, 4))
    crispasr_runtime.forget_choice()
    yield opened
    crispasr_runtime.forget_choice()


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    made = {}
    for variant in ("gpu", "cpu"):
        folder = tmp_path / variant
        folder.mkdir()
        (folder / GGUF).write_bytes(b"gguf")
        made[variant] = folder
    return made


def spec(folders: dict[str, Path], *, use_cuda: bool = False, only: tuple[str, ...] = ("gpu", "cpu")) -> EngineSpec:
    return EngineSpec(COHERE_NANO, {k: v for k, v in folders.items() if k in only}, use_cuda=use_cuda)


def speech(seconds: float, level: float = 0.1) -> np.ndarray:
    return (np.random.default_rng(1).standard_normal(int(seconds * SAMPLE_RATE)) * level).astype(np.float32)


class StubVoice:
    def __init__(self, heard: bool) -> None:
        self.heard = heard
        self.checks = 0

    def has_speech(self, audio: np.ndarray) -> bool:
        self.checks += 1
        return self.heard

    def close(self) -> None:
        pass


# -- choosing the engine ---------------------------------------------------------------------------


def test_load_engine_picks_the_crispasr_engine_for_nano_and_onnx_for_the_rest(folders) -> None:
    assert engine._engine_class(spec(folders)) is CrispAsrEngine
    assert engine._engine_class(EngineSpec(PARAKEET_V2, {}, use_cuda=False)) is OnnxAsrEngine


# -- loading on the CPU ----------------------------------------------------------------------------


def test_the_cpu_variant_loads_the_gguf_with_the_cohere_backend_on_the_cpu_build(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    (session,) = sessions
    assert session.model_path == str(folders["cpu"] / GGUF)
    assert session.backend == "cohere_v2" and session.use_gpu is False
    assert session.lib_path is None  # crispasr's own library, the CPU wheel's
    assert session.n_threads == 4  # the CPU's performance cores
    assert (loaded.device, loaded.device_name, loaded.variant, loaded.notice) == ("cpu", "CPU", "cpu", None)


def test_a_cpu_thread_count_in_the_spec_wins(sessions, folders) -> None:
    CrispAsrEngine(EngineSpec(COHERE_NANO, {"cpu": folders["cpu"]}, use_cuda=False, cpu_threads=2))
    assert sessions[0].n_threads == 2


def test_only_the_gpu_variant_installed_still_runs_on_the_cpu(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders, only=("gpu",)))
    assert loaded.variant == "gpu" and loaded.device == "cpu"
    assert sessions[0].use_gpu is False


def test_nothing_installed_is_an_error(sessions) -> None:
    with pytest.raises(EngineError, match="isn't downloaded"):
        CrispAsrEngine(EngineSpec(COHERE_NANO, {}, use_cuda=False))


def test_a_missing_gguf_says_the_files_are_missing(sessions, folders) -> None:
    (folders["cpu"] / GGUF).unlink()
    with pytest.raises(EngineError, match="files are missing"):
        CrispAsrEngine(spec(folders))


def test_a_library_that_cannot_open_the_model_is_a_load_failure(sessions, monkeypatch, folders) -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("Failed to open the model")

    monkeypatch.setattr(sys.modules["crispasr"], "Session", broken)
    with pytest.raises(EngineError, match="couldn't be loaded"):
        CrispAsrEngine(spec(folders))


def test_running_out_of_memory_says_so(sessions, monkeypatch, folders) -> None:
    def broken(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(sys.modules["crispasr"], "Session", broken)
    with pytest.raises(EngineError, match="enough free memory"):
        CrispAsrEngine(spec(folders))


# -- loading on the GPU ----------------------------------------------------------------------------


@pytest.fixture
def gpu_ready(monkeypatch: pytest.MonkeyPatch, sessions, tmp_path: Path):
    """An NVIDIA card with a new driver and plenty of memory, the pack installed, and a CUDA device in ggml."""
    nvidia = hardware.NvidiaInfo("617.42", 617, "NVIDIA GeForce RTX 4070", 12282, 10000)
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware((), nvidia, 20, 8))
    monkeypatch.setattr(hardware, "nvidia_free_vram_mb", lambda: 10000)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(crispasr_runtime, "pack_dir", lambda *_: pack)
    monkeypatch.setattr(crispasr_runtime, "pack_installed", lambda *_: True)
    monkeypatch.setattr(crispasr_engine, "_cuda_device_name", lambda *_: "NVIDIA GeForce RTX 4070")
    return pack


def test_the_gpu_variant_loads_the_cuda_build_from_the_pack(gpu_ready, sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders, use_cuda=True))
    (session,) = sessions
    assert session.lib_path == str(gpu_ready / "crispasr.dll")
    assert session.use_gpu is True
    assert session.model_path == str(folders["gpu"] / GGUF)
    assert (loaded.device, loaded.device_name, loaded.variant, loaded.notice) == (
        "cuda",
        "NVIDIA GeForce RTX 4070",
        "gpu",
        None,
    )


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("no_nvidia", crispasr_engine.MSG_GPU_NO_NVIDIA),
        ("old_driver", crispasr_engine.MSG_GPU_DRIVER_OLD.format(minimum=crispasr_runtime.MIN_DRIVER_MAJOR)),
        ("no_pack", crispasr_engine.MSG_GPU_NO_PACK),
        ("low_vram", None),
    ],
)
def test_gpu_obstacles_fall_back_to_the_cpu_and_say_why(
    gpu_ready, sessions, folders, monkeypatch: pytest.MonkeyPatch, setup: str, message: str | None
) -> None:
    if setup == "no_nvidia":
        monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware((), None, 8, 4))
    elif setup == "old_driver":
        old = hardware.NvidiaInfo("535.10", 535, "NVIDIA GeForce RTX 3060", 12000, 11000)
        monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware((), old, 8, 4))
    elif setup == "no_pack":
        monkeypatch.setattr(crispasr_runtime, "pack_installed", lambda *_: False)
    else:
        monkeypatch.setattr(hardware, "nvidia_free_vram_mb", lambda: 300)
    loaded = CrispAsrEngine(spec(folders, use_cuda=True))
    assert loaded.device == "cpu" and loaded.variant == "cpu"
    assert loaded.notice and (message is None or loaded.notice == message)
    if message is None:
        assert "short of free memory" in loaded.notice
    assert [s.use_gpu for s in sessions] == [False]  # the GPU was never tried


def test_a_card_whose_cuda_backend_didnt_start_runs_on_the_cpu_with_a_notice(
    gpu_ready, sessions, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(crispasr_engine, "_cuda_device_name", lambda *_: None)
    loaded = CrispAsrEngine(spec(folders, use_cuda=True))
    assert loaded.device == "cpu" and loaded.notice == engine.MSG_GPU_INACTIVE
    first, second = sessions
    assert first.use_gpu is True and first.closed
    assert second.use_gpu is False and second.lib_path == first.lib_path  # one crispasr.dll per process


def test_a_gpu_load_that_raises_runs_on_the_cpu_with_a_notice(
    gpu_ready, sessions, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = sys.modules["crispasr"].Session
    attempts: list[bool] = []

    def flaky(*args, use_gpu=None, **kwargs):
        attempts.append(bool(use_gpu))
        if use_gpu:
            raise RuntimeError("CUDA error: out of memory")
        return real(*args, use_gpu=use_gpu, **kwargs)

    monkeypatch.setattr(sys.modules["crispasr"], "Session", flaky)
    loaded = CrispAsrEngine(spec(folders, use_cuda=True))
    assert attempts == [True, False]
    assert loaded.device == "cpu" and loaded.notice == engine.MSG_GPU_LOAD_FAILED


def test_asking_for_the_gpu_without_the_gpu_variant_says_so(gpu_ready, sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders, use_cuda=True, only=("cpu",)))
    assert loaded.device == "cpu" and loaded.notice == engine.MSG_GPU_NO_VARIANT


def test_load_engine_reloads_on_the_cpu_when_the_first_gpu_runs_fail(
    gpu_ready, sessions, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_warm_up(self: CrispAsrEngine) -> None:
        if self.device == "cuda":
            raise RuntimeError("CUDA error")

    monkeypatch.setattr(CrispAsrEngine, "warm_up", failing_warm_up)
    loaded = load_engine(spec(folders, use_cuda=True))
    assert loaded.device == "cpu" and loaded.notice == engine.MSG_GPU_LOAD_FAILED
    assert sessions[0].closed and not sessions[1].closed


def test_load_engine_warms_the_model_up_before_returning(sessions, folders) -> None:
    load_engine(spec(folders))
    (session,) = sessions
    assert len(session.calls) == 3  # silence, then two speech-like clips


# -- the one library per process rule --------------------------------------------------------------


def test_the_first_library_choice_holds_for_the_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = tmp_path / "pack"
    monkeypatch.setattr(crispasr_runtime, "pack_installed", lambda *_: True)
    crispasr_runtime.forget_choice()
    try:
        assert crispasr_runtime.resolve_library(False, pack) == (None, False)
        assert crispasr_runtime.resolve_library(True, pack) == (None, False)  # the CPU library stays
        crispasr_runtime.forget_choice()
        assert crispasr_runtime.resolve_library(True, pack) == (str(pack / "crispasr.dll"), True)
        assert crispasr_runtime.resolve_library(False, pack) == (str(pack / "crispasr.dll"), True)
    finally:
        crispasr_runtime.forget_choice()


def test_without_the_pack_the_gpu_choice_is_the_cpu_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crispasr_runtime, "pack_installed", lambda *_: False)
    crispasr_runtime.forget_choice()
    try:
        assert crispasr_runtime.resolve_library(True, tmp_path) == (None, False)
    finally:
        crispasr_runtime.forget_choice()


# -- recognising -----------------------------------------------------------------------------------


def test_text_comes_back_trimmed_and_joined(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    sessions[0].replies = ["  so the domain controller is down  "]
    assert loaded.transcribe(speech(2), "auto") == ("so the domain controller is down", None)


def test_the_language_is_asked_for_only_when_the_model_supports_it(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    seen = []
    for language in ("auto", "de", "hi", "xx"):
        loaded.transcribe(speech(2), language)
        seen.append(sessions[0].calls[-1][1])
    assert seen == [None, "de", None, None]  # Hindi isn't one of the model's 14 languages


def test_the_result_language_is_known_only_when_one_was_set(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    assert loaded.transcribe(speech(2), "fr")[1] == "fr"
    assert loaded.transcribe(speech(2), "auto")[1] is None
    assert loaded.transcribe(speech(2), "hi")[1] is None


def test_long_audio_is_cut_into_passes_the_model_can_take(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    sessions[0].replies = ["first part of it", "second part of it", "and the third part"]
    text, _ = loaded.transcribe(speech(80), "en")
    assert text == "first part of it second part of it and the third part"
    sizes = [size for size, _ in sessions[0].calls]
    assert len(sizes) == 3 and all(size <= crispasr_engine.MAX_PASS_S * SAMPLE_RATE for size in sizes)
    assert sum(sizes) == 80 * SAMPLE_RATE


def test_short_audio_is_padded_to_half_a_second(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    loaded.transcribe(speech(0.1), "en")
    assert sessions[0].calls[-1][0] == engine.MIN_SAMPLES


def test_empty_audio_is_empty_text_without_asking_the_model(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    assert loaded.transcribe(np.zeros(0, dtype=np.float32), "en") == ("", "en")
    assert loaded.transcribe(np.zeros(0, dtype=np.float32), "auto") == ("", None)
    assert sessions[0].calls == []


def test_punctuation_alone_is_not_text(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    sessions[0].replies = ["..."]
    assert loaded.transcribe(speech(2), "en")[0] == ""


@pytest.mark.parametrize(("heard", "kept"), [(False, ""), (True, "you")])
def test_a_short_result_is_kept_only_if_the_audio_has_speech(sessions, folders, heard: bool, kept: str) -> None:
    loaded = CrispAsrEngine(spec(folders))
    loaded._voice = StubVoice(heard)  # type: ignore[assignment]
    sessions[0].replies = ["you"]
    assert loaded.transcribe(speech(1), "en")[0] == kept
    assert loaded._voice.checks == 1  # type: ignore[attr-defined]


def test_a_longer_result_is_not_second_guessed(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    loaded._voice = StubVoice(False)  # type: ignore[assignment]
    sessions[0].replies = ["this is more than three words"]
    assert loaded.transcribe(speech(2), "en")[0] == "this is more than three words"
    assert loaded._voice.checks == 0  # type: ignore[attr-defined]


def test_non_finite_samples_do_not_reach_the_model(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    audio = speech(1)
    audio[10] = np.nan
    loaded.transcribe(audio, "en")  # FakeSession asserts the dtype; nan_to_num must have run without error
    assert sessions[0].calls[-1][0] == audio.size


# -- closing ---------------------------------------------------------------------------------------


def test_close_ends_the_session_and_the_engine_cannot_be_used_after(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    loaded.close()
    assert sessions[0].closed
    with pytest.raises(EngineError, match="unloaded"):
        loaded.transcribe(speech(1), "en")
    loaded.close()  # twice is fine


# -- finding the GPU in ggml's device list -----------------------------------------------------------


class FakeFunction:
    """A ctypes function: callable, with the ``restype`` and ``argtypes`` ctypes lets callers set."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self.restype = None
        self.argtypes = None

    def __call__(self, *args):
        return self.fn(*args)


def fake_lib(**functions) -> types.SimpleNamespace:
    return types.SimpleNamespace(**{name: FakeFunction(fn) for name, fn in functions.items()})


DEVICES = {1: (0, b"13th Gen Intel(R) Core(TM) i9-12900K"), 2: (1, b"NVIDIA GeForce RTX 4070")}  # id -> (type, text)


def test_the_gpu_is_found_when_ggml_spreads_its_device_functions_over_two_dlls() -> None:
    """On Windows the registry (count, get) is in ggml.dll and a device's type and description in ggml-base.dll."""
    registry = fake_lib(ggml_backend_dev_count=lambda: 2, ggml_backend_dev_get=lambda index: index + 1)
    base = fake_lib(
        ggml_backend_dev_type=lambda dev: DEVICES[dev][0], ggml_backend_dev_description=lambda d: DEVICES[d][1]
    )
    assert crispasr_engine._gpu_device_name([types.SimpleNamespace(), registry, base]) == "NVIDIA GeForce RTX 4070"


def test_no_gpu_in_the_device_list_is_none() -> None:
    registry = fake_lib(ggml_backend_dev_count=lambda: 1, ggml_backend_dev_get=lambda index: 1)
    base = fake_lib(ggml_backend_dev_type=lambda dev: 0, ggml_backend_dev_description=lambda d: b"CPU")
    assert crispasr_engine._gpu_device_name([registry, base]) is None


def test_a_missing_device_function_means_no_gpu_instead_of_an_error() -> None:
    registry = fake_lib(ggml_backend_dev_count=lambda: 1, ggml_backend_dev_get=lambda index: 1)
    assert crispasr_engine._gpu_device_name([registry]) is None
    assert crispasr_engine._gpu_device_name([]) is None


@pytest.mark.parametrize(
    ("text", "short"),
    [
        ("you", True),
        ("Thank you.", True),
        ("so", True),
        ("one two three", True),
        ("one two three four", False),
        ("ありがとうございました", True),
        ("今日は会議が三時からあります。よろしくお願いします。", False),
        ("이것은 긴 문장입니다만", True),
        ("internationalization-of-everything", False),
    ],
)
def test_which_results_count_as_short_enough_to_check(text: str, short: bool) -> None:
    assert crispasr_engine._is_short(text) is short


def test_a_long_unspaced_sentence_is_not_dropped_by_the_voice_check(sessions, folders) -> None:
    loaded = CrispAsrEngine(spec(folders))
    loaded._voice = StubVoice(False)  # type: ignore[assignment]
    sentence = "今日は会議が三時からあります。よろしくお願いします。"
    sessions[0].replies = [sentence]
    assert loaded.transcribe(speech(2), "ja")[0] == sentence
    assert loaded._voice.checks == 0  # type: ignore[attr-defined]
