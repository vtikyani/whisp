"""The speech model catalog: pinned, complete and consistent with onnx-asr and the settings."""

from __future__ import annotations

import fnmatch
import re
from pathlib import PurePosixPath

import pytest
from onnx_asr.loader import create_asr_resolver

from whisp.core.asr import crispasr_runtime
from whisp.core.asr.catalog import CATALOG, COHERE_NANO, RUNTIME_CRISPASR, RUNTIME_ONNX, ModelInfo, get_model
from whisp.storage.settings import TranscriptionSettings

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(params=CATALOG, ids=lambda info: info.id)
def model(request: pytest.FixtureRequest) -> ModelInfo:
    return request.param


def test_ids_are_unique_and_lookup_works() -> None:
    ids = [info.id for info in CATALOG]
    assert len(ids) == len(set(ids))
    for info in CATALOG:
        assert get_model(info.id) is info
    with pytest.raises(KeyError):
        get_model("no-such-model")


def test_the_default_setting_is_the_one_recommended_model() -> None:
    default = TranscriptionSettings().model_id
    assert [info.id for info in CATALOG if info.recommended] == [default]
    assert get_model(default).languages == ("en",)


def test_display_fields(model: ModelInfo) -> None:
    assert model.name and model.description and model.description.endswith(".")
    assert 1 <= model.accuracy <= 5 and 1 <= model.speed <= 5
    assert model.license and model.license_url.startswith("https://")
    assert model.attribution


def test_revision_is_a_pinned_commit(model: ModelInfo) -> None:
    assert HEX40.match(model.revision)
    assert "/" in model.repo_id


def test_languages_are_codes(model: ModelInfo) -> None:
    assert model.languages[0] == "en"
    assert len(set(model.languages)) == len(model.languages)
    assert all(re.fullmatch(r"[a-z]{2,3}", code) for code in model.languages)


def test_language_counts() -> None:
    assert get_model("parakeet-tdt-0.6b-v2").languages == ("en",)
    assert len(get_model("parakeet-tdt-0.6b-v3").languages) == 25
    whisper = get_model("whisper-large-v3-turbo")
    assert len(whisper.languages) == 100  # Whisper's 99 languages plus Cantonese
    assert "jv" in whisper.languages and "jw" not in whisper.languages


def test_each_model_has_a_gpu_and_a_cpu_variant(model: ModelInfo) -> None:
    assert [v.key for v in model.variants] == ["gpu", "cpu"]
    if model.runtime == RUNTIME_ONNX:
        assert model.variant("cpu").quantization == "int8"
        assert model.variant("gpu").quantization in (None, "fp16")
    assert model.variant("cpu").size < model.variant("gpu").size
    with pytest.raises(KeyError):
        model.variant("tpu")


def test_files_are_pinned_and_safe(model: ModelInfo) -> None:
    for variant in model.variants:
        paths = [f.path for f in variant.files]
        assert len(paths) == len(set(paths))
        for item in variant.files:
            assert item.size > 0
            assert HEX64.match(item.sha256), item.path
            path = PurePosixPath(item.path)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in item.path


def test_onnx_asr_finds_every_file_it_needs(model: ModelInfo, tmp_path) -> None:
    """onnx-asr's own file patterns for the model type must match exactly one listed file each."""
    if model.runtime != RUNTIME_ONNX:
        pytest.skip("not an onnx-asr model")
    model_type = create_asr_resolver(model.onnx_asr_name, tmp_path, offline=True).model_type
    for variant in model.variants:
        listed = [f.path for f in variant.files]
        patterns = model_type._get_model_files(variant.quantization)
        for key, pattern in patterns.items():
            matches = [p for p in listed if _glob_matches(pattern, p)]
            assert len(matches) == 1, f"{model.id} {variant.key}: {key} pattern {pattern!r} matched {matches}"
        assert "config.json" in listed, "the config sets the feature size (128 mel bins)"


def test_external_weights_are_listed_next_to_their_graphs() -> None:
    parakeet = get_model("parakeet-tdt-0.6b-v2").variant("gpu")
    assert {f.path for f in parakeet.files} >= {"encoder-model.onnx", "encoder-model.onnx.data"}


def test_attribution_credits_the_authors() -> None:
    for model_id in ("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3"):
        info = get_model(model_id)
        assert info.license == "CC-BY-4.0"
        assert "NVIDIA" in info.attribution and "istupakov" in info.attribution
        assert "CC BY 4.0" in info.attribution
    whisper = get_model("whisper-large-v3-turbo")
    assert whisper.license == "MIT" and "OpenAI" in whisper.attribution


def test_only_one_model_is_not_run_by_onnx_runtime() -> None:
    assert [m.id for m in CATALOG if m.runtime == RUNTIME_CRISPASR] == [COHERE_NANO.id]
    assert all(m.runtime in (RUNTIME_ONNX, RUNTIME_CRISPASR) for m in CATALOG)
    assert all(m.onnx_asr_name for m in CATALOG if m.runtime == RUNTIME_ONNX)


def test_cohere_nano_is_listed_after_the_onnx_models_and_is_not_the_default() -> None:
    assert get_model("cohere-transcribe-2.0-nano") is COHERE_NANO
    assert [m.id for m in CATALOG][-1] == COHERE_NANO.id
    assert not COHERE_NANO.recommended


def test_cohere_nano_languages_are_the_fourteen_of_its_model_card() -> None:
    assert COHERE_NANO.languages[0] == "en"
    assert sorted(COHERE_NANO.languages) == sorted(
        ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
    )
    assert COHERE_NANO.multilingual


def test_cohere_nano_is_one_pinned_8_bit_gguf_in_both_variants() -> None:
    gpu, cpu = COHERE_NANO.variant("gpu"), COHERE_NANO.variant("cpu")
    assert gpu.files == cpu.files
    (gguf,) = cpu.files
    assert gguf.path == "cohere-transcribe-2-nano-q8_0.gguf"
    assert gguf.size == 504498240
    assert gguf.sha256 == "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037"
    assert gpu.quantization == cpu.quantization == "q8_0"
    assert COHERE_NANO.repo_id == "cstr/cohere-transcribe-2.0-nano-GGUF"


def test_only_the_gpu_variant_downloads_the_cuda_libraries() -> None:
    gpu, cpu = COHERE_NANO.variant("gpu"), COHERE_NANO.variant("cpu")
    assert cpu.runtime_pack is None
    assert gpu.runtime_pack is crispasr_runtime.CUDA_PACK
    assert gpu.size == sum(f.size for f in gpu.files) + crispasr_runtime.CUDA_PACK.size
    assert cpu.size == sum(f.size for f in cpu.files)
    assert COHERE_NANO.has_own_cuda
    assert not any(m.has_own_cuda for m in CATALOG if m.runtime == RUNTIME_ONNX)


def test_cohere_nano_credits_cohere_the_converter_and_crispasr() -> None:
    assert COHERE_NANO.license == "Apache-2.0"
    for name in ("Cohere", "Apache License 2.0", "cstr", "CrispASR", "MIT"):
        assert name in COHERE_NANO.attribution


def test_the_cuda_pack_is_pinned_to_the_crispasr_wheel_in_pyproject() -> None:
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).parents[3] / "pyproject.toml").read_text(encoding="utf-8"))
    assert f"crispasr=={crispasr_runtime.CRISPASR_VERSION}" in pyproject["project"]["dependencies"]
    wheel = crispasr_runtime.CUDA_PACK.wheel
    assert f"/v{crispasr_runtime.CRISPASR_VERSION}/" in wheel.url
    assert wheel.url.startswith("https://github.com/CrispStrobe/CrispASR/releases/download/")
    assert wheel.version == f"{crispasr_runtime.CRISPASR_VERSION}+cuda"
    assert HEX64.match(wheel.sha256)
    names = [d.name for d in wheel.dlls]
    assert len(names) == len(set(names)) and crispasr_runtime.LIBRARY in names
    assert {"ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll"} <= set(names)
    assert all(d.size > 0 and HEX64.match(d.sha256) and d.archive_path == f"crispasr/{d.name}" for d in wheel.dlls)


def _glob_matches(pattern: str, path: str) -> bool:
    """Path.glob semantics for onnx-asr's patterns: ``?`` is one character, ``**/`` any folder prefix."""
    if pattern.startswith("**/"):
        name = pattern[3:]
        return fnmatch.fnmatchcase(PurePosixPath(path).name, name)
    return "/" not in path and fnmatch.fnmatchcase(path, pattern)
