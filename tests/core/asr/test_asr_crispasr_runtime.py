"""The CrispASR CUDA pack: install, verify, resume, replace, remove (a tiny fake wheel served locally)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from helpers.fake_pack import dll_bytes, make_pack
from whisp.core.asr import crispasr_runtime as rt
from whisp.core.asr.downloads import DownloadCancelled, DownloadError


@pytest.fixture
def pack(file_server) -> rt.RuntimePack:
    return make_pack(
        file_server,
        {
            "cudart.dll": dll_bytes(1, 30_000),
            "ggml-cuda.dll": dll_bytes(2, 120_000),
            "crispasr.dll": dll_bytes(3, 9_000),
        },
    )


def test_install_keeps_only_the_listed_dlls_and_records_the_pack(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "runtime" / "crispasr-fake"
    progress: list[tuple[int, int]] = []

    rt.install_pack(pack, lambda done, total: progress.append((done, total)), directory=target)

    assert sorted(p.name for p in target.iterdir()) == sorted(
        ["cudart.dll", "ggml-cuda.dll", "crispasr.dll", rt.PACK_MANIFEST]
    )
    assert (target / "ggml-cuda.dll").read_bytes() == dll_bytes(2, 120_000)
    assert rt.pack_installed(pack, target)
    assert progress[-1] == (pack.size, pack.size)
    assert not target.with_name("crispasr-fake.partial").exists()


def test_a_second_install_downloads_nothing(pack: rt.RuntimePack, file_server, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    rt.install_pack(pack, directory=target)
    gets = len(file_server.requests)
    seen: list[tuple[int, int]] = []
    rt.install_pack(pack, lambda done, total: seen.append((done, total)), directory=target)
    assert len(file_server.requests) == gets
    assert seen == [(pack.size, pack.size)]


def test_a_missing_or_resized_dll_means_not_installed(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    assert not rt.pack_installed(pack, target)
    rt.install_pack(pack, directory=target)
    (target / "cudart.dll").write_bytes(b"short")
    assert not rt.pack_installed(pack, target)
    (target / "cudart.dll").unlink()
    assert not rt.pack_installed(pack, target)


def test_a_manifest_from_another_pack_means_not_installed(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    rt.install_pack(pack, directory=target)
    other = rt.RuntimePack("another-pack", pack.folder, pack.wheel)
    assert not rt.pack_installed(other, target)


def test_an_unreadable_manifest_means_not_installed(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    rt.install_pack(pack, directory=target)
    (target / rt.PACK_MANIFEST).write_text("{not json", encoding="utf-8")
    assert not rt.pack_installed(pack, target)


def test_a_dll_that_fails_its_checksum_fails_the_install(file_server, tmp_path: Path) -> None:
    bad = make_pack(
        file_server, {"cudart.dll": dll_bytes(4, 20_000), "crispasr.dll": dll_bytes(5, 5_000)}, corrupt="crispasr.dll"
    )
    target = tmp_path / "crispasr-fake"
    with pytest.raises(DownloadError, match="damaged"):
        rt.install_pack(bad, directory=target)
    assert not target.exists()


def test_cancelling_keeps_nothing_installed(pack: rt.RuntimePack, tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    target = tmp_path / "crispasr-fake"
    with pytest.raises(DownloadCancelled):
        rt.install_pack(pack, cancel=cancel, directory=target)
    assert not rt.pack_installed(pack, target)


def test_a_new_pack_replaces_an_old_one(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    target.mkdir()
    (target / "old.dll").write_bytes(b"old")
    rt.install_pack(pack, directory=target)
    assert not (target / "old.dll").exists() and rt.pack_installed(pack, target)


def test_remove_deletes_the_pack_and_leftovers(pack: rt.RuntimePack, tmp_path: Path) -> None:
    target = tmp_path / "crispasr-fake"
    rt.install_pack(pack, directory=target)
    target.with_name("crispasr-fake.partial").mkdir()
    rt.remove_pack(pack, target)
    assert not target.exists() and not target.with_name("crispasr-fake.partial").exists()
    rt.remove_pack(pack, target)  # nothing left: still fine


def test_not_enough_disk_space_is_a_plain_message(
    pack: rt.RuntimePack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Usage:
        free = 1000

    monkeypatch.setattr(rt.shutil, "disk_usage", lambda _path: Usage())
    with pytest.raises(DownloadError, match="free disk space"):
        rt.install_pack(pack, directory=tmp_path / "crispasr-fake")


def test_drivers_from_the_r570_series_run_the_cuda_12_8_build() -> None:
    assert rt.nvidia_driver_ok(570) and rt.nvidia_driver_ok(617)
    assert not rt.nvidia_driver_ok(566) and not rt.nvidia_driver_ok(0)


def test_the_vram_estimate_grows_with_the_model() -> None:
    assert rt.vram_needed_mb(500 * 2**20) < rt.vram_needed_mb(900 * 2**20)
    assert 1500 < rt.vram_needed_mb(504498240) < 3000  # Nano: a few GB at most, nowhere near Parakeet's 3.4 GB


def test_a_locked_old_pack_keeps_the_download_for_a_retry_and_stays_installed(
    pack: rt.RuntimePack, file_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "crispasr-fake"
    old = rt.RuntimePack("old-pack", pack.folder, pack.wheel)
    rt.install_pack(old, directory=target)
    real_replace = rt.os.replace

    def locked(src, dst):
        if Path(dst) == target.with_name("crispasr-fake.old"):
            raise PermissionError("in use")  # Windows: a helper still has the old DLLs open
        real_replace(src, dst)

    monkeypatch.setattr(rt.os, "replace", locked)
    gets = len(file_server.requests)
    with pytest.raises(DownloadError, match="in use"):
        rt.install_pack(pack, directory=target)
    assert rt.pack_installed(old, target)  # the old pack is untouched
    assert (target.with_name("crispasr-fake.partial") / rt.PACK_MANIFEST).is_file()  # and so is the new one

    monkeypatch.setattr(rt.os, "replace", real_replace)
    rt.install_pack(pack, directory=target)
    assert rt.pack_installed(pack, target)
    assert len(file_server.requests) == gets + 1  # one download in all: the retry reused the first
