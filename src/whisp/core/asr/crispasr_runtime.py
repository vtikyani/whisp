"""The CrispASR native libraries: where they come from and how they are found.

Cohere Transcribe 2 Nano runs on CrispASR (https://github.com/CrispStrobe/CrispASR), a C++/ggml
runtime, through its Python package (``crispasr``), which loads ``crispasr.dll`` with ``ctypes``.
Two builds of the same CrispASR release are used:

CPU build
    The ``crispasr`` wheel from PyPI, a regular dependency pinned in ``uv.lock`` and bundled in
    the installer (about 19 MB of DLLs). It is what runs when the model is on the CPU.
CUDA pack
    The GPU build, downloaded on demand with the ``gpu`` variant of the model, so the installer
    stays small. It is the ``+cuda`` wheel from CrispASR's GitHub release (CUDA 12.8, bundled
    cuBLAS: a CUDA Toolkit is not needed), pinned below with its SHA-256 like Whisp's other
    downloads. Only the eight DLLs a session needs are kept, in ``<runtime_dir>/crispasr-cuda``.
    It is a complete CrispASR build (CPU and CUDA backends), so a model that can't use the GPU
    runs on the CPU from the same libraries.

One process loads one ``crispasr.dll``: Windows resolves the DLLs it imports by name, so a second
copy from another folder would silently share the first one's ``ggml.dll``. ``resolve_library``
therefore remembers the first choice for the life of the process (the speech helper process is
ended whenever no model is loaded, so the choice is made again for every model).

To move to a newer CrispASR: pin the new PyPI wheel in ``pyproject.toml`` and the new ``+cuda``
wheel below (URL, size and SHA-256 from the release's asset list; each DLL's size and SHA-256 from
the wheel itself), and keep the two on the same version (a test checks that).
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from whisp.core.asr.downloads import (
    DISK_MARGIN_BYTES,
    MSG_NO_SPACE,
    MSG_WRITE,
    DownloadError,
    DownloadItem,
    ProgressCallback,
    download_files,
    format_size,
)
from whisp.core.asr.gpu import RuntimeDll, RuntimeWheel, extract_wheel_dlls

if TYPE_CHECKING:
    import httpx

log = logging.getLogger(__name__)

CRISPASR_VERSION = "0.8.57"
"""The CrispASR release both builds come from; ``pyproject.toml`` pins the same version of ``crispasr``."""
LIBRARY = "crispasr.dll"
PACK_FOLDER = "crispasr-cuda"
PACK_MANIFEST = "whisp-runtime.json"
MIN_DRIVER_MAJOR = 570
"""CUDA 12.8 (the pack's build) needs an NVIDIA driver from the R570 series or newer."""
MSG_PACK_LOCKED = "The Cohere GPU libraries are in use. Restart Whisp, then try the download again."


@dataclass(frozen=True)
class RuntimePack:
    """A set of DLLs downloaded as one wheel and kept in ``<runtime_dir>/<folder>``."""

    id: str
    """Identifies the pinned set; a pack recorded with another id is downloaded again."""
    folder: str
    wheel: RuntimeWheel

    @property
    def size(self) -> int:
        """Bytes the pack downloads."""
        return self.wheel.size


def _dll(name: str, size: int, sha256: str) -> RuntimeDll:
    return RuntimeDll(name, f"crispasr/{name}", size, sha256)


CUDA_PACK = RuntimePack(
    id=f"crispasr-{CRISPASR_VERSION}/cuda-12.8",
    folder=PACK_FOLDER,
    wheel=RuntimeWheel(
        name="crispasr",
        version=f"{CRISPASR_VERSION}+cuda",
        url=f"https://github.com/CrispStrobe/CrispASR/releases/download/v{CRISPASR_VERSION}/"
        f"crispasr-{CRISPASR_VERSION}%2Bcuda-py3-none-win_amd64.whl",
        size=828876140,
        sha256="8e6eda3d02ac73475b7ff07bdb93cce14ee9c99127b177a8e1cf8e3af16e38de",
        # In the order they load: the CUDA runtime and the ggml libraries first, then CrispASR.
        dlls=(
            _dll("cudart64_12.dll", 573952, "9d9b868955149875ac4ef43442aaaa8913d4a7b3e4d6dd60ee871626aa045768"),
            _dll("cublasLt64_12.dll", 692441600, "a21ddfc1c9cd090ab07d2c6aad235aa4f15fe60fe896d5db28adf7a279c09ef3"),
            _dll("cublas64_12.dll", 113712640, "0a60a7ecbf906f7f3842826fecaf412f1587ff6269729339245a1ec224364161"),
            _dll("ggml-base.dll", 709632, "fe59ea573dc7e3179e21406845c6bb605d4890815952c17b6a4393699729abca"),
            _dll("ggml-cpu.dll", 1119232, "48eea3b0765da49a4bcf0d37b230ce3ccbf963f12a096f3478ea646211cba18b"),
            _dll("ggml-cuda.dll", 250196480, "5760887b264985104a9de4aad46715fcc677d3ab5455c66128e7295dfd0ecdad"),
            _dll("ggml.dll", 61440, "96d895cd8c9b0d6249fe7c8cbab0f77ee7c96217780874edfd2ac0d9f4a0a440"),
            _dll(LIBRARY, 19206144, "1af86127711df1548ead27245d0f80fc3a4e6e72aec06c0e1b6a5898a5bcf2a1"),
        ),
    ),
)


def pack_dir(pack: RuntimePack = CUDA_PACK) -> Path:
    """Where ``pack`` is installed."""
    from whisp.storage.paths import app_paths

    return app_paths().runtime_dir / pack.folder


def pack_installed(pack: RuntimePack = CUDA_PACK, directory: Path | None = None) -> bool:
    """True if ``pack`` is complete in ``directory`` (default: ``pack_dir(pack)``). Cheap."""
    folder = directory if directory is not None else pack_dir(pack)
    try:
        manifest = json.loads((folder / PACK_MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        log.warning("Unreadable %s manifest: %s", pack.folder, exc)
        return False
    if manifest != _manifest(pack):
        log.info("The %s on disk is a different version; it needs downloading again", pack.folder)
        return False
    for dll in pack.wheel.dlls:
        try:
            if (folder / dll.name).stat().st_size != dll.size:
                return False
        except OSError:
            return False
    return True


def install_pack(
    pack: RuntimePack,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    *,
    directory: Path | None = None,
    client: httpx.Client | None = None,
) -> None:
    """Download ``pack``'s wheel, keep only its DLLs in ``directory`` and verify them. Blocking.

    Resumes an interrupted install. Raises ``DownloadError`` (user-facing message) or ``DownloadCancelled``.
    """
    target = directory if directory is not None else pack_dir(pack)
    if pack_installed(pack, target):
        log.info("%s is already installed", pack.folder)
        if progress is not None:
            progress(pack.size, pack.size)
        return
    cancel = cancel if cancel is not None else threading.Event()
    staging = target.with_name(target.name + ".partial")
    wheels_dir = staging / "wheels"
    try:
        wheels_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.error("Couldn't create %s: %s", wheels_dir, exc)
        raise DownloadError(MSG_WRITE.format(folder=staging)) from exc
    _check_space(pack, staging, wheels_dir)
    wheel = pack.wheel
    item = DownloadItem(wheel.url, wheels_dir / wheel.filename, wheel.size, wheel.sha256)
    download_files([item], progress=progress, cancel=cancel, client=client, check_space=False)
    extract_wheel_dlls(item.dest, wheel, staging, cancel)
    _write_manifest(staging / PACK_MANIFEST, _manifest(pack))
    old = target.with_name(target.name + ".old")
    try:
        shutil.rmtree(old, ignore_errors=True)
        if target.exists():
            os.replace(target, old)  # fails while a helper holds the old DLLs: nothing is lost then
        os.replace(staging, target)
    except OSError as exc:
        # Something still has the previous pack's DLLs loaded (Windows keeps them locked). The old pack and the
        # extracted DLLs stay as they were, so trying again costs no download.
        if not target.exists() and old.exists():
            os.replace(old, target)
        log.warning("Couldn't replace %s: %s", target, exc)
        raise DownloadError(MSG_PACK_LOCKED) from exc
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(target / "wheels", ignore_errors=True)
    log.info("%s installed in %s", pack.folder, target)


def remove_pack(pack: RuntimePack = CUDA_PACK, directory: Path | None = None) -> None:
    """Delete an installed pack and any half-finished download of it. Never raises."""
    target = directory if directory is not None else pack_dir(pack)
    for folder in (target, target.with_name(target.name + ".partial")):
        shutil.rmtree(folder, ignore_errors=True)


def nvidia_driver_ok(driver_major: int) -> bool:
    """True if an NVIDIA driver of this series runs the pack's CUDA 12.8 build."""
    return driver_major >= MIN_DRIVER_MAJOR


def vram_needed_mb(model_bytes: int) -> int:
    """Graphics memory a model of ``model_bytes`` weights needs on the GPU, with a margin.

    An estimate: the weights, the encoder's activations for a 35-second window and the decoder cache
    take about twice the weights again, plus the CUDA context. Replace it with a measurement from an
    RTX 4070 (the one check CI and this repo's author couldn't run).
    """
    return int(model_bytes * 3 / 2**20) + 512


# -- choosing the library ----------------------------------------------------------------------

_NVIDIA_DLLS = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")
"""The CUDA runtime libraries in the pack, loaded first so that the ones ggml-cuda.dll imports by name resolve."""
_choice_lock = threading.Lock()
_chosen: str | None = None
_dll_directories: list[object] = []


def resolve_library(want_cuda: bool, directory: Path | None = None) -> tuple[str | None, bool]:
    """The ``crispasr`` library to load: ``(path, is_cuda_build)``.

    ``path`` is None for the CPU wheel's own library (``crispasr`` finds it itself). The first call
    decides for the life of the process (see the module docstring): a later call that wants the GPU
    after a CPU library was chosen gets the CPU one, and a later call that wants the CPU after the
    GPU build was chosen gets the GPU build, which the caller runs with its GPU switched off.
    """
    global _chosen
    with _choice_lock:
        if _chosen is None:
            folder = directory if directory is not None else pack_dir()
            _chosen = str(folder / LIBRARY) if want_cuda and pack_installed(CUDA_PACK, folder) else ""
        if _chosen:
            folder = Path(_chosen).parent
            _add_dll_directory(folder)
            _preload_nvidia_dlls(folder)
            return _chosen, True
        return None, False


def _add_dll_directory(folder: Path) -> None:
    add = getattr(os, "add_dll_directory", None)
    if add is None:
        return
    try:
        _dll_directories.append(add(str(folder)))
    except OSError as exc:
        log.warning("Couldn't add %s to the DLL search path: %s", folder, exc)
    path = os.environ.get("PATH", "")
    if str(folder).lower() not in path.lower().split(os.pathsep):
        os.environ["PATH"] = str(folder) + os.pathsep + path


def _preload_nvidia_dlls(folder: Path) -> None:
    """Load the pack's CUDA runtime by full path. Never raises: a failure shows up as "no GPU" later."""
    loader = getattr(ctypes, "WinDLL", None)
    if loader is None:
        return
    for name in _NVIDIA_DLLS:
        try:
            loader(str(folder / name))
        except OSError as exc:
            log.warning("Couldn't load %s: %s", name, exc)


def forget_choice() -> None:
    """For tests: choose the library afresh."""
    global _chosen
    with _choice_lock:
        _chosen = None


# -- internals -----------------------------------------------------------------------------------


def _manifest(pack: RuntimePack) -> dict[str, object]:
    return {
        "format": 1,
        "pack": pack.id,
        "files": [{"name": d.name, "size": d.size, "sha256": d.sha256} for d in pack.wheel.dlls],
    }


def _write_manifest(path: Path, data: dict[str, object]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _check_space(pack: RuntimePack, staging: Path, wheels_dir: Path) -> None:
    """Room for the wheel plus every DLL (the wheel is deleted once they are out)."""
    needed = pack.wheel.size + sum(d.size for d in pack.wheel.dlls) + DISK_MARGIN_BYTES
    try:
        free = shutil.disk_usage(wheels_dir).free
    except OSError:
        log.warning("Couldn't read the free disk space for %s; installing anyway", pack.folder)
        return
    if free < needed:
        log.warning("Not enough disk space for %s: %d bytes free, %d needed", pack.folder, free, needed)
        drive = wheels_dir.drive or str(wheels_dir.anchor)
        raise DownloadError(MSG_NO_SPACE.format(amount=format_size(needed - free), drive=drive))
