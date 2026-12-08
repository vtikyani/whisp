"""A tiny fake CrispASR CUDA pack (a wheel with a few DLLs) for tests to serve from the local file server."""

from __future__ import annotations

import hashlib
import io
import zipfile

from whisp.core.asr import crispasr_runtime as rt
from whisp.core.asr.gpu import RuntimeDll, RuntimeWheel


def dll_bytes(seed: int, size: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def make_pack(server, dlls: dict[str, bytes], corrupt: str | None = None) -> rt.RuntimePack:
    """A pack whose wheel holds ``dlls`` at ``crispasr/<name>`` (served at ``/whl/``); ``corrupt`` reverses one."""
    buffer = io.BytesIO()
    entries = []
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("crispasr-9.9.9+cuda.dist-info/RECORD", "")
        archive.writestr("crispasr/__init__.py", "")
        for name, data in dlls.items():
            archive.writestr(f"crispasr/{name}", data if name != corrupt else data[::-1])
            entries.append(RuntimeDll(name, f"crispasr/{name}", len(data), hashlib.sha256(data).hexdigest()))
    url, size, sha = server.add("/whl/crispasr-9.9.9%2Bcuda-py3-none-win_amd64.whl", buffer.getvalue())
    wheel = RuntimeWheel("crispasr", "9.9.9+cuda", url, size, sha, tuple(entries))
    return rt.RuntimePack("fake-pack", "crispasr-fake", wheel)
