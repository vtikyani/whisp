"""The speech helper: speech recognition in a child process, so the memory CUDA takes can be given back.

Why a process of its own
------------------------
Measured with Parakeet v2 on an RTX 4070, a process that has run the model on the GPU holds about 1 GB of RAM
for as long as it lives: about 140 MB for the CUDA libraries, 520 MB for the first CUDA session (its context,
cuDNN and cuBLAS) and 250 MB for the model, plus 3.2 GB of graphics memory. Unloading the model gives back only
about 140 MB, because CUDA lets go of its memory only when its process ends.

So Whisp's app process never loads CUDA or a speech model. The speech helper does both, and Whisp ends it
whenever no model is loaded: when "Keep the model ready" (``transcription.unload_after_minutes``) lets the model
go, the memory really is freed. The app process still imports ``engine`` and ``gpu`` (they're cheap) for their
types and messages, and answers what it can about the GPU with ``gpu.precheck``, which loads no NVIDIA library
and so never has to wait for the helper.

When a helper runs
------------------
- While a ``RemoteEngine`` is attached to it. ``RemoteEngine.close`` asks it to exit, waits up to
  ``EXIT_WAIT_S`` and then kills it. One engine at a time: loading a model ends a helper that holds another.
- A helper without an engine (started for a GPU check or ``ping``, or left after a failed load) lingers for
  ``LINGER_S`` after its last request, then ends unless a model was loaded in it. At start-up Whisp checks the
  GPU and then loads the model; the load reuses the helper instead of setting up CUDA a second time.
- The CUDA check of ``gpu_info`` and ``refresh_gpu`` never runs in a helper whose model runs on the CPU: CUDA's
  memory would then stay in it for as long as the model does, and a check that crashed would take the model with
  it. It runs in a helper of its own instead, which ends as soon as it has answered.
- A helper that dies while loading a model makes ``load_engine`` raise ``EngineLost``. Whether to try again,
  and where, is up to the caller: ``AsrService`` gives the GPU up for the session after a death while loading
  onto it.
- ``shutdown`` kills every helper at once, without waiting for a request in progress (which then fails with
  ``EngineLost``). No helper starts after it.
- Every helper is put into a Windows job object (``platform/win32/jobs.py``) that ends it if Whisp exits or
  crashes. multiprocessing can't start a process suspended, so a helper runs for a moment before it's in the
  job; it also exits by itself as soon as Whisp's end of the pipe closes.

The conversation
----------------
One duplex ``multiprocessing`` pipe carries pickled tuples, one request and its reply at a time:

- ``("ping",)`` -> ``("ok", pid)``
- ``("gpu", refresh)`` -> ``("ok", GpuInfo)``
- ``("load", EngineSpec)`` -> ``("ok", Loaded)`` or ``("engine_error", message)``
- ``("transcribe", samples, language)`` -> ``("ok", (text, language or None))`` or ``("error", "<Type>: <message>")``
- ``("exit",)`` -> no reply: the helper closes its model and exits.

A new helper first says ``("ready", pid)``. At any time it may send ``("log", fields)``, a log record, which
Whisp writes to its own log (thread name ``whisp-speech``) if its logger there wants that level. The helper's
native crashes are appended to Whisp's ``crash.log``. Transcript text never goes into a log record or an error.

Any thread may use a ``SpeechHelper``; a lock makes requests take turns. Whisp always waits on the pipe and the
helper's process handle together, so a helper that dies is noticed at once. The helper's end of the pipe goes
straight into the new process (see ``_ChildEnd``), so it closes with the helper even if the helper dies before
it gets going. A second, small lock guards the process handles, so ``shutdown`` never waits for a request in
progress.

The helper never imports Qt. In the packaged app it runs as ``Whisp.exe --multiprocessing-fork ...``; a
PyInstaller runtime hook (``packaging/pyi_rth_whisp_helper.py``) hands that launch to multiprocessing before
PyInstaller's own hooks would load Qt, and before Whisp's entry script could start a second Whisp.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import multiprocessing.connection
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.context import get_spawning_popen
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from whisp.app import logging_setup

# ONNX Runtime is imported through whisp.core.onnx_runtime, which switches its telemetry off. In the helper this
# module is the first of Whisp's to load, so that happens before engine (below) loads onnx_asr.
from whisp.core import hardware, onnx_runtime  # noqa: F401
from whisp.core.asr import gpu
from whisp.core.asr.engine import (
    CUDA,
    MSG_CLOSED,
    MSG_LOAD_FAILED,
    AsrEngine,
    EngineError,
    EngineLost,
    EngineSpec,
    load_engine,
)
from whisp.core.asr.gpu import GpuInfo
from whisp.platform.win32.jobs import JobObject

if TYPE_CHECKING:
    from multiprocessing.connection import PipeConnection
    from multiprocessing.process import BaseProcess

log = logging.getLogger(__name__)

START_TIMEOUT_S = 60.0
"""A new helper must say it's ready within this long (slow disks and virus scanners can take a while)."""
EXIT_WAIT_S = 2.0
"""A helper asked to exit gets this long before it's killed."""
LINGER_S = 10.0
"""How long a helper without a model stays after its last request (see the module docstring)."""

HELPER_NAME = "whisp-speech"
"""The helper's process name, and the thread name its log records carry in Whisp's log."""

MSG_HELPER_FAILED = "Speech recognition stopped unexpectedly. Details are in the log."
MSG_HELPER_START_FAILED = "Speech recognition couldn't start. Details are in the log."
MSG_CLOSING = "Whisp is closing."


@dataclass(frozen=True)
class HelperOptions:
    """What a new helper needs from Whisp. Pickled into it: ``loader`` and ``gpu_check`` go by reference."""

    log_level: int
    """Records below this level aren't sent to Whisp at all."""
    logs_dir: Path | None
    """Where Whisp's ``crash.log`` is, for the helper's native crashes; None to record none."""
    loader: Callable[[EngineSpec], AsrEngine]
    gpu_check: Callable[[bool], GpuInfo]


@dataclass(frozen=True)
class Loaded:
    """The helper's answer to a load: where the model runs, and what the helper learned about the GPU."""

    device: str
    device_name: str
    variant: str
    notice: str | None
    gpu: GpuInfo | None
    """``gpu_check(False)`` when the model could use CUDA (asked for, and a ``gpu`` variant is there), else None."""


def check_gpu(refresh: bool) -> GpuInfo:
    """The helper's GPU check (``SpeechHelper``'s default): ``gpu.refresh_gpu()``, or the cached ``gpu.detect_gpu()``.

    Both load CUDA, so this only ever runs in the helper.
    """
    return gpu.refresh_gpu() if refresh else gpu.detect_gpu()


# -- Whisp's side ------------------------------------------------------------------------------------------------


class SpeechHelper:
    """Runs speech recognition in a child process and talks to it. Any thread; one conversation at a time.

    ``loader`` and ``gpu_check`` run in the helper, so they must be module-level functions (they are pickled by
    reference). See the module docstring for when a helper runs.
    """

    def __init__(
        self,
        *,
        loader: Callable[[EngineSpec], AsrEngine] = load_engine,
        gpu_check: Callable[[bool], GpuInfo] = check_gpu,
        linger_s: float = LINGER_S,
        start_timeout_s: float = START_TIMEOUT_S,
        exit_wait_s: float = EXIT_WAIT_S,
    ) -> None:
        for function in (loader, gpu_check):
            ForkingPickler.dumps(function)  # fails now, not in a half-started helper, unless it's module-level
        self._loader = loader
        self._gpu_check = gpu_check
        self._linger_s = linger_s
        self._start_timeout_s = start_timeout_s
        self._exit_wait_s = exit_wait_s
        self._conversation = threading.Lock()
        """Held for a request and its reply, and while a helper starts or ends."""
        self._lock = threading.Lock()
        """Guards the fields below and every helper's process handle. Never held while waiting for a helper."""
        self._child: _Child | None = None
        """The helper that holds the model, or that a model would be loaded in."""
        self._probe: _Child | None = None
        """A helper of its own for one CUDA check, next to a model on the CPU; set only while that check runs."""
        self._job: JobObject | None = None
        self._linger: threading.Timer | None = None
        self._gpu: GpuInfo | None = None
        self._gpu_provisional = False
        """``_gpu`` is the answer for a check that no helper could start for: it's dropped when one next starts."""
        self._gpu_generation = 0
        """Counts ``refresh_gpu`` calls. An answer worked out before the latest one isn't kept: it may be stale."""
        self._closing = False

    # -- public API (any thread) ---------------------------------------------------------------------------------

    @property
    def pid(self) -> int | None:
        """The process id of the helper that holds the model (or would hold the next one), or None.

        A helper of its own for a CUDA check (see the module docstring) doesn't count.
        """
        with self._lock:
            return self._child.pid if self._child is not None else None

    def gpu_info(self) -> GpuInfo:
        """What the GPU can do. Cached for the session. Blocking; any thread; never raises.

        Asks, in order: the cache; ``gpu.precheck()``, here and without CUDA, so it never waits for a request in
        progress; then a CUDA check in a helper, which takes its turn. That check runs in the current helper, or in
        a new one that then lingers, unless the current one runs a model on the CPU: then in a helper of its own
        that ends as soon as it has answered (see the module docstring).

        If the helper dies during the check, the GPU counts as failed for the session. If no helper can start,
        the same answer is kept until one does (callers that ask for every job would otherwise start a helper each
        time), and then the GPU is checked again. While Whisp is closing it isn't kept at all.
        """
        with self._lock:
            if self._gpu is not None:
                return self._gpu
            generation = self._gpu_generation
        try:
            answer = gpu.precheck()
            if answer is not None:
                return self._remember_gpu(answer, generation)
            with self._conversation:
                with self._lock:
                    if self._gpu is not None:
                        return self._gpu  # another thread checked meanwhile
                return self._check_gpu(False, generation)
        except Exception:
            log.exception("Checking the graphics card failed")
            return self._gpu_failure()

    def refresh_gpu(self) -> GpuInfo:
        """Check the GPU again (after the GPU runtime pack was installed, say). Never raises.

        Like ``gpu_info``, after the hardware list is renewed and the answer forgotten (a kept failure too); the
        helper then checks afresh. Answers worked out before this call aren't kept any more.
        """
        try:
            # Renewed first: every answer worked out from here on (``generation``) sees the new hardware list.
            hardware.refresh()
            with self._lock:
                self._gpu, self._gpu_provisional = None, False
                self._gpu_generation += 1
                generation = self._gpu_generation
            answer = gpu.precheck()
            if answer is not None:
                return self._remember_gpu(answer, generation)
            with self._conversation:
                return self._check_gpu(True, generation)
        except Exception:
            log.exception("Checking the graphics card failed")
            return self._gpu_failure()

    def load_engine(self, spec: EngineSpec) -> RemoteEngine:
        """Load a model in the helper: the production ``EngineFactory``. Blocking.

        Reuses a lingering helper, else starts one. One engine at a time: a helper holding another is ended
        first. Raises ``EngineError`` with the helper's message when the model can't be loaded,
        ``EngineError(MSG_HELPER_START_FAILED)`` when no helper can start, ``EngineError(MSG_CLOSING)`` after
        ``shutdown``, and ``EngineLost(MSG_HELPER_FAILED)`` when the helper dies (``MSG_CLOSING`` when
        ``shutdown`` ended it), after cleaning up. Nothing is tried again here, and a death doesn't change the GPU
        answer kept here: whether a crash while loading onto the GPU means giving the GPU up is the caller's call.
        """
        with self._conversation:
            self._raise_if_closing()
            child = self._current_child()
            if child is not None and child.engine is not None:
                # Its memory is only given back with its process.
                log.info("Ending the speech helper of the previous model before loading %s", spec.model.id)
                child.engine._closed = True
                child.engine = None
                self._end(child)
            return self._load(spec)

    def ping(self) -> int:
        """Start a helper if none runs and return its process id (for ``--diagnostics``). Raises ``EngineError``."""
        with self._conversation:
            self._raise_if_closing()
            child = self._running_child()
            match self._call(child, ("ping",)):
                case ("ok", int() as pid):
                    self._linger_after_use(child)
                    return pid
                case reply:
                    raise self._protocol_error(child, "ping", reply)

    def shutdown(self) -> None:
        """No new helpers from now on, and the running ones are killed at once. Idempotent; any thread.

        Doesn't wait for a request in progress: it fails with ``EngineLost`` as soon as its helper is gone.
        Closes the job object.
        """
        with self._lock:
            self._closing = True
            timer, self._linger = self._linger, None
            job, self._job = self._job, None
            children = [child for child in (self._child, self._probe) if child is not None]
            for child in children:
                child.stopping = True
                self._kill(child)
        if timer is not None:
            timer.cancel()
        if job is not None:
            job.close()
        # Tidy up now, unless a request is in progress: that one notices its helper has gone and tidies up after it
        # (a CUDA check in a helper of its own tidies up after the model's helper as well, see _check_gpu).
        if children and self._conversation.acquire(blocking=False):
            try:
                for child in children:
                    self._reap(child)
            finally:
                self._conversation.release()

    # -- for RemoteEngine ----------------------------------------------------------------------------------------

    def _transcribe(self, engine: RemoteEngine, samples: np.ndarray, language: str) -> tuple[str, str | None]:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        with self._conversation:
            if engine._closed:
                raise EngineError(MSG_CLOSED)
            self._current_child()  # notices a helper that ended since the last request
            child = engine._child
            if child.gone is not None:
                raise EngineLost(child.gone)
            match self._call(child, ("transcribe", audio, language)):
                case ("ok", (str() as text, str() | None as detected)):
                    return text, detected
                case ("error", str() as problem):
                    raise RuntimeError(problem)
                case reply:
                    raise self._protocol_error(child, "transcribe", reply)

    def _close_engine(self, engine: RemoteEngine) -> None:
        with self._conversation:
            if engine._closed:
                return
            engine._closed = True
            self._current_child()
            child = engine._child
            if child.gone is None and child.engine is engine:
                child.engine = None
                self._end(child)

    # -- internals: the caller holds the conversation lock unless it says otherwise ------------------------------

    def _is_closing(self) -> bool:
        with self._lock:
            return self._closing

    def _raise_if_closing(self) -> None:
        if self._is_closing():
            raise EngineError(MSG_CLOSING)

    def _check_gpu(self, refresh: bool, generation: int) -> GpuInfo:
        """The CUDA check in a helper, for ``gpu_info`` or ``refresh_gpu`` (whose ``generation`` it is), once
        ``gpu.precheck`` couldn't answer. See ``gpu_info`` for where it runs and which answers are kept."""
        model = self._current_child()
        if model is None or model.engine is None or model.engine.device == CUDA:
            return self._ask_gpu(refresh, generation, apart=False)
        log.info("Checking the graphics card in a speech helper of its own, since the model runs on the CPU")
        try:
            return self._ask_gpu(refresh, generation, apart=True)
        finally:
            if self._is_closing():
                self._reap(model)  # shutdown killed it too, and left tidying up to the request in progress

    def _ask_gpu(self, refresh: bool, generation: int, *, apart: bool) -> GpuInfo:
        """Run the CUDA check in the current helper (or a new one, which then lingers), or ``apart`` in a helper of
        its own, ended as soon as it has answered."""
        try:
            self._raise_if_closing()
            child = self._start(probe=True) if apart else self._running_child()
        except EngineError:
            if self._is_closing():
                return self._gpu_failure()  # not kept
            # Kept until a helper starts: the speech worker asks for every job, and would start a helper each time.
            return self._remember_gpu(self._gpu_failure(), generation, provisional=True)
        try:
            reply = self._call(child, ("gpu", refresh))
        except EngineLost:
            if self._is_closing():
                return self._gpu_failure()  # not kept
            log.warning("The speech helper ended while checking the graphics card; speech recognition uses the CPU")
            return self._remember_gpu(self._gpu_failure(), generation)
        finally:
            if apart:
                self._end(child)
        match reply:
            case ("ok", GpuInfo() as info):
                self._linger_after_use(child)
                return self._remember_gpu(info, generation)
            case ("error", str() as problem):
                log.error("The graphics card check failed in the speech helper: %s", problem)
                self._linger_after_use(child)
                return self._remember_gpu(self._gpu_failure(), generation)
        raise self._protocol_error(child, "gpu", reply)

    def _load(self, spec: EngineSpec) -> RemoteEngine:
        with self._lock:
            generation = self._gpu_generation
        child = self._running_child()
        self._stop_lingering()
        match self._call(child, ("load", spec)):
            case ("ok", Loaded() as loaded):
                if loaded.gpu is not None:
                    self._remember_gpu(loaded.gpu, generation)
                engine = RemoteEngine(self, child, loaded)
                child.engine = engine
                return engine
            case ("engine_error", str() as message):
                self._linger_after_use(child)
                raise EngineError(message)
            case reply:
                raise self._protocol_error(child, "load", reply)

    def _remember_gpu(self, info: GpuInfo, generation: int, *, provisional: bool = False) -> GpuInfo:
        """Keep ``info`` as the answer, unless ``refresh_gpu`` was called after ``generation`` began: it may be stale
        then. Returns it either way. Any thread."""
        with self._lock:
            if generation == self._gpu_generation:
                self._gpu, self._gpu_provisional = info, provisional
        return info

    def _gpu_failure(self) -> GpuInfo:
        """The answer when the GPU check crashed the helper or couldn't run: an NVIDIA card (``precheck`` found one)
        that Whisp can't use, named from the last answer or the hardware list if known. Any thread."""
        with self._lock:
            known = self._gpu
        if known is not None and known.has_nvidia:
            return GpuInfo(True, known.name, known.vram_mb, False, gpu.MSG_GPU_FAILED, driver_major=known.driver_major)
        hw = hardware.detect()
        if hw.nvidia is not None:
            return GpuInfo(
                True,
                hw.nvidia.name,
                hw.nvidia.vram_total_mb,
                False,
                gpu.MSG_GPU_FAILED,
                driver_major=hw.nvidia.driver_major,
            )
        adapter = next((a for a in hw.gpus if a.vendor == "nvidia"), None)
        if adapter is not None:
            return GpuInfo(True, adapter.name, adapter.vram_mb or None, False, gpu.MSG_GPU_FAILED)
        return GpuInfo(True, None, None, False, gpu.MSG_GPU_FAILED)

    def _current_child(self) -> _Child | None:
        """The running helper, if any, after cleaning up one that ended by itself since it was last used."""
        with self._lock:
            child = self._child
        if child is not None and child.process.exitcode is not None:
            self._reap(child)
            return None
        return child

    def _running_child(self) -> _Child:
        """The running helper, or a new one. Raises ``EngineError``."""
        return self._current_child() or self._start()

    def _start(self, *, probe: bool = False) -> _Child:
        """Start a helper and wait until it says it's ready. Raises ``EngineError``.

        It becomes the current helper; with ``probe``, a helper of its own for one CUDA check instead, which only
        ``shutdown`` (and whoever started it) knows about. A start drops a GPU answer that was kept only because
        no helper could start (see ``gpu_info``).
        """
        options = HelperOptions(
            log_level=logging.getLogger().getEffectiveLevel(),
            logs_dir=logging_setup.active_logs_dir(),
            loader=self._loader,
            gpu_check=self._gpu_check,
        )
        with self._lock:
            if self._closing:
                raise EngineError(MSG_CLOSING)
            if self._job is None:
                try:
                    self._job = JobObject()
                except OSError:
                    log.exception("Couldn't create the speech helper's job object")
            job = self._job
        context = multiprocessing.get_context("spawn")
        started = time.perf_counter()
        try:
            conn, child_end = context.Pipe(duplex=True)
        except OSError:
            log.exception("Couldn't open a pipe to the speech helper")
            raise EngineError(MSG_HELPER_START_FAILED) from None
        process = context.Process(
            target=_helper_main, args=(_ChildEnd(child_end), options), name=HELPER_NAME, daemon=True
        )
        try:
            process.start()
        except Exception:
            log.exception("Couldn't start the speech helper")
            conn.close()
            raise EngineError(MSG_HELPER_START_FAILED) from None
        finally:
            child_end.close()  # the helper has its own copy; this one would keep the pipe open after it died
        child = _Child(process, conn)
        with self._lock:
            closing = self._closing
            if closing:
                child.stopping = True
                self._kill(child)
            elif probe:
                self._probe = child
            else:
                self._child = child
        if closing:
            self._reap(child)
            raise EngineError(MSG_CLOSING)
        if job is not None:
            try:
                job.assign(child.pid)
            except OSError as exc:
                if not self._is_closing():
                    log.warning("Couldn't put the speech helper into its job object (%s); its pipe still ends it", exc)
        try:
            message = self._receive(child, self._start_timeout_s)
        except _Gone:
            self._reap(child)
            if self._is_closing():
                raise EngineError(MSG_CLOSING) from None
            log.error("The speech helper ended before it was ready")
            raise EngineError(MSG_HELPER_START_FAILED) from None
        match message:
            case ("ready", int()):
                ms = (time.perf_counter() - started) * 1000
                log.info("Speech helper started (pid %d) in %.0f ms", child.pid, ms)
                with self._lock:
                    if self._gpu_provisional:
                        self._gpu, self._gpu_provisional = None, False  # the next gpu_info checks for real
                return child
            case None:
                log.error("The speech helper didn't start within %.0f s", self._start_timeout_s)
            case _:
                log.error("The speech helper started with a %s message instead of saying it's ready", _kind(message))
        self._discard(child)
        raise EngineError(MSG_HELPER_START_FAILED)

    def _call(self, child: _Child, request: tuple[Any, ...]) -> tuple[Any, ...] | None:
        """Send ``request`` and wait for the reply, however long that takes (``shutdown`` can always end the wait).

        Raises ``EngineLost`` if the helper ends first; it has been cleaned up by then.
        """
        payload = ForkingPickler.dumps(request)  # before anything is sent: a failure here leaves the helper as it was
        try:
            try:
                child.conn.send_bytes(payload)
            except OSError:
                raise _Gone from None
            return self._receive(child, None)
        except _Gone:
            self._lost(child)
            raise EngineLost(child.gone or MSG_HELPER_FAILED) from None
        except Exception:
            # The reply would come out of turn now, so the helper can't be trusted any more.
            log.exception("The conversation with the speech helper broke off; ending it")
            self._discard(child)
            raise EngineLost(child.gone or MSG_HELPER_FAILED) from None
        except BaseException:
            self._discard(child)
            raise

    def _receive(self, child: _Child, timeout: float | None) -> tuple[Any, ...] | None:
        """The helper's next message other than a log record (those are written to the log); None after ``timeout``
        seconds. Raises ``_Gone`` once the helper has ended and everything it sent has been read."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                ready = multiprocessing.connection.wait([child.conn, child.process.sentinel], remaining)
            except OSError:
                raise _Gone from None
            if not ready:
                return None
            if child.conn not in ready:
                self._drain(child)
                raise _Gone
            try:
                message = child.conn.recv()
            except (EOFError, OSError):
                raise _Gone from None
            match message:
                case ("log", dict() as fields):
                    _write_log(fields)
                case _:
                    return message

    def _drain(self, child: _Child) -> None:
        """Write the log records an ended helper left in the pipe."""
        with contextlib.suppress(EOFError, OSError):
            while child.conn.poll(0):
                match child.conn.recv():
                    case ("log", dict() as fields):
                        _write_log(fields)

    def _end(self, child: _Child) -> None:
        """Ask a helper to exit; kill it if it hasn't after ``exit_wait_s``. Its last log records are written."""
        if child.gone is not None:  # it has ended and been cleaned up already
            return
        if child.process.exitcode is not None:  # it ended by itself before it could be asked
            self._reap(child)
            return
        with self._lock:
            child.stopping = True
        deadline = time.monotonic() + self._exit_wait_s
        with contextlib.suppress(OSError):  # a helper whose pipe broke is ending anyway
            child.conn.send(("exit",))
        try:
            while (message := self._receive(child, max(0.0, deadline - time.monotonic()))) is not None:
                log.warning("Ignored a %s message from the speech helper while it was exiting", _kind(message))
        except _Gone:
            child.process.join(max(0.0, deadline - time.monotonic()))
        except Exception:
            log.exception("The speech helper's last messages couldn't be read")
        if child.process.exitcode is None:
            log.warning("The speech helper (pid %d) didn't exit within %.1f s; ending it", child.pid, self._exit_wait_s)
            with self._lock:
                self._kill(child)
        self._reap(child)

    def _lost(self, child: _Child) -> None:
        """Clean up after a helper that ended in the middle of a request."""
        # The pipe can break a moment before the process has ended: give it time to report its exit code.
        child.process.join(self._exit_wait_s)
        with self._lock:
            if child.process.exitcode is None:
                self._kill(child)
        self._reap(child)

    def _discard(self, child: _Child) -> None:
        """Kill a helper that broke the conversation, and clean up after it."""
        with self._lock:
            child.stopping = True
            self._kill(child)
        self._reap(child)

    def _kill(self, child: _Child) -> None:
        """End the helper's process now. The caller holds ``_lock`` (instead of the conversation lock), so the
        process handle can't be closed meanwhile."""
        if child.closed:
            return
        try:
            child.process.kill()
        except (OSError, ValueError) as exc:
            log.debug("Couldn't kill the speech helper (pid %d): %s", child.pid, exc)

    def _reap(self, child: _Child) -> None:
        """Free what's left of a helper that has ended (or has just been killed), and log how it ended."""
        if child.gone is not None:
            return
        child.process.join(self._exit_wait_s)
        with self._lock:
            timer = None
            if self._child is child:
                self._child = None
                timer, self._linger = self._linger, None
            elif self._probe is child:
                self._probe = None
            code = child.process.exitcode
            if code is not None:
                child.process.close()
                child.closed = True
            stopping, closing = child.stopping, self._closing
        if timer is not None:
            timer.cancel()
        child.conn.close()
        child.gone = MSG_CLOSING if closing else MSG_HELPER_FAILED
        if code is None:
            log.warning("The speech helper (pid %d) is still running after being ended", child.pid)
        elif stopping:
            log.info("Speech helper stopped (pid %d)", child.pid)
        else:
            log.warning("Speech helper ended unexpectedly (pid %d, exit code %s)", child.pid, _exit_code(code))

    def _protocol_error(self, child: _Child, request: str, reply: object) -> EngineLost:
        """The helper answered with something it never should: end it. Returns the error for the caller to raise."""
        log.error("The speech helper answered a %s request with %s; ending it", request, _kind(reply))
        self._discard(child)
        return EngineLost(child.gone or MSG_HELPER_FAILED)

    # -- lingering ---------------------------------------------------------------------------------------------------

    def _linger_after_use(self, child: _Child) -> None:
        """Keep a helper without an engine for ``linger_s`` more, then end it."""
        with self._lock:
            if self._closing or child is not self._child or child.engine is not None:
                return
            if self._linger is not None:
                self._linger.cancel()
            timer = threading.Timer(self._linger_s, self._linger_expired, args=(child,))
            timer.name = "whisp-speech-linger"
            timer.daemon = True
            self._linger = timer
        timer.start()

    def _stop_lingering(self) -> None:
        with self._lock:
            timer, self._linger = self._linger, None
        if timer is not None:
            timer.cancel()

    def _linger_expired(self, child: _Child) -> None:
        """On the timer's own thread: end the helper if it's still lingering."""
        try:
            with self._conversation:
                with self._lock:
                    if self._linger is not threading.current_thread():
                        return  # cancelled, or started again meanwhile
                    self._linger = None
                if child is self._current_child() and child.engine is None:
                    self._end(child)
        except Exception:
            log.exception("Ending the idle speech helper failed")


class RemoteEngine:
    """A speech model loaded in the speech helper: an ``engine.AsrEngine`` made by ``SpeechHelper.load_engine``."""

    def __init__(self, owner: SpeechHelper, child: _Child, loaded: Loaded) -> None:
        self._owner = owner
        self._child = child
        self._device = loaded.device
        self._device_name = loaded.device_name
        self._variant = loaded.variant
        self._notice = loaded.notice
        self._closed = False
        """Set by ``close``, or when another model replaced this one. Guarded by the owner's conversation lock."""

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

    def transcribe(self, samples: np.ndarray, language: str) -> tuple[str, str | None]:
        """Recognise speech in the helper. Blocking.

        Raises ``EngineLost`` if the helper died (``MSG_HELPER_FAILED``; ``MSG_CLOSING`` when ``shutdown`` ended
        it), ``RuntimeError("<Type>: <message>")`` for an error the helper caught and survived (a CUDA error, say),
        and ``EngineError(engine.MSG_CLOSED)`` after ``close``.
        """
        return self._owner._transcribe(self, samples, language)

    def close(self) -> None:
        """End the helper: ask it to exit, wait up to ``exit_wait_s`` (writing its last log records), then kill it.

        Idempotent.
        """
        self._owner._close_engine(self)


class _Child:
    """One helper process and Whisp's end of its pipe."""

    def __init__(self, process: BaseProcess, conn: PipeConnection) -> None:
        self.process = process
        self.conn = conn
        self.pid: int = process.pid or 0
        self.engine: RemoteEngine | None = None
        """The engine loaded in it, while there is one. Guarded by the conversation lock."""
        self.stopping = False
        """Whisp is ending it, so its end is no surprise. Guarded by ``SpeechHelper._lock``."""
        self.closed = False
        """Its process handle has been closed. Guarded by ``SpeechHelper._lock``."""
        self.gone: str | None = None
        """Once it has ended and been cleaned up: what its engine raises, in words for the user."""


class _Gone(Exception):
    """The helper process ended, or its pipe broke (which means the same)."""


class _ChildEnd:
    """The helper's end of the pipe, on its way into a new helper process.

    multiprocessing hands a ``Connection`` over by parking a copy of its handle in Whisp's process for the new
    process to take. A helper that dies before it gets that far (a module missing from the build, say) leaves the
    copy behind for good, and the pipe open with it. This puts the handle straight into the new process instead,
    as multiprocessing does with its own start-up pipe, so it closes with the helper whatever happens.
    """

    def __init__(self, conn: PipeConnection) -> None:
        self._conn = conn

    def __reduce__(self) -> tuple[Callable[[int], PipeConnection], tuple[int]]:
        popen = get_spawning_popen()  # set only while multiprocessing sends a new process what it needs
        if popen is None:
            raise TypeError("The speech helper's end of the pipe can only be sent to a new helper process")
        return _take_child_end, (popen.duplicate_for_child(self._conn.fileno()),)


def _take_child_end(handle: int) -> PipeConnection:
    """In the helper: its end of the pipe (see ``_ChildEnd``), already in its process."""
    return multiprocessing.connection.PipeConnection(handle)


def _write_log(fields: dict[str, Any]) -> None:
    """Write a record the helper sent, if its logger here wants that level (``Logger.handle`` doesn't check)."""
    try:
        record = logging.makeLogRecord(fields)
        logger = logging.getLogger(record.name)
        if logger.isEnabledFor(record.levelno):
            logger.handle(record)
    except Exception:
        log.exception("Couldn't write a log record from the speech helper")


def _kind(message: object) -> str:
    """What kind of message this is, for the log: never what it holds, which can be transcript text."""
    if isinstance(message, tuple) and message and isinstance(message[0], str):
        return repr(message[0])
    return type(message).__name__


def _exit_code(code: int) -> str:
    """An exit code in hex: native crashes end with an NTSTATUS code such as 0xC0000005 (an access violation)."""
    return f"0x{code & 0xFFFFFFFF:08X}"


# -- the helper's side ---------------------------------------------------------------------------------------------


def _helper_main(conn: PipeConnection, options: HelperOptions) -> None:
    """The speech helper process: the target multiprocessing runs. Never raises."""
    try:
        threading.current_thread().name = HELPER_NAME
        # Under a console, Ctrl+C reaches every process attached to it; Whisp decides when the helper ends.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        channel = _Channel(conn)
        logging_setup.setup_helper_logging(
            _ForwardingHandler(channel), role="speech helper", logs_dir=options.logs_dir, level=options.log_level
        )
        _Server(channel, options).run()
    except BaseException:
        # Nothing may escape: multiprocessing would print it to stderr, which windowed builds don't have. Its error
        # path then fails too, and the packaged app shows an error dialog that keeps the process alive.
        with contextlib.suppress(BaseException):
            log.critical("The speech helper failed", exc_info=True)
    finally:
        with contextlib.suppress(BaseException):
            logging_setup.flush_logs()


class _Channel:
    """The helper's end of the pipe. Any thread may send; one message at a time goes out whole."""

    def __init__(self, conn: PipeConnection) -> None:
        self.conn = conn
        self._lock = threading.Lock()
        self._broken = False

    def send(self, message: tuple[Any, ...]) -> bool:
        """Send ``message``. False once Whisp's end of the pipe is gone (nothing is sent from then on)."""
        payload = ForkingPickler.dumps(message)  # outside the lock: nothing that might log runs while it's held
        with self._lock:
            if self._broken:
                return False
            try:
                self.conn.send_bytes(payload)
            except OSError:
                self._broken = True
                return False
        return True


_RECORD_FIELDS = frozenset(
    {
        "name",
        "levelno",
        "levelname",
        "pathname",
        "filename",
        "module",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "exc_text",
        "stack_info",
    }
)
"""The ``LogRecord`` fields a forwarded record keeps: plain values only. Extras given with ``extra=`` stay behind,
since they might not survive pickling."""


class _ForwardingHandler(logging.Handler):
    """Sends each log record to Whisp, which writes it to its own log."""

    def __init__(self, channel: _Channel) -> None:
        super().__init__()
        self._channel = channel
        self._tracebacks = logging.Formatter()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            fields = {key: value for key, value in vars(record).items() if key in _RECORD_FIELDS}
            fields["msg"] = record.getMessage()
            fields["args"] = None
            fields["exc_info"] = None
            if record.exc_info and not record.exc_text:
                fields["exc_text"] = self._tracebacks.formatException(record.exc_info)
            if record.threadName != HELPER_NAME:
                fields["threadName"] = f"{HELPER_NAME}/{record.threadName}"
            self._channel.send(("log", fields))
        except Exception:
            self.handleError(record)


class _Server:
    """The helper's side of the conversation: one request at a time, until Whisp says exit or goes away."""

    def __init__(self, channel: _Channel, options: HelperOptions) -> None:
        self._channel = channel
        self._options = options
        self._engine: AsrEngine | None = None

    def run(self) -> None:
        try:
            if not self._channel.send(("ready", os.getpid())):
                return
            while True:
                try:
                    request = self._channel.conn.recv()
                except (EOFError, OSError):
                    return  # Whisp's end of the pipe is gone: nothing more will be asked
                except Exception as exc:  # a request that can't be unpickled here; the next one may be fine
                    log.exception("The speech helper couldn't read a request")
                    reply: tuple[Any, ...] | None = ("error", f"{type(exc).__name__}: {exc}")
                else:
                    reply = self._answer(request)
                    if reply is None:
                        return
                try:
                    sent = self._channel.send(reply)
                except Exception as exc:  # a reply that can't be pickled
                    log.exception("The speech helper couldn't send its %s reply", _kind(reply))
                    sent = self._channel.send(("error", f"{type(exc).__name__}: {exc}"))
                if not sent:
                    return
        finally:
            self._close_engine()

    def _answer(self, request: object) -> tuple[Any, ...] | None:
        """The reply to ``request``; None for ``exit``. Errors become an ``("error", ...)`` reply."""
        try:
            match request:
                case ("exit",):
                    return None
                case ("ping",):
                    return ("ok", os.getpid())
                case ("gpu", bool() as refresh):
                    return ("ok", self._options.gpu_check(refresh))
                case ("load", EngineSpec() as spec):
                    return self._load(spec)
                case ("transcribe", np.ndarray() as samples, str() as language):
                    return ("ok", self._transcribe(samples, language))
                case _:
                    raise ValueError(f"unknown request {_kind(request)}")
        except Exception as exc:
            log.exception("The speech helper couldn't answer a %s request", _kind(request))
            return ("error", f"{type(exc).__name__}: {exc}")

    def _load(self, spec: EngineSpec) -> tuple[Any, ...]:
        self._close_engine()  # one model at a time
        try:
            engine = self._options.loader(spec)
        except EngineError as exc:
            return ("engine_error", str(exc))
        except Exception:
            log.exception("Loading %s failed", spec.model.id)
            return ("engine_error", MSG_LOAD_FAILED)
        self._engine = engine
        info = None
        # A model with its own CUDA libraries (Cohere Nano) says nothing about ONNX Runtime's, and loading those
        # next to its CUDA context would cost time and graphics memory for an answer nobody needs.
        if spec.use_cuda and "gpu" in spec.folders and not spec.model.has_own_cuda:
            try:
                info = self._options.gpu_check(False)
            except Exception:
                log.exception("Checking the graphics card failed")
        return ("ok", Loaded(engine.device, engine.device_name, engine.variant, engine.notice, info))

    def _transcribe(self, samples: np.ndarray, language: str) -> tuple[str, str | None]:
        if self._engine is None:
            raise EngineError(MSG_CLOSED)
        return self._engine.transcribe(samples, language)

    def _close_engine(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.close()
            except Exception:
                log.exception("Closing the speech model failed")
