"""Windows Job Objects: child processes that can never outlive Whisp.

A ``JobObject`` kills every process in it when its handle is closed. Whisp
keeps the handle open for as long as it runs, so when Whisp exits or crashes,
Windows closes the handle and ends the processes in the job with it. A process
that crashes inside the job ends at once, instead of showing an error dialog
that would keep it alive. The job is unnamed and its handle can't be
inherited, so no other program can reach it.

Whisp's built-in AI server (``core/llm/runtime.py``) is started with
``spawn_in_job``, which puts the process into the job before it runs at all.
The speech helper (``core/asr/helper.py``) is started by multiprocessing and
put into its own job right after it starts.
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
from ctypes import wintypes
from pathlib import Path

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x0400
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_THREAD_SUSPEND_RESUME = 0x0002
_TH32CS_SNAPTHREAD = 0x00000004
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_CREATE_SUSPENDED = 0x00000004


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", wintypes.LONG),
        ("tpDeltaPri", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
    ]


_CreateJobObjectW = _kernel32.CreateJobObjectW
_CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
_CreateJobObjectW.restype = wintypes.HANDLE
_SetInformationJobObject = _kernel32.SetInformationJobObject
_SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_SetInformationJobObject.restype = wintypes.BOOL
_AssignProcessToJobObject = _kernel32.AssignProcessToJobObject
_AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_AssignProcessToJobObject.restype = wintypes.BOOL
_TerminateJobObject = _kernel32.TerminateJobObject
_TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
_TerminateJobObject.restype = wintypes.BOOL
_CloseHandle = _kernel32.CloseHandle
_CloseHandle.argtypes = [wintypes.HANDLE]
_CloseHandle.restype = wintypes.BOOL
_OpenProcess = _kernel32.OpenProcess
_OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_OpenProcess.restype = wintypes.HANDLE
_CreateToolhelp32Snapshot = _kernel32.CreateToolhelp32Snapshot
_CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_Thread32First = _kernel32.Thread32First
_Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
_Thread32First.restype = wintypes.BOOL
_Thread32Next = _kernel32.Thread32Next
_Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
_Thread32Next.restype = wintypes.BOOL
_OpenThread = _kernel32.OpenThread
_OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_OpenThread.restype = wintypes.HANDLE
_ResumeThread = _kernel32.ResumeThread
_ResumeThread.argtypes = [wintypes.HANDLE]
_ResumeThread.restype = wintypes.DWORD


class JobObject:
    """A Windows Job Object that kills every process in it when it is closed.

    Whisp keeps the handle open for its whole life. When Whisp exits or
    crashes, Windows closes the handle and ends the processes in it.
    Processes that crash in the job end at once instead of showing an error
    dialog that would keep them alive.
    """

    def __init__(self) -> None:
        handle = _CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        )
        if not _SetInformationJobObject(
            handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ):
            error = ctypes.get_last_error()
            _CloseHandle(handle)
            raise ctypes.WinError(error)
        self._handle: int | None = handle
        self._lock = threading.Lock()

    def assign(self, pid: int) -> None:
        """Put process ``pid`` into the job. Raises ``OSError`` on failure."""
        with self._lock:
            if self._handle is None:
                raise OSError("the job object is closed")
            process = _OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not _AssignProcessToJobObject(self._handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _CloseHandle(process)

    def terminate(self) -> None:
        """Kill every process in the job now."""
        with self._lock:
            if self._handle is not None:
                _TerminateJobObject(self._handle, 1)

    def close(self) -> None:
        """Close the job; Windows kills every process still in it. Idempotent."""
        with self._lock:
            if self._handle is not None:
                _CloseHandle(self._handle)
                self._handle = None


def _resume_process(pid: int) -> None:
    """Resume the threads of a process created with CREATE_SUSPENDED."""
    snapshot = _CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError(ctypes.get_last_error())
    resumed = 0
    try:
        entry = _THREADENTRY32()
        entry.dwSize = ctypes.sizeof(_THREADENTRY32)
        more = _Thread32First(snapshot, ctypes.byref(entry))
        while more:
            if entry.th32OwnerProcessID == pid:
                thread = _OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if _ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                    resumed += 1
                finally:
                    _CloseHandle(thread)
            more = _Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        _CloseHandle(snapshot)
    if resumed == 0:
        raise OSError(f"process {pid} has no threads to resume")


def spawn_in_job(job: JobObject, args: list[str], *, cwd: Path | None, env: dict[str, str] | None) -> subprocess.Popen:
    """Start ``args`` hidden and suspended, put it into ``job``, then let it run.

    Because the process only runs once it is in the job, there is no moment
    in which it could outlive Whisp.
    """
    proc = subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW | _CREATE_SUSPENDED,
    )
    try:
        job.assign(proc.pid)
        _resume_process(proc.pid)
    except OSError:
        proc.kill()
        proc.wait()
        raise
    return proc
