"""PyInstaller runtime hook: speech helper launches skip Qt and go straight to work.

Whisp recognises speech in a child process, the speech helper (src/whisp/core/asr/helper.py), because the
memory CUDA takes is only given back when its process ends. multiprocessing starts the helper as another copy
of Whisp.exe, with ``--multiprocessing-fork`` as its first argument. That copy would otherwise run
PyInstaller's runtime hooks (PySide6's loads Qt: about 8 MB and 60 ms more per start), then Whisp's entry
script.

Custom runtime hooks run before PyInstaller's own, so this one hands the launch to
``multiprocessing.freeze_support()`` first. That runs the helper, then ends the process with SystemExit,
which must go through. Any other error ends the process at once with exit code 1: in a windowed app it would
otherwise show an "Unhandled exception in script" dialog and keep the process alive. A windowed app has no
stderr either, so the traceback goes to Whisp's crash.log first (a helper that can't start, for example because
a module is missing from the build, can't log through Whisp yet). Whisp sees the helper end and logs it.

So PyInstaller's own runtime hooks never run in the helper. None of today's (inspect, pkgutil,
multiprocessing, PySide6) is needed there; if the helper starts using a library that comes with a runtime
hook of its own, make sure it works without it.

Normal launches are left alone. Registered with ``runtime_hooks`` in packaging/whisp.spec.
"""


def _divert_speech_helper() -> None:
    import os
    import sys

    if sys.argv[1:2] != ["--multiprocessing-fork"]:
        return
    try:
        import multiprocessing

        multiprocessing.freeze_support()  # runs the helper, then raises SystemExit
    except SystemExit:
        raise
    except BaseException:
        # Best effort: put the traceback in crash.log, then end at once either way.
        import contextlib
        import time
        import traceback

        with contextlib.suppress(BaseException):
            from whisp.app.logging_setup import CRASH_FILE
            from whisp.storage.paths import app_paths

            with open(app_paths().logs_dir / CRASH_FILE, "a", encoding="utf-8") as crash_file:
                when = time.strftime("%Y-%m-%d %H:%M:%S")
                crash_file.write(f"--- Whisp speech helper couldn't start, {when} (pid {os.getpid()}) ---\n")
                crash_file.write(traceback.format_exc())
        os._exit(1)


# Runtime hooks run in the entry script's namespace: leave nothing behind in it.
_divert_speech_helper()
del _divert_speech_helper
