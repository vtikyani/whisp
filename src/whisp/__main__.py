"""Starts Whisp: ``python -m whisp``, and the entry script of the packaged Whisp.exe.

The code sits under the ``__main__`` guard, as multiprocessing requires of a main module: Whisp starts its
speech helper with multiprocessing, and importing this module must never start another Whisp.
"""

if __name__ == "__main__":
    import multiprocessing
    import multiprocessing.spawn
    import sys

    # A speech helper process (whisp.core.asr.helper) is a copy of this program started by multiprocessing.
    # Packaged builds start the helper earlier, before Qt loads (packaging/pyi_rth_whisp_helper.py); this is
    # the fallback. Only for such a launch: PyInstaller's freeze_support() also runs code given with -c.
    if multiprocessing.spawn.is_forking(sys.argv):
        multiprocessing.freeze_support()

    from whisp.app.main import main

    sys.exit(main())
