"""A speech helper that can't start: in a helper process, importing this module fails.

A new helper process imports the module of its target (``helper._helper_main``) before anything of the
helper's runs. Tests point that target here::

    monkeypatch.setattr(helper_module, "_helper_main", broken_speech_helper.helper_main)

and every helper then fails at once, as one would whose packaged build lacks a module it needs. Imported by
the tests themselves, the module is harmless.
"""

from __future__ import annotations

import sys

# multiprocessing gives a new process Whisp's sys.argv; the command line it really started with stays here.
if "--multiprocessing-fork" in sys.orig_argv:
    raise ImportError("This module is kept out of the speech helper on purpose, for a test.")


def helper_main(conn: object, options: object) -> None:
    """Never runs: a helper process fails while importing this module."""
    raise AssertionError("A speech helper imported this module without failing")
