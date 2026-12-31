"""How the app asks a running loader to stop, and how the loader notices.

Parent side (termcad.sandbox, or the app for an in-process load):
    request_stop(folder)      create the stop file in a child's load folder
    stop_file(folder) -> str  that file's path

Loader side (any loader, in the child or in-process):
    stop_requested() -> bool  True once a stop was asked for; cheap enough to call between steps
    check()                   raise LoadError("Load cancelled.") if a stop was asked for

Wiring (done once by whoever runs the loader, before calling it):
    install(folder=None, event=None)   the child calls install(folder=its load folder); an in-process
                                       caller may pass a threading.Event instead
    uninstall()                        forget both (stop_requested() is then always False)

A stop request is a polite ask: the loader is expected to finish cleaning up (close documents, restore
settings, quit programs it started) and then return or raise. The parent still kills the child if it
doesn't stop in time.
"""
from __future__ import annotations

import os
import threading

from termcad.types import LoadError

STOP_NAME = "stop"

_folder: str | None = None
_event: threading.Event | None = None


def stop_file(folder) -> str:
    return os.path.join(os.fspath(folder), STOP_NAME)


def request_stop(folder) -> None:
    try:
        with open(stop_file(folder), "w"):
            pass
    except OSError:
        pass


def install(folder=None, event: threading.Event | None = None) -> None:
    global _folder, _event
    _folder = os.fspath(folder) if folder is not None else None
    _event = event


def uninstall() -> None:
    install(None, None)


def stop_requested() -> bool:
    if _event is not None and _event.is_set():
        return True
    return _folder is not None and os.path.exists(stop_file(_folder))


def check() -> None:
    if stop_requested():
        raise LoadError("Load cancelled.")
