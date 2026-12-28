"""A lock on an open file, which the system gives up when the process ends, even if it is killed."""

from __future__ import annotations

import os
import sys
from typing import IO, Any

if sys.platform == "win32":
    import msvcrt

    #: The locked byte. Nobody else can read a locked byte on Windows, so it is one that no
    #: file here ever reaches.
    _PLACE = 2**30

    def _at_place(file: IO[Any], mode: int) -> None:
        before = os.lseek(file.fileno(), 0, os.SEEK_CUR)
        os.lseek(file.fileno(), _PLACE, os.SEEK_SET)
        try:
            msvcrt.locking(file.fileno(), mode, 1)
        finally:
            os.lseek(file.fileno(), before, os.SEEK_SET)

    def lock_file(file: IO[Any]) -> bool:
        """Lock an open file for this handle alone. False if somebody else holds the lock."""
        try:
            _at_place(file, msvcrt.LK_NBLCK)
        except OSError:
            return False
        return True

    def unlock_file(file: IO[Any]) -> None:
        """Give up the lock of :func:`lock_file`."""
        _at_place(file, msvcrt.LK_UNLCK)

else:
    import fcntl

    def lock_file(file: IO[Any]) -> bool:
        """Lock an open file for this handle alone. False if somebody else holds the lock."""
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        except OSError:  # some network drives have no locks; work without one, as before
            return True
        return True

    def unlock_file(file: IO[Any]) -> None:
        """Give up the lock of :func:`lock_file`."""
        fcntl.flock(file, fcntl.LOCK_UN)
