"""
Filesystem call hooks: record Python-level file calls as ``fs.*`` spans.

Patches, process-wide and once, the calls a file read, write or delete goes
through:

- builtins.open / io.open -> ``fs.open`` (func ``open``, or ``os.fdopen``
  when an fd is wrapped: os.fdopen calls io.open, so both bindings are
  patched); the file it returns records write / readinto / close as
  ``fs.write`` / ``fs.readinto`` / ``fs.close``
- os.open / os.write / os.close -> ``fs.open`` / ``fs.write`` / ``fs.close``
- os.remove / os.unlink -> ``fs.unlink`` (separate builtins, neither calls
  the other, so one deletion is one span)

The caller decides what is recorded. ``install`` takes two checks, run on
every hooked call: ``record_io`` for open/write/readinto/close and
``record_unlink`` for remove/unlink. When a check returns False, the call
runs untraced.

``fs.write`` and ``fs.readinto`` record the bytes actually moved. A failed
call keeps the span's ``error``.

These are Python-level calls, not syscalls: a buffered write or readinto can
issue several write(2)/read(2) underneath.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kvbench.trace import spans

Check = Callable[[], bool]

_checks: tuple[Check, Check] | None = None  # (record_io, record_unlink), set by install


def install(record_io: Check, record_unlink: Check) -> None:
    """Patch open/io.open/os.open/os.write/os.close/os.remove/os.unlink once per process.

    Never uninstalled: a call the checks turn down passes straight through,
    so leaving the hooks in place after tracing stops is inert.

    Args:
        record_io: True when an open/write/readinto/close made now is recorded.
        record_unlink: True when an os.remove/os.unlink made now is recorded.

    Raises:
        RuntimeError: If the hooks are already installed with other checks.
    """
    global _checks
    if _checks is not None:
        if _checks != (record_io, record_unlink):
            raise RuntimeError("filesystem hooks are already installed with other checks")
        return
    import builtins
    import io
    import os

    orig_open, orig_os_open, orig_os_write, orig_os_close = (
        builtins.open, os.open, os.write, os.close,
    )

    def traced_unlink(func: str, orig: Any) -> Any:
        def traced(path, *, dir_fd=None):  # type: ignore[no-untyped-def]
            if not record_unlink():
                return orig(path, dir_fd=dir_fd)
            # a dir_fd makes path relative to that directory, not to the cwd
            where = {"path": os.fsdecode(path)} | ({"dir_fd": dir_fd} if dir_fd is not None else {})
            return _fs_call("fs.unlink", lambda: orig(path, dir_fd=dir_fd), func=func, **where)

        return traced

    traced_os_remove = traced_unlink("os.remove", os.remove)
    traced_os_unlink = traced_unlink("os.unlink", os.unlink)

    def traced_open(file, mode="r", *args, **kwargs):  # type: ignore[no-untyped-def]
        if not record_io():
            return orig_open(file, mode, *args, **kwargs)
        # an int is an fd being wrapped (os.fdopen goes through io.open)
        if isinstance(file, int):
            func, where = "os.fdopen", {"fd": file}
        else:
            func, where = "open", {"path": os.fsdecode(file)}
        with spans.span("fs.open", func=func, mode=mode, **where) as sp:
            inner = orig_open(file, mode, *args, **kwargs)
            sp.set(fd=inner.fileno())
        return _TracedFile(inner, record_io)

    def traced_os_open(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not record_io():
            return orig_os_open(path, flags, *args, **kwargs)
        with spans.span("fs.open", func="os.open", path=os.fsdecode(path), flags=flags) as sp:
            fd = orig_os_open(path, flags, *args, **kwargs)
            sp.set(fd=fd)
        return fd

    def traced_os_write(fd, data):  # type: ignore[no-untyped-def]
        if not record_io():
            return orig_os_write(fd, data)
        return _fs_call("fs.write", lambda: orig_os_write(fd, data), _n, func="os.write", fd=fd)

    def traced_os_close(fd):  # type: ignore[no-untyped-def]
        if not record_io():
            return orig_os_close(fd)
        return _fs_call("fs.close", lambda: orig_os_close(fd), func="os.close", fd=fd)

    builtins.open = io.open = traced_open  # type: ignore[assignment]
    os.open = traced_os_open  # type: ignore[assignment]
    os.write = traced_os_write  # type: ignore[assignment]
    os.close = traced_os_close  # type: ignore[assignment]
    os.remove = traced_os_remove  # type: ignore[assignment]
    os.unlink = traced_os_unlink  # type: ignore[assignment]
    _checks = (record_io, record_unlink)


def _fs_call(name: str, call: Any, nbytes: Any = None, **attrs: Any) -> Any:
    """Run ``call()`` as span ``name``; ``nbytes(result)`` sets ``bytes``."""
    with spans.span(name, **attrs) as sp:
        result = call()
        if nbytes is not None:
            sp.set(bytes=nbytes(result))
    return result


def _n(result: Any) -> int:
    # write/readinto return the byte count actually moved (None when a
    # non-blocking handle would block); record it, not the buffer size, so a
    # short write shows up.
    return int(result or 0)


class _TracedFile:
    """File proxy recording write / readinto / close as fs.* spans."""

    __slots__ = ("_inner", "_record")

    def __init__(self, inner: Any, record: Check) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_record", record)

    def __enter__(self) -> _TracedFile:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()  # so a `with` block's close is recorded too
        return False

    def _fd(self) -> dict[str, int]:
        # read before the call: fileno() raises once the file is closed
        # (e.g. the `with` exit's close after an explicit one)
        try:
            return {"fd": self._inner.fileno()}
        except (OSError, ValueError):
            return {}

    def write(self, b: Any) -> Any:
        if not self._record():
            return self._inner.write(b)
        return _fs_call("fs.write", lambda: self._inner.write(b), _n, func="file.write", **self._fd())

    def readinto(self, b: Any) -> Any:
        if not self._record():
            return self._inner.readinto(b)
        return _fs_call("fs.readinto", lambda: self._inner.readinto(b), _n, func="file.readinto", **self._fd())

    def close(self) -> Any:
        if not self._record():
            return self._inner.close()
        return _fs_call("fs.close", self._inner.close, func="file.close", **self._fd())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)
