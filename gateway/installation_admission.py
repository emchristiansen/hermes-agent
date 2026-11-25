"""Installation-scoped admission exclusion for a preserving POSIX update.

A shared hold covers startup and hot-serve publication, not the runtime's life.
An exclusive hold starts before discovery and ends before recovery starts owners.
The lock inode is permanent and the checkout identity, not a profile home, is its key.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import logging
import errno
import os
from pathlib import Path
import stat
import sys


def runtime_lease_path() -> Path:
    return admission_path().with_name("hermes-preserving-runtime.lock")


class AdmissionConflict(OSError):
    """The installation cannot admit an owner during a preserving update."""


def admission_path() -> Path:
    from hermes_cli.update_lock import checkout_lock_path
    return checkout_lock_path().resolve().with_name("hermes-preserving-admission.lock")


class InstallationAdmission:
    def __init__(self, *, exclusive: bool = False):
        self._exclusive = exclusive
        self._fd: int | None = None
        self._path: Path | None = None
        self.protected = False
        self._pid: int | None = None

    def _lock_path(self) -> Path:
        return admission_path()

    def __enter__(self):
        if self._fd is not None:
            raise AdmissionConflict("installation admission is already held")
        if sys.platform == "win32":
            if self._exclusive:
                raise AdmissionConflict("preserving installation updates require POSIX admission fencing")
            return self
        import fcntl

        path = self._lock_path()
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags, 0o644)
        except OSError as exc:
            # Ordinary startup from an immutable checkout still works.
            # It never attests a preserving-update fence.
            if not self._exclusive and exc.errno == errno.EROFS:
                return self
            raise AdmissionConflict(f"cannot open installation admission lock {path}: {exc}") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise AdmissionConflict(f"unsafe installation admission lock {path}")
            operation = fcntl.LOCK_EX if self._exclusive else fcntl.LOCK_SH
            try:
                fcntl.flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AdmissionConflict(f"installation admission is busy: {path}") from exc
            current = path.stat(follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                raise AdmissionConflict(f"installation admission lock changed: {path}")
        except BaseException:
            os.close(fd)
            self.close()
            raise
        self._fd, self._path, self.protected = fd, path, True
        self._pid = os.getpid()
        return self

    def require_exclusive(self) -> None:
        if (self._fd is None or self._pid != os.getpid() or not self._exclusive
                or not self.protected or self._path != self._lock_path()):
            raise AdmissionConflict("a live exclusive installation admission fence is required")
        info, current = os.fstat(self._fd), self._path.stat(follow_symlinks=False)
        if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
            raise AdmissionConflict("installation admission fence no longer names its locked inode")

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self.protected = False

    def __exit__(self, *args):
        self.close()


class InstallationRuntimeLease(InstallationAdmission):
    """A qualified runtime keeps its lease through shutdown, even with nonstandard argv."""

    def _lock_path(self) -> Path:
        return runtime_lease_path()

    def __exit__(self, *args):
        if not self._exclusive and self._fd is not None:
            from gateway.runtime_ownership import process_ownership
            if process_ownership.homes:
                # A retained writer can still own stores after startup returns.
                # Keep the kernel witness until process exit rather than certify quiescence.
                _retained_runtime_leases.append(self)
                return
        self.close()


_retained_runtime_leases: list[InstallationRuntimeLease] = []
_startup: ContextVar[InstallationAdmission | None] = ContextVar("installation_startup_admission", default=None)
_runtime: ContextVar[InstallationRuntimeLease | None] = ContextVar("installation_runtime_lease", default=None)


@contextmanager
def _runtime_scope():
    with InstallationRuntimeLease() as lease:
        token = _runtime.set(lease)
        try:
            yield
        finally:
            _runtime.reset(token)


def admitted_operation(function):
    @wraps(function)
    async def admitted(*args, **kwargs):
        with InstallationAdmission():
            return await function(*args, **kwargs)
    return admitted


def admitted_startup(function):
    @wraps(function)
    async def admitted(*args, **kwargs):
        inherited = _startup.get()
        if inherited is not None and inherited.protected:
            with _runtime_scope():
                return await function(*args, **kwargs)
        try:
            with InstallationAdmission() as admission, _runtime_scope():
                token = _startup.set(admission)
                try:
                    return await function(*args, **kwargs)
                finally:
                    _startup.reset(token)
        except AdmissionConflict as exc:
            logging.getLogger(__name__).error("Gateway startup refused: %s", exc)
            return False
    return admitted


def admitted_cli_startup(function):
    @wraps(function)
    def admitted(*args, **kwargs):
        inherited = _startup.get()
        if inherited is not None and inherited.protected:
            return function(*args, **kwargs)
        try:
            with InstallationAdmission() as admission:
                token = _startup.set(admission)
                try:
                    return function(*args, **kwargs)
                finally:
                    _startup.reset(token)
        except AdmissionConflict as exc:
            logging.getLogger(__name__).error("Gateway startup refused: %s", exc)
            raise SystemExit(1) from exc
    return admitted


def startup_admission_identity() -> str | None:
    admission = _startup.get()
    runtime = _runtime.get()
    if admission is not None and admission.protected and runtime is not None and runtime.protected:
        return str(admission_path())
    return None


def startup_runtime_identity() -> str | None:
    return str(runtime_lease_path()) if startup_admission_identity() is not None else None


def release_startup_admission() -> None:
    admission = _startup.get()
    if admission is None:
        raise AdmissionConflict("gateway startup has no installation admission")
    admission.close()
