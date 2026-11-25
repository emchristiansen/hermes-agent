"""Unwired preserving-update composition: census, drain and installation exclusion.

This does not select a new update policy or call any checkout mutation.
The caller must supply the complete recovery token.
Enter this context before protected work.
Resume retained obligations only after this context has closed.
Unsupported owners and unknown witnesses refuse before protected work, never force.
Qualification requires the new runtime-lease witness, not the older admission path alone.
Kernel runtime leases also exclude qualified owners with nonstandard command lines.
This unwired helper does not qualify arbitrary old or unrecognized launchers.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import shlex
import subprocess
from pathlib import Path

from gateway.installation_admission import (
    InstallationAdmission, InstallationRuntimeLease, admission_path, runtime_lease_path,
)
from hermes_cli.update_cmd_posix_pause import PauseRefused


def _strict_process_rows() -> list[tuple[int, str]]:
    """Unknown process-table visibility is a refusal, never an empty census."""
    rows = []
    try:
        if os.path.isdir("/proc"):
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                try:
                    raw = Path(f"/proc/{name}/cmdline").read_bytes()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                words = [os.fsdecode(part) for part in raw.split(b"\0") if part]
                rows.append((int(name), shlex.join(words)))
        else:
            result = subprocess.run(["ps", "-Aww", "-o", "pid=,command="],
                                    capture_output=True, text=True, timeout=10, check=False)
            if result.returncode != 0:
                raise PauseRefused(f"process census ps failed with exit {result.returncode}")
            for line in result.stdout.splitlines():
                if not line.strip():
                    continue
                pid, command = line.strip().split(None, 1)
                rows.append((int(pid), command))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise PauseRefused("complete process census could not be read") from exc
    if os.getpid() not in {pid for pid, _command in rows}:
        raise PauseRefused("process census does not include its own observer")
    return rows


def _strict_gateway_pids() -> list[int]:
    from gateway.status import looks_like_gateway_runtime_command_line
    from hermes_cli.gateway import _get_service_pids

    # Service records supplement the complete process census; their absence is
    # never a substitute for a successful process-table observation.
    rows = _strict_process_rows()
    return sorted({*map(int, _get_service_pids(all_profiles=True)),
                   *(pid for pid, command in rows if looks_like_gateway_runtime_command_line(command))})


def _installation_gateways() -> list[dict]:
    from gateway.control_socket import identify_gateway, launch_supervisor
    from gateway.status import get_process_start_time
    from hermes_cli.gateway import _capture_gateway_argv
    from hermes_cli.update_fleet_scope import gateway_pid_home
    from hermes_cli.update_lock import incarnation_live

    entries = []
    for pid in _strict_gateway_pids():
        home = gateway_pid_home(pid)
        if home is None:
            if incarnation_live(pid) is False:
                continue
            raise PauseRefused(f"gateway PID {pid} has unknown home/installation ownership")
        witness = identify_gateway(Path(home))
        if (not witness or witness.get("pid") != pid
                or not isinstance(witness.get("installation_admission"), str)):
            if incarnation_live(pid) is False:
                continue
            raise PauseRefused(f"gateway PID {pid} has no bound installation admission witness")
        if witness["installation_admission"] != str(admission_path()):
            continue
        if witness.get("installation_runtime") != str(runtime_lease_path()):
            raise PauseRefused(f"gateway PID {pid} lacks a qualified runtime lease")
        born = get_process_start_time(pid)
        argv = _capture_gateway_argv(pid)
        if (type(born) is not int or witness.get("start_time") != born
                or launch_supervisor(witness) != "manual" or not argv):
            raise PauseRefused(f"gateway PID {pid} cannot be preserving-paused with known manual ownership")
        entries.append({"pid": pid, "ct": born, "home": str(home), "argv": list(argv)})
    return entries


@contextmanager
def _checkout_fence():
    from hermes_cli.update_lock import UpdateLock, describe_holder
    from hermes_cli.update_pause_record import install_root

    lock = UpdateLock()
    try:
        if not lock.acquire_checkout(install_root()):
            raise PauseRefused(describe_holder(lock.holder))
        yield
    finally:
        lock.release()


@contextmanager
def preserving_installation_pause(token: dict):
    """Fence startup/hot-serve across homes before taking the whole installation census.

    Only one manual bare owner is supported for now.
    A larger or unproved fleet refuses; a profile-home reservation is not global.
    Every exit closes the fences, never the retained recovery obligation.
    No update entrance calls this until the separate operational wiring is qualified.
    """
    from hermes_cli.update_cmd_posix_pause import _stop_gateways_preserving

    with _checkout_fence(), InstallationAdmission(exclusive=True) as installation:
        entries = _installation_gateways()
        if len(entries) != 1:
            raise PauseRefused("preserving update requires exactly one proved manual installation owner")
        home_fence = _stop_gateways_preserving(token, entries)
        try:
            installation.require_exclusive()
            if _installation_gateways():
                raise PauseRefused("an installation owner remained after preserving drain")
            with InstallationRuntimeLease(exclusive=True) as runtime:
                runtime.require_exclusive()
                yield installation
        finally:
            home_fence.close()
