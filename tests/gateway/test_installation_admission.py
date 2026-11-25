"""The installation admission fence excludes startup/publication across profile homes."""
import asyncio
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gateway import installation_admission as admission

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def lock_path(tmp_path, monkeypatch):
    path = tmp_path / "installation.lock"
    monkeypatch.setattr(admission, "admission_path", lambda: path)
    return path


@contextmanager
def shared_child(lock_path):
    code = '''
import sys
from pathlib import Path
from gateway import installation_admission as a
a.admission_path = lambda: Path(sys.argv[1])
with a.InstallationAdmission():
    print("admitted", flush=True)
    sys.stdin.read(1)
'''
    child = subprocess.Popen([sys.executable, "-c", code, str(lock_path)],
                             cwd=Path(__file__).resolve().parents[2],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "admitted"
        yield child
    finally:
        child.communicate("x", timeout=10)
        assert child.returncode == 0


def test_startup_in_flight_prevents_exclusive_census(lock_path):
    with shared_child(lock_path):
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationAdmission(exclusive=True):
                pytest.fail("exclusive census ran during startup")
    with admission.InstallationAdmission(exclusive=True) as held:
        held.require_exclusive()


def test_exclusive_fence_prevents_other_startup_and_competing_updater(lock_path):
    with admission.InstallationAdmission(exclusive=True) as held:
        held.require_exclusive()
        for exclusive in (False, True):
            with pytest.raises(admission.AdmissionConflict):
                with admission.InstallationAdmission(exclusive=exclusive):
                    pytest.fail("competing installation admission")
    with pytest.raises(admission.AdmissionConflict):
        held.require_exclusive()


def test_kernel_releases_crashed_updater_fence(lock_path):
    code = '''
import os, sys
from pathlib import Path
from gateway import installation_admission as a
a.admission_path = lambda: Path(sys.argv[1])
with a.InstallationAdmission(exclusive=True):
    os._exit(37)
'''
    child = subprocess.run([sys.executable, "-c", code, str(lock_path)],
                           cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=10, check=False)
    assert child.returncode == 37, child.stderr
    with admission.InstallationAdmission():
        pass


@pytest.mark.asyncio
async def test_actual_startup_refuses_before_host_attach_or_replace(lock_path, monkeypatch):
    from gateway import run, run_bootstrap

    def forbidden(*args, **kwargs):
        pytest.fail("startup reached host attach/replace behind exclusive fence")

    monkeypatch.setattr(run, "_host_attach_or_none", forbidden)
    with admission.InstallationAdmission(exclusive=True):
        assert await run_bootstrap.start_gateway(replace=True, force=True) is False


@pytest.mark.asyncio
async def test_actual_hotserve_entrances_refuse_before_mutation(lock_path):
    from gateway.run_profile_reconcile import GatewayProfileReconcileMixin

    runner = SimpleNamespace()
    with admission.InstallationAdmission(exclusive=True):
        with pytest.raises(admission.AdmissionConflict):
            await GatewayProfileReconcileMixin.reconcile_served_profiles(runner)
        with pytest.raises(admission.AdmissionConflict):
            await GatewayProfileReconcileMixin._apply_profile_changes(
                runner, {}, ["new"], [], [], reason="control-socket")


@pytest.mark.asyncio
async def test_admission_spans_await_through_complete_publication(lock_path):
    entered, publish = asyncio.Event(), asyncio.Event()
    writes = []

    @admission.admitted_operation
    async def hotserve():
        entered.set()
        await publish.wait()
        writes.append("published")

    task = asyncio.create_task(hotserve())
    await entered.wait()
    with pytest.raises(admission.AdmissionConflict):
        with admission.InstallationAdmission(exclusive=True):
            pytest.fail("census raced unpublished authority")
    publish.set()
    await task
    assert writes == ["published"]
    with admission.InstallationAdmission(exclusive=True):
        pass


@pytest.mark.asyncio
async def test_startup_releases_only_after_ready_and_on_failure(lock_path):
    @admission.admitted_startup
    async def start():
        assert admission.startup_admission_identity() == str(lock_path)
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationAdmission(exclusive=True):
                pytest.fail("census raced startup")
        admission.release_startup_admission()
        with admission.InstallationAdmission(exclusive=True):
            pass
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationRuntimeLease(exclusive=True):
                pytest.fail("READY incorrectly retired the runtime lifetime witness")
        return True

    assert await start() is True
    assert admission.startup_admission_identity() is None
    with admission.InstallationRuntimeLease(exclusive=True):
        pass

    @admission.admitted_startup
    async def failed():
        raise ValueError("startup failed")

    with pytest.raises(ValueError):
        await failed()
    with admission.InstallationAdmission(exclusive=True):
        pass


def test_cli_dispatch_and_foreground_entry_refuse_before_effects(lock_path, monkeypatch):
    from hermes_cli import gateway
    from hermes_cli.gateway_admission import run_command

    def forbidden(*args, **kwargs):
        pytest.fail("CLI reached supervisor redirect or host attach behind fence")

    monkeypatch.setattr(gateway, "_maybe_redirect_run_to_s6_supervision", forbidden)
    monkeypatch.setattr(gateway, "_attach_to_host_gateway_or_guard", forbidden)
    with admission.InstallationAdmission(exclusive=True):
        with pytest.raises(SystemExit) as dispatch:
            run_command(SimpleNamespace(force=True, replace=True))
        with pytest.raises(SystemExit) as foreground:
            gateway.run_gateway(force=True, replace=True)
    assert dispatch.value.code == foreground.value.code == 1


def test_nested_cli_and_async_startup_share_one_ready_release(lock_path):
    @admission.admitted_startup
    async def start():
        admission.release_startup_admission()
        with admission.InstallationAdmission(exclusive=True):
            pass
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationRuntimeLease(exclusive=True):
                pytest.fail("READY incorrectly retired the runtime lifetime witness")
        return True

    @admission.admitted_cli_startup
    def foreground():
        return asyncio.run(start())

    @admission.admitted_cli_startup
    def cli():
        return foreground()

    assert cli() is True


def test_unsafe_inode_never_grants_fence(lock_path, tmp_path):
    other = tmp_path / "other"
    other.write_text("retained")
    lock_path.symlink_to(other)
    with pytest.raises(admission.AdmissionConflict):
        with admission.InstallationAdmission(exclusive=True):
            pytest.fail("symlinked lock granted admission")
    assert other.read_text() == "retained"


@pytest.mark.parametrize("verb", ["start", "restart"])
@pytest.mark.parametrize("all_profiles", [False, True])
def test_lifecycle_admission_precedes_profile_and_supervisor_effects(lock_path, monkeypatch, verb, all_profiles):
    from hermes_cli import gateway, gateway_profile_lifecycle
    effects = []
    monkeypatch.setattr(gateway, "_refuse_from_inside_gateway", lambda *args: None)
    monkeypatch.setattr(gateway_profile_lifecycle, "profile_lifecycle",
                        lambda *args: effects.append("profile-effect") or True)
    command = gateway._GATEWAY_SUBCOMMANDS[verb]
    args = SimpleNamespace(force=True, system=False, all=all_profiles)
    command(args)
    assert effects == ["profile-effect"]
    effects.clear()
    with admission.InstallationAdmission(exclusive=True):
        with pytest.raises(SystemExit) as refused:
            command(args)
        assert refused.value.code == 1
    assert effects == []


def test_retained_profile_ownership_keeps_runtime_lease_until_process_exit(lock_path, monkeypatch):
    from gateway import runtime_ownership
    monkeypatch.setattr(runtime_ownership, "process_ownership", SimpleNamespace(homes=("retained-home",)))
    held = admission.InstallationRuntimeLease()
    try:
        with held:
            pass
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationRuntimeLease(exclusive=True):
                pytest.fail("retained profile stores lost their installation witness")
    finally:
        held.close()
        admission._retained_runtime_leases.remove(held)
