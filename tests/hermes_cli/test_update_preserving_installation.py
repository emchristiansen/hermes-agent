"""Unwired preserving-update composition refuses incomplete fleets before protected work."""
from pathlib import Path
import os
from types import SimpleNamespace

import pytest

from gateway import installation_admission as admission
from hermes_cli import update_preserving_installation as preserving
from hermes_cli.update_cmd_posix_pause import PauseRefused


@pytest.fixture
def installation_lock(tmp_path, monkeypatch):
    path = tmp_path / "install.lock"
    monkeypatch.setattr(admission, "admission_path", lambda: path)
    monkeypatch.setattr(preserving, "admission_path", lambda: path)
    return path


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("owners", [[], [{"pid": 123}, {"pid": 456}]])
def test_incomplete_or_unsupported_fleet_cannot_reach_protected_work(installation_lock, monkeypatch, owners):
    from hermes_cli import update_cmd_posix_pause as pause
    monkeypatch.setattr(preserving, "_installation_gateways", lambda: owners)
    monkeypatch.setattr(pause, "_stop_gateways_preserving", lambda *a: pytest.fail("unsupported fleet stopped"))
    with pytest.raises(PauseRefused):
        with preserving.preserving_installation_pause({}):
            pytest.fail("protected checkout move was reached")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("witness", [None, {"pid": 123}, {"pid": 456, "installation_admission": "other"}])
def test_unproved_process_census_never_becomes_an_empty_fleet(installation_lock, monkeypatch, witness):
    from gateway import control_socket
    from hermes_cli import update_fleet_scope, update_lock
    monkeypatch.setattr(update_lock, "incarnation_live", lambda pid: True)
    monkeypatch.setattr(preserving, "_strict_gateway_pids", lambda **kw: [123])
    monkeypatch.setattr(update_fleet_scope, "gateway_pid_home", lambda pid: "/disposable")
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: witness)
    with pytest.raises(PauseRefused):
        preserving._installation_gateways()


@pytest.mark.platforms("posix")
def test_old_admission_witness_without_runtime_lease_is_not_qualified(installation_lock, monkeypatch):
    from gateway import control_socket
    from hermes_cli import update_fleet_scope
    monkeypatch.setattr(preserving, "_strict_gateway_pids", lambda: [123])
    monkeypatch.setattr(update_fleet_scope, "gateway_pid_home", lambda pid: "/disposable")
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: {
        "pid": 123, "installation_admission": str(admission.admission_path()),
    })
    with pytest.raises(PauseRefused, match="runtime lease"):
        preserving._installation_gateways()


@pytest.mark.platforms("posix")
def test_exclusive_fence_is_held_during_census_and_protected_work(installation_lock, monkeypatch):
    import subprocess
    import sys
    from hermes_cli import update_cmd_posix_pause as pause, update_lock
    calls = []

    def ordinary_updater():
        code = '''
import sys
from pathlib import Path
from hermes_cli import update_lock as lock
lock.checkout_lock_path = lambda root=None: Path(sys.argv[1])
held = lock.UpdateLock()
try:
    print(held.acquire_checkout(Path.cwd()), flush=True)
finally:
    held.release()
'''
        result = subprocess.run([sys.executable, "-c", code, str(update_lock.checkout_lock_path())],
                                capture_output=True, text=True, timeout=10, check=False)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def census():
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationAdmission():
                pytest.fail("startup admitted during census")
        calls.append("census")
        return [{"pid": 123}] if len(calls) == 1 else []

    fence = SimpleNamespace(close=lambda: calls.append("home-released"))
    monkeypatch.setattr(preserving, "_installation_gateways", census)
    monkeypatch.setattr(pause, "_stop_gateways_preserving", lambda *a: fence)
    with preserving.preserving_installation_pause({}) as held:
        held.require_exclusive()
        calls.append("protected")
        assert ordinary_updater() == "False"
        with pytest.raises(admission.AdmissionConflict):
            with admission.InstallationAdmission():
                pytest.fail("new-home startup entered protected interval")
    assert calls == ["census", "census", "protected", "home-released"]
    assert ordinary_updater() == "True"
    with admission.InstallationAdmission():
        pass


@pytest.mark.platforms("linux")
def test_actual_idle_owner_exit_yields_installation_fence_and_blocks_second_home(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from gateway.status import get_process_start_time
    from hermes_cli import gateway, update_cmd_posix_pause as pause, update_pause_record as record
    from tests.gateway.fixtures.local_recovery_probe import child_env, daemon

    root = Path(__file__).resolve().parents[2]
    home, second, user = tmp_path / "state", tmp_path / "second", tmp_path / "user"
    for path in (home, second, user):
        path.mkdir(mode=0o700)
    config = json.dumps({"gateway": {"multiplex_profiles": False}})
    for path in (home, second):
        (path / "config.yaml").write_text(config)
    env = child_env()
    shim = tmp_path / "admission-shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(
        "from pathlib import Path\nfrom gateway import installation_admission as a\n"
        f"a.admission_path = lambda: Path({str(admission.admission_path())!r})\n")
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(shim) + ":" + str(root), PYTHONUNBUFFERED="1")
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause.json")
    monkeypatch.setattr(pause, "_drain_budget", lambda: 60.0)
    with daemon(root, home, env, barrier=False) as (owner, desc):
        assert desc["installation_admission"] == str(admission.admission_path())
        assert desc["installation_runtime"] == str(admission.runtime_lease_path())
        # Only this isolated fixture process is a member of the test census.
        monkeypatch.setattr(preserving, "_strict_gateway_pids", lambda **kw: [owner.pid] if owner.poll() is None else [])
        entry = {"pid": owner.pid, "ct": get_process_start_time(owner.pid), "home": str(home),
                 "argv": gateway._capture_gateway_argv(owner.pid)}
        token = {"pause_id": "installation", "resume_needed": True, "stop_requested": [str(owner.pid)],
                 "stop_sent": [], "unmapped": [entry],
                 "identities": {str(owner.pid): record.identity(owner.pid)["ct"]}}
        with preserving.preserving_installation_pause(token) as held:
            held.require_exclusive()
            assert owner.wait(timeout=5) == 75
            contender = ProfileOwnership()
            try:
                with pytest.raises(OwnershipConflict):
                    contender.reserve([home])
            finally:
                contender.close()
            second_env = {**env, "HERMES_HOME": str(second)}
            result = subprocess.run([sys.executable, "-m", "gateway.run"],
                                    cwd=root, env=second_env, capture_output=True, text=True, timeout=30, check=False)
            assert result.returncode != 0
            assert "installation admission is busy" in result.stdout + result.stderr
            assert not (second / "gateway.pid").exists()
        assert record.read()["token"]["stop_sent"] == [str(owner.pid)]
        with admission.InstallationAdmission():
            pass


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("fault_stage", ["initial", "final"])
@pytest.mark.parametrize("fault", ["proc-list", "proc-cmdline", "ps-exit", "ps-empty", "ps-malformed", "none"])
def test_actual_census_completeness_at_both_boundaries(
    installation_lock, monkeypatch, fault_stage, fault,
):
    from gateway import control_socket, status
    from hermes_cli import gateway, update_fleet_scope, update_cmd_posix_pause as pause
    stage, effects = ["initial"], []
    actual_isdir, actual_listdir = os.path.isdir, os.listdir
    actual_read = Path.read_bytes
    me = os.getpid()

    def isdir(path):
        return not fault.startswith("ps-") if str(path) == "/proc" else actual_isdir(path)

    def listdir(path):
        if str(path) != "/proc":
            return actual_listdir(path)
        if fault == "proc-list" and stage[0] == fault_stage:
            raise PermissionError("fixture: process directory unavailable")
        return [str(me), "123"] if stage[0] == "initial" else [str(me)]

    def read(path):
        if not str(path).startswith("/proc/"):
            return actual_read(path)
        if fault == "proc-cmdline" and stage[0] == fault_stage:
            raise PermissionError("fixture: command line unavailable")
        return b"python\0-m\0gateway.run\0" if str(path).split("/")[2] == "123" else b"python\0-m\0pytest\0"

    def ps(*args, **kwargs):
        if stage[0] == fault_stage:
            if fault == "ps-exit":
                return SimpleNamespace(returncode=1, stdout="")
            return SimpleNamespace(returncode=0, stdout="" if fault == "ps-empty" else "invalid-row")
        rows = f"{me} python -m pytest\n"
        if stage[0] == "initial":
            rows += "123 python -m gateway.run\n"
        return SimpleNamespace(returncode=0, stdout=rows)

    def stop(*args):
        effects.append("drain")
        stage[0] = "final"
        return SimpleNamespace(close=lambda: effects.append("release"))

    monkeypatch.setattr(os.path, "isdir", isdir)
    monkeypatch.setattr(os, "listdir", listdir)
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(preserving.subprocess, "run", ps)
    monkeypatch.setattr(gateway, "_get_service_pids", lambda **kw: [123] if stage[0] == "initial" else [])
    monkeypatch.setattr(update_fleet_scope, "gateway_pid_home", lambda pid: "/disposable")
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: {
        "pid": 123, "start_time": 42, "supervisor": "none", "launch_supervisor": "manual",
        "installation_admission": str(admission.admission_path()),
        "installation_runtime": str(admission.runtime_lease_path()),
    })
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 42)
    monkeypatch.setattr(gateway, "_capture_gateway_argv", lambda pid: ["python", "-m", "gateway.run"])
    monkeypatch.setattr(pause, "_stop_gateways_preserving", stop)
    if fault == "none":
        with preserving.preserving_installation_pause({}):
            effects.append("protected")
        assert effects == ["drain", "protected", "release"]
    else:
        with pytest.raises(PauseRefused):
            with preserving.preserving_installation_pause({}):
                pytest.fail("incomplete census authorized protected work")
        assert effects == ([] if fault_stage == "initial" else ["drain", "release"])


@pytest.mark.platforms("posix")
def test_qualified_runtime_absent_from_census_still_prevents_protected_work(installation_lock, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause
    censuses = iter([[{"pid": 123}], []])
    monkeypatch.setattr(preserving, "_installation_gateways", lambda: next(censuses))
    monkeypatch.setattr(pause, "_stop_gateways_preserving", lambda *args: SimpleNamespace(close=lambda: None))
    with admission.InstallationRuntimeLease():
        with pytest.raises(admission.AdmissionConflict):
            with preserving.preserving_installation_pause({}):
                pytest.fail("a census-unrecognized admitted runtime survived protected work")
