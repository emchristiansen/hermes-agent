"""Preserving update requests never escalate an uncertain gateway response."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _native_start(monkeypatch):
    from gateway import status
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 1)


def test_bound_request_cannot_fall_back_to_older_unbound_verb(monkeypatch, tmp_path):
    from gateway import control_socket

    called = []
    old_server = control_socket.GatewayControlServer(
        home=tmp_path, verb_handlers={"pause-preserving-active": lambda: called.append("old") or {"pausing": True}})

    def exchange(home, request, timeout):
        return old_server.handle_request_line(request)

    monkeypatch.setattr(control_socket, "_IS_WINDOWS", False)
    monkeypatch.setattr(control_socket, "_query_unix_socket", exchange)
    assert control_socket.pause_gateway_preserving_active(tmp_path, expected_pid=123, expected_start_time=1) is None
    assert called == []


def test_unrecorded_gateway_cannot_be_asked_to_stop(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: pytest.fail("incomplete ledger persisted"))
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: pytest.fail("unrecoverable stop request sent"))
    with pytest.raises(pause.PauseRefused, match="record"):
        pause._stop_gateways_preserving({"pause_id": "test"}, [entry])


def test_mismatched_recovery_identity_cannot_be_asked_to_stop(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:old"}}
    monkeypatch.setattr(record, "identity", lambda *args: {"pid": 123, "ct": "ct:new"})
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: pytest.fail("mismatched record persisted"))
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: pytest.fail("wrong identity stopped"))
    with pytest.raises(pause.PauseRefused, match="identity"):
        pause._stop_gateways_preserving(token, [entry])


def test_stale_native_identity_refuses_before_checkpoint(monkeypatch, tmp_path):
    from gateway import control_socket, status
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:current"}}
    monkeypatch.setattr(record, "identity", lambda *args: {"pid": 123, "ct": "ct:current"})
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 2)
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: pytest.fail("stale identity checkpointed"))
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: pytest.fail("stale identity requested"))
    with pytest.raises(pause.PauseRefused, match="identity"):
        pause._stop_gateways_preserving(token, [entry])


def test_unknown_preserving_response_refuses_without_force_or_replay(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    calls = []
    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_sent": [], "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: calls.append("record"))
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda home, **kwargs: calls.append(("request", home, kwargs)) or None)
    monkeypatch.setattr(pause, "_stop_at_once", lambda entry: pytest.fail("forceful fallback"))
    monkeypatch.setattr(pause.os, "kill", lambda *args: pytest.fail("signal escalation"))
    monkeypatch.setattr(pause, "_relaunch_bare", lambda entry: pytest.fail("unconfirmed replay"))

    with pytest.raises(pause.PauseRefused):
        pause._stop_gateways_preserving(token, [entry])

    assert calls == ["record", ("request", Path(tmp_path), {"expected_pid": 123, "expected_start_time": 1})]
    assert token["stop_sent"] == ["123"]


def test_definitive_identity_refusal_does_not_leave_new_replay_debt(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "platform": "posix", "resume_needed": True,
             "stop_sent": [], "stop_requested": ["123"], "unmapped": [entry],
             "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause.json")
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: {"pausing": False, "request_outcome": "identity_mismatch", "pid": 456})
    with pytest.raises(pause.PauseRefused):
        pause._stop_gateways_preserving(token, [entry])
    saved = record.read()["token"]
    assert "123" not in saved.get("stop_sent", [])
    assert entry not in saved.get("unmapped", [])


def test_identity_refusal_keeps_preexisting_same_pid_debt(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "platform": "posix", "resume_needed": True,
             "stop_sent": ["123"], "stop_requested": ["123"], "unmapped": [entry],
             "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause.json")
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    record.write(token)
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: {"pausing": False, "request_outcome": "identity_mismatch", "pid": 456})
    with pytest.raises(pause.PauseRefused):
        pause._stop_gateways_preserving(token, [entry])
    saved = record.read()["token"]
    assert "123" in saved["stop_sent"]
    assert entry in saved["unmapped"]


def test_failed_request_checkpoint_prevents_sending(monkeypatch, tmp_path):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_sent": [], "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})

    def fail_write(*args, **kwargs):
        raise OSError("durable record unavailable")

    monkeypatch.setattr(record, "write", fail_write)
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda home: pytest.fail("request sent without durable checkpoint"))
    with pytest.raises(OSError, match="durable record unavailable"):
        pause._stop_gateways_preserving(token, [entry])
    assert token["stop_sent"] == []  # A later sync must not invent a request that was never sent.


@pytest.mark.parametrize("reply", [
    {"pausing": "yes", "pid": 123, "attempt_id": "x"},
    {"pausing": True, "pid": 123, "attempt_id": 1},
    {"pausing": True, "pid": 456, "attempt_id": "x"},
])
def test_malformed_or_wrong_ack_never_proves_exit(monkeypatch, tmp_path, reply):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_sent": [], "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: None)
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active", lambda *args, **kwargs: reply)
    monkeypatch.setattr(pause, "_wait_gone", lambda *args, **kwargs: pytest.fail("invalid ACK accepted"))
    with pytest.raises(pause.PauseRefused):
        pause._stop_gateways_preserving(token, [entry])


def test_resume_does_not_replay_a_live_original(monkeypatch, tmp_path):
    from hermes_cli import update_cmd_posix_pause as pause

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"platform": "posix", "resume_needed": True, "unmapped": [entry], "posix_units": []}
    monkeypatch.setattr(pause, "_alive", lambda pid, ct: True)
    launched = []
    monkeypatch.setattr(pause, "_relaunch_bare", lambda item: launched.append(item) or 456)

    with pytest.raises(RuntimeError, match="still running"):
        pause.resume_paused_set(token)

    assert launched == []
    assert token["unmapped"] == [entry]
    assert token["resume_needed"] is True


def test_resume_holds_live_canonical_identity_even_when_native_is_stale(monkeypatch, tmp_path):
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"platform": "posix", "resume_needed": True, "unmapped": [entry],
             "posix_units": [], "identities": {"123": "ct:current"}}
    monkeypatch.setattr(pause, "_alive", lambda pid, ct: False)
    monkeypatch.setattr(record, "identity_is_live", lambda ident: ident == {"pid": 123, "ct": "ct:current"})
    monkeypatch.setattr(pause, "_relaunch_bare", lambda entry: pytest.fail("live canonical owner replayed"))
    with pytest.raises(RuntimeError, match="still running"):
        pause.resume_paused_set(token)
    assert token["unmapped"] == [entry] and token["resume_needed"] is True


def test_replacement_winning_home_lock_makes_preserving_pause_refuse(monkeypatch, tmp_path):
    from gateway import control_socket
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "test", "resume_needed": True, "stop_sent": [], "stop_requested": ["123"],
             "unmapped": [entry], "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    monkeypatch.setattr(record, "write", lambda *args, **kwargs: None)
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: {"pausing": True, "pid": 123, "attempt_id": "a"})
    contender = ProfileOwnership()

    def replacement_wins(*args):
        contender.reserve([tmp_path])
        return set()

    monkeypatch.setattr(pause, "_wait_gone", replacement_wins)
    try:
        with pytest.raises(pause.PauseRefused, match="could not be fenced"):
            pause._stop_gateways_preserving(token, [entry])
        assert token["stop_sent"] == ["123"]
    finally:
        contender.close()


def test_failed_resume_keeps_live_owner_debt_in_real_record(monkeypatch, tmp_path):
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_cmd_windows as windows
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "disposable", "platform": "posix", "resume_needed": True,
             "unmapped": [entry], "posix_units": [], "stop_requested": ["123"], "stop_sent": ["123"]}
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause.json")
    monkeypatch.setattr(record, "tree_is_whole", lambda token: (True, ""))
    monkeypatch.setattr(pause, "_alive", lambda pid, ct: True)
    monkeypatch.setattr(pause, "_relaunch_bare", lambda entry: pytest.fail("live owner replayed"))
    record.write(token)

    with pytest.raises(RuntimeError, match="still running"):
        windows._resume_windows_gateways_after_update(token)

    persisted = record.read()["token"]
    assert persisted["resume_needed"] is True
    assert persisted["unmapped"] == [entry]
    assert persisted["stop_sent"] == ["123"]


@pytest.fixture
def preserving_record(monkeypatch, tmp_path):
    from hermes_cli import update_pause_record as record

    entry = {"pid": 123, "ct": 1, "home": str(tmp_path), "argv": ["gateway"]}
    token = {"pause_id": "new", "platform": "posix", "resume_needed": True,
             "stop_sent": [], "stop_requested": ["123"], "unmapped": [entry],
             "unmapped_pids": [123], "identities": {"123": "ct:1"}}
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause.json")
    monkeypatch.setattr(record, "identity", lambda pid=None: {"pid": pid or 999, "ct": "ct:1"})
    return record, token, entry


@pytest.mark.parametrize("origin", ["sent", "legacy", "unknown-marker", "accepted-marker", "claim"])
def test_conditional_refusal_preserves_prior_or_unknown_debt(preserving_record, origin, monkeypatch, tmp_path):
    import copy
    import json

    record, token, entry = preserving_record
    previous = copy.deepcopy(token)
    if origin == "sent":
        previous["stop_sent"] = ["123"]
    elif origin == "legacy":
        previous.pop("stop_requested")
    elif origin in {"unknown-marker", "accepted-marker"}:
        marker = tmp_path / "stop-marker"
        previous.update(stopper_pid=999, stop_markers={"123": str(marker)})
        if origin == "unknown-marker":
            marker.write_text("incomplete JSON")
        else:
            record._accepted_path(marker).write_text(json.dumps(
                {"target_pid": 123, "stopper_pid": 999, "target_start_time": 1}))
    record.write(previous)
    if origin == "claim":
        claim = record.record_path().with_name(record.record_path().name + ".old.claim")
        claim.write_text(json.dumps(record.read()))
    receipt = record.checkpoint_preserving_request(token, 123)
    assert not record.reconcile_preserving_refusal(token, receipt)
    saved = record.read()["token"]
    assert "123" in saved["stop_sent"] and entry in saved["unmapped"]


def test_refusal_receipt_does_not_erase_concurrent_same_content_checkpoint(preserving_record):
    import threading

    record, token, entry = preserving_record
    receipt = record.checkpoint_preserving_request(token, 123)
    errors = []

    def consumer():
        try:
            with record._mutex():
                body = record.read()
                record._atomic_write(record.record_path(), body)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consumer)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive() and not errors
    assert not record.reconcile_preserving_refusal(token, receipt)
    assert entry in record.read()["token"]["unmapped"]
    assert "123" in token["stop_sent"]


def test_refusal_receipt_preserves_new_concurrent_obligation(preserving_record):
    record, token, entry = preserving_record
    receipt = record.checkpoint_preserving_request(token, 123)
    concurrent = record.read()["token"]
    other = {**entry, "pid": 456}
    concurrent["unmapped"].append(other)
    concurrent["stop_sent"].append("456")
    record.write(concurrent)
    assert not record.reconcile_preserving_refusal(token, receipt)
    record.sync(token)
    saved = record.read()["token"]
    assert saved["unmapped"] == [entry, other]
    assert set(saved["stop_sent"]) == {"123", "456"}


@pytest.mark.parametrize("after_replace", [False, True])
def test_uncertain_reconciliation_write_never_clears_callers_debt(preserving_record, monkeypatch, after_replace):
    record, token, entry = preserving_record
    receipt = record.checkpoint_preserving_request(token, 123)
    real = record._atomic_write

    def fail(path, body):
        if after_replace:
            real(path, body)
        raise OSError("uncertain durable replacement")

    monkeypatch.setattr(record, "_atomic_write", fail)
    with pytest.raises(OSError, match="uncertain durable"):
        record.reconcile_preserving_refusal(token, receipt)
    assert "123" in token["stop_sent"] and entry in token["unmapped"]
    if not after_replace:
        assert entry in record.read()["token"]["unmapped"]
    else:
        assert entry not in record.read()["token"]["unmapped"]


def test_checkpoint_without_a_returned_refusal_keeps_crash_recovery_debt(preserving_record, monkeypatch):
    record, token, entry = preserving_record
    record.checkpoint_preserving_request(token, 123)
    # A restarted process has no receipt and cannot infer refusal from a missing ACK.
    monkeypatch.setattr(record, "identity_is_live", lambda ident: False)
    saved = record.drop_never_stopped(record.read()["token"])
    assert entry in saved["unmapped"] and "123" in saved["stop_sent"]


def test_refusal_removes_only_new_entry_and_survives_sync(preserving_record):
    record, token, entry = preserving_record
    other = {**entry, "pid": 456}
    token["unmapped"].append(other)
    token["stop_sent"] = ["456"]
    receipt = record.checkpoint_preserving_request(token, 123)
    assert record.reconcile_preserving_refusal(token, receipt)
    record.sync(token)
    saved = record.read()["token"]
    assert saved["unmapped"] == [other]
    assert saved["stop_sent"] == ["456"]
    assert "123" not in saved["identities"]
    assert 123 not in saved["unmapped_pids"]


@pytest.mark.parametrize("after_replace", [False, True])
def test_failed_checkpoint_cannot_send_and_preserves_any_published_debt(preserving_record, monkeypatch, after_replace):
    record, token, entry = preserving_record
    real = record._atomic_write

    def fail(path, body):
        if after_replace:
            real(path, body)
        raise OSError("checkpoint publication uncertain")

    monkeypatch.setattr(record, "_atomic_write", fail)
    with pytest.raises(OSError, match="checkpoint publication"):
        record.checkpoint_preserving_request(token, 123)
    if after_replace:
        assert "123" in token["stop_sent"] and entry in record.read()["token"]["unmapped"]
    else:
        assert token["stop_sent"] == [] and record.read() is None


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_actual_bound_socket_refusal_reconciles_record(preserving_record):
    import asyncio
    from gateway.control_socket import GatewayControlServer
    from hermes_cli import update_cmd_posix_pause as pause

    record, token, entry = preserving_record
    received = []

    def refuse(params):
        received.append(params)
        return {"pausing": False, "request_outcome": "identity_mismatch", "pid": 456}

    server = GatewayControlServer(Path(entry["home"]), verb_handlers={
        "pause-preserving-active-if-incarnation": refuse})
    assert await server.start()
    try:
        with pytest.raises(pause.PauseRefused, match="bound gateway identity"):
            await asyncio.to_thread(pause._stop_gateways_preserving, token, [entry])
    finally:
        await server.stop()
    assert received == [{"expected_pid": 123, "expected_start_time": 1}]
    assert record.read()["token"]["unmapped"] == []
    assert token["stop_sent"] == []


@pytest.mark.platforms("posix")
def test_abrupt_checkpoint_owner_exit_keeps_actual_orphan_debt(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    from hermes_cli import update_pause_record as record

    path = tmp_path / "pause.json"
    monkeypatch.setattr(record, "record_path", lambda: path)
    code = '''
import os, sys
from pathlib import Path
from gateway.status import get_process_start_time
from hermes_cli import update_pause_record as r
r.record_path = lambda: Path(sys.argv[1])
pid = os.getpid()
entry = {"pid": pid, "ct": get_process_start_time(pid), "home": sys.argv[2], "argv": ["gateway"]}
token = {"pause_id": "crashed", "platform": "posix", "resume_needed": True,
         "stop_sent": [], "stop_requested": [str(pid)], "unmapped": [entry],
         "identities": {str(pid): r.identity(pid)["ct"]}}
r.checkpoint_preserving_request(token, pid)
os._exit(37)
'''
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    child = subprocess.run([sys.executable, "-c", code, str(path), str(tmp_path)],
                           cwd=Path(__file__).resolve().parents[2], env=env,
                           capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 37, child.stdout + child.stderr
    saved = record.read()
    assert not record.identity_is_live(saved["owner"])
    owed = record.drop_never_stopped(json.loads(json.dumps(saved["token"])))
    assert len(owed["unmapped"]) == 1
    assert owed["stop_sent"] == [str(owed["unmapped"][0]["pid"])]


@pytest.mark.parametrize("failure", ["checkpoint-write", "checkpoint-read", "reconcile-read", "nonexclusive", "unknown-reply"])
def test_later_sync_keeps_memory_and_concurrent_durable_debt(preserving_record, monkeypatch, failure):
    import copy
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause

    record, token, entry = preserving_record
    memory_only = {**entry, "pid": 789}
    disk_only = {**entry, "pid": 456}
    previous = copy.deepcopy(token)
    previous["unmapped"].append(disk_only)
    previous["stop_sent"] = ["456"]
    if failure == "nonexclusive":
        previous["stop_sent"].append("123")
    record.write(previous)
    token["unmapped"].append(memory_only)
    token["stop_sent"] = ["789"]
    real_read = record.read

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(record, "read", real_read)
        raise record.RecordUnknown("transient record read")

    def reply(*args, **kwargs):
        durable = real_read()["token"]
        extra = {**entry, "pid": 654}
        durable["unmapped"].append(extra)
        durable["stop_sent"].append("654")
        record.write(durable)
        if failure == "reconcile-read":
            monkeypatch.setattr(record, "read", fail_once)
        return None if failure == "unknown-reply" else {
            "pausing": False, "request_outcome": "identity_mismatch", "pid": 456}

    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active", reply)
    if failure == "checkpoint-read":
        monkeypatch.setattr(record, "read", fail_once)
    if failure == "checkpoint-write":
        real_write = record._atomic_write

        def refused(*args, **kwargs):
            monkeypatch.setattr(record, "_atomic_write", real_write)
            raise OSError("checkpoint replace refused")

        monkeypatch.setattr(record, "_atomic_write", refused)
    with pytest.raises((pause.PauseRefused, OSError)):
        pause._stop_gateways_preserving(token, [entry])
    record.sync(token)
    saved = real_read()["token"]
    assert memory_only in saved["unmapped"] and disk_only in saved["unmapped"]
    assert {"456", "789"} <= set(saved["stop_sent"])
    if failure not in {"checkpoint-write", "checkpoint-read"}:
        assert "654" in saved["stop_sent"]
    assert record._PRESERVING_REVISION not in saved


def test_refusal_receipt_keeps_memory_debt_added_during_request(preserving_record):
    record, token, entry = preserving_record
    receipt = record.checkpoint_preserving_request(token, 123)
    other = {**entry, "pid": 456}
    token["unmapped"].append(other)
    token["stop_sent"].append("456")
    assert not record.reconcile_preserving_refusal(token, receipt)
    record.sync(token)
    saved = record.read()["token"]
    assert other in saved["unmapped"] and "456" in saved["stop_sent"]


def test_stale_completion_cannot_discharge_new_debt(preserving_record):
    record, token, entry = preserving_record
    record.checkpoint_preserving_request(token, 123)
    newer = record.read()["token"]
    other = {**entry, "pid": 456}
    newer["unmapped"].append(other)
    newer["stop_sent"].append("456")
    record.write(newer)
    token.update(unmapped=[], resume_needed=False)
    record.sync(token)
    assert other in record.read()["token"]["unmapped"]
    assert token["resume_needed"] is True


def test_guarded_sync_allows_verified_completion_without_concurrent_change(preserving_record):
    record, token, _entry = preserving_record
    record.checkpoint_preserving_request(token, 123)
    record.sync(token)
    token.update(unmapped=[], resume_needed=False)
    record.sync(token)
    assert record.read() is None
