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
