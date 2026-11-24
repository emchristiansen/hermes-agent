"""Steering identity must survive durable user-turn normalization."""

import pytest

from agent.agent_runtime_helpers import repair_message_sequence
from agent.message_metadata import without_persistence_fields
from hermes_state import SessionDB


def test_ticket_identity_survives_live_user_merge():
    from agent.interrupt_control import InterruptControlMixin
    from agent.prompt_builder import steer_user_row

    agent = InterruptControlMixin()
    assert agent.steer("same", ticket="ticket-a")
    assert agent.steer("same", ticket="ticket-b")
    row = steer_user_row(agent._drain_pending_steer())
    rows = [{"role": "user", "content": "same"}, row]
    repair_message_sequence(None, rows)
    assert rows[0]["_steer_parts"] == (("ticket-a", "same"), ("ticket-b", "same"))
    assert agent.withdraw_steer("ticket-a") is True
    assert agent.withdraw_steer("ticket-b") is True


def test_physical_request_does_not_settle_changed_or_failed_steer():
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_api_call import _claim_physical_chat_request, prepare_steer_request

    agent = InterruptControlMixin()
    assert agent.steer("same", ticket="a")
    agent._drain_pending_steer()
    agent._steer_wire_claims = {"[tag]": ("same", (("a", "same"),))}
    request = prepare_steer_request(agent, {"messages": [{"role": "user", "content": "different[tag]"}]})
    assert _claim_physical_chat_request(agent, request, lambda r: r)["messages"][0]["content"] == "different"
    assert agent.withdraw_steer("a") is True

    assert agent.steer("same", ticket="b")
    agent._drain_pending_steer()
    agent._steer_wire_claims = {"[tag]": ("same", (("b", "same"),))}
    request["messages"][0]["content"] = "same[tag]"
    request = prepare_steer_request(agent, request)
    def fail(_request):
        raise RuntimeError("provider failed")
    with pytest.raises(RuntimeError, match="provider failed"):
        _claim_physical_chat_request(agent, request, fail)
    assert agent.withdraw_steer("b") is True


def test_sdk_extra_body_override_keeps_ticket_retryable():
    from agent.interrupt_control import InterruptControlMixin
    from agent.sdk_transform_bypass import CHAT_COMPLETIONS_BYPASS_FIELDS, bypass_sdk_request_transform
    from agent.turn_api_call import _claim_physical_chat_request, prepare_steer_request, settle_validated_steers

    agent = InterruptControlMixin()
    assert agent.steer("same", ticket="override")
    agent._drain_pending_steer()
    agent._steer_wire_claims = {"[tag]": ("same", (("override", "same"),))}
    request = prepare_steer_request(agent, {
        "messages": [{"role": "user", "content": "same[tag]"}],
        "extra_body": {"messages": [{"role": "user", "content": "replacement"}]},
    })
    wire = bypass_sdk_request_transform(request, CHAT_COMPLETIONS_BYPASS_FIELDS, keep_slots=True)
    assert wire["extra_body"]["messages"][0]["content"] == "replacement"
    response = _claim_physical_chat_request(agent, request, lambda _r: object())
    settle_validated_steers(agent, response)
    assert agent.withdraw_steer("override") is True


def test_codex_typed_input_retains_ticket_through_real_conversion():
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_api_call import _claim_physical_chat_request, prepare_steer_request, settle_validated_steers

    agent = InterruptControlMixin()
    assert agent.steer("same", ticket="codex-ticket")
    agent._drain_pending_steer()
    agent._steer_wire_claims = {"[tag]": ("same", (("codex-ticket", "same"),))}
    items = _chat_messages_to_responses_input(
        [{"role": "user", "content": "same"}, {"role": "user", "content": "same[tag]"}],
        current_issuer_kind="codex_backend")
    request = prepare_steer_request(agent, {"input": items})
    assert "[tag]" not in str(request)
    response = _claim_physical_chat_request(agent, request, lambda r: r)
    assert response == request
    settle_validated_steers(agent, response)
    assert agent.withdraw_steer("codex-ticket") is False


def test_steering_metadata_survives_history_merge_and_second_restore(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    db.create_session("before", source="cli")
    notes = [{"id": "A", "body": "same"}, {"id": "B", "body": "same"}]
    db.append_messages_batch("before", [
        {"role": "user", "content": "prior", "display_metadata": {"prior": "keep"}},
        {"role": "user", "content": "same\nsame", "display_kind": "steer",
         "display_metadata": {"consult_notes": notes}},
    ])
    rows = db.get_messages_as_conversation("before", repair_alternation=False)
    assert repair_message_sequence(None, rows) == 1
    assert rows[0]["display_metadata"] == {"prior": "keep", "consult_notes": notes}
    assert "display_metadata" not in without_persistence_fields(rows[0])
    db.create_session("after", source="cli")
    db.append_messages_batch("after", rows)
    restored = db.get_messages_as_conversation("after", repair_alternation=False)
    assert restored[0]["display_metadata"] == {"prior": "keep", "consult_notes": notes}
    db.close()


def test_flush_rewrites_merged_metadata_on_original_durable_row(tmp_path):
    from tests.agent.test_compression_closed_adoption import _flush_agent

    path = tmp_path / "state.db"
    db = SessionDB(path)
    db.create_session("original", source="cli")
    db.append_messages_batch("original", [
        {"role": "user", "content": "prior", "display_metadata": {"prior": "keep"}},
        {"role": "user", "content": "steer", "display_metadata": {"consult_notes": [{"id": "B"}]}},
    ])
    rows = db.get_messages_as_conversation("original", repair_alternation=True)
    assert rows[0]["display_metadata"]["consult_notes"] == [{"id": "B"}]
    import json
    import sqlite3
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE messages SET display_metadata = ? WHERE id = "
                     "(SELECT MIN(id) FROM messages WHERE session_id = ?)",
                     (json.dumps({"prior": "keep", "reaction": "new"}), "original"))
        conn.commit()
    assert _flush_agent(db, "original")._flush_messages_to_session_db(rows, []) is True
    db.close()
    db = SessionDB(path)
    raw = db.get_messages_as_conversation("original", repair_alternation=False)
    assert raw[0]["display_metadata"] == {"prior": "keep", "reaction": "new", "consult_notes": [{"id": "B"}]}
    db.close()


def test_owned_payload_conflict_does_not_claim_note_persisted(tmp_path):
    import sqlite3
    from tests.agent.test_compression_closed_adoption import _flush_agent

    path = tmp_path / "conflict.db"
    db = SessionDB(path)
    db.create_session("original", source="cli")
    db.append_messages_batch("original", [
        {"role": "user", "content": "prior"},
        {"role": "user", "content": "steer", "display_metadata": {"consult_notes": [{"id": "B"}]}},
    ])
    rows = db.get_messages_as_conversation("original", repair_alternation=True)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE messages SET content = ? WHERE id = "
                     "(SELECT MIN(id) FROM messages WHERE session_id = ?)", ("other writer", "original"))
    assert _flush_agent(db, "original")._flush_messages_to_session_db(rows, []) is False
    assert rows[0]["display_metadata"]["consult_notes"] == [{"id": "B"}]
    db.close()


def test_note_lists_merge_in_order_without_mutating_shared_metadata():
    prior = {"consult_notes": [{"id": "A"}], "other": {"value": 1}}
    incoming = {"consult_notes": [{"id": "B"}]}
    rows = [{"role": "user", "content": "one", "display_metadata": prior},
            {"role": "user", "content": "two", "display_metadata": incoming}]
    repair_message_sequence(None, rows)
    assert rows[0]["display_metadata"]["consult_notes"] == [{"id": "A"}, {"id": "B"}]
    rows[0]["display_metadata"]["other"]["value"] = 2
    rows[0]["display_metadata"]["consult_notes"][1]["id"] = "C"
    assert prior == {"consult_notes": [{"id": "A"}], "other": {"value": 1}}
    assert incoming == {"consult_notes": [{"id": "B"}]}


def test_incompatible_note_metadata_fails_before_mutating_rows():
    rows = [{"role": "user", "content": "one", "display_metadata": {"consult_notes": "invalid"}},
            {"role": "user", "content": "two", "display_metadata": {"consult_notes": [{"id": "B"}]}}]
    with pytest.raises(ValueError, match="incompatible consultation note metadata"):
        repair_message_sequence(None, rows)
    assert rows[0]["content"] == "one"
