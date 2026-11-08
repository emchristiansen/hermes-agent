"""G3B r7-assessment repairs (t_b06c05d0/run8753): one queued cron send keeps its own identity, its own
settlement and its own recipients across every resend. At least once, duplicates accepted (Eric's
instruction for t_034a540c); no producing job runs again.

1. G3B-COLLISION-02: an execution's result and crash notice, queued under distinct keys, are admitted
   to Bot Chat under distinct delivery ids and each settles from its own receipt (both arrival
   orders; content and/or category differing). The execution's own slot keeps the delivery id it
   always had, so an existing receipt still matches it, and a genuinely different payload under one
   id is still refused -- without holding back a later message.
2. G3B-COLLISION-03: a result kept only on the run's ledger (the queue refused it) is owed: a crash
   notice delivered before or after never certifies it; once the queue takes writes again, its own
   send settles it.
3. G3B-RECIPIENT-01: a resend goes to the recipient the first attempt resolved, even after the home
   channel changes; a send kept on the ledger keeps the recipient it resolved when kept.

Composed path: the real job entry, queue, ledger, resolver, drain, Bot Chat identity builder, mailbox
write/read and mismatch guard. Substituted: the job body, the outgoing Slack transport and Bot Chat's
owner discovery/authority RPC (which writes the real mailbox receipt).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from cron import delivery_queue as q, executions as ex, jobs, scheduler as s
from tests.cron.test_cron_owed_custody_races import _dead_worker_fire, _recover_original_result

pytest_plugins = ("tests.cron.test_delivery_queue_fanout_at_least_once",)  # the ``fanout`` fixture


def _due_now():
    with q._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


# --- G3B-COLLISION-02 ------------------------------------------------------------------------------

@pytest.fixture
def bot_chat(tmp_path, monkeypatch):
    from tests.cron.test_cron_live_bot_delivery import _owner
    from tools import bot_live_delivery as mailbox

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **kw: True)
    admitted = []

    def authority(home, params):
        record = dict(status="settled", delivery_id=params["id"], profile_home=str(home.resolve()),
                      session_id="local-bot", message=params["message"], admission_id="adm-" + params["id"][:8],
                      reply="accepted", error="", reason="",
                      notification_category=params.get("notification_category", "result"))
        with mailbox._locked(home) as root:
            mailbox._write(root / f"{params['id']}.json", record)
        admitted.append(record)
        return dict(record)

    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: _owner(home))
    return admitted


def _legacy_delivery_id(job_id, execution_id):
    """The Bot Chat delivery id every build before this repair minted for an own-profile send."""
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home().resolve())
    return hashlib.sha256(json.dumps([home, job_id, str(execution_id), home], ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _bot_job_and_execution(name="review"):
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="bot-chat", name=name)
    execution_id = ex.create_execution(job["id"], source="test")["id"]
    return job, execution_id, {**job, "execution_id": execution_id}


def _later_message():
    later = jobs.create_job(prompt="later", schedule="every 1h", deliver="bot-chat", name="later")
    q.enqueue("later-eid", {**later, "execution_id": "later-eid"}, "LATER B")


@pytest.mark.parametrize("first_kind", ["result", "failure-notice"])
@pytest.mark.parametrize("shape", ["different-content-and-category", "same-content-different-category",
                                   "different-content-same-category"])
def test_both_sends_of_one_execution_are_admitted_and_settle_from_their_own_receipts(bot_chat, first_kind,
                                                                                    shape):
    admitted = bot_chat
    job, execution_id, snapshot = _bot_job_and_execution()
    second_kind = "failure-notice" if first_kind == "result" else "result"

    def text(kind):
        return "IDENTICAL CONTENT" if shape == "same-content-different-category" else "ORIGINAL " + kind

    def for_failure(kind):
        return True if shape == "different-content-same-category" else kind == "failure-notice"

    first_key, _ = s._enqueue_obligation(first_kind, execution_id, dict(snapshot), text(first_kind),
                                         for_failure=for_failure(first_kind))
    assert s.drain_delivery_queue({}, None) == 1
    assert q.get_status(first_key)["status"] == "delivered"
    second_key, _ = s._enqueue_obligation(second_kind, execution_id, dict(snapshot), text(second_kind),
                                          for_failure=for_failure(second_kind))
    assert second_key == f"{execution_id}#{second_kind}"
    _later_message()
    for _ in range(3):
        _due_now()
        s.drain_delivery_queue({}, None)

    assert q.get_status("later-eid")["status"] == "delivered"
    assert q.get_status(second_key)["status"] == "delivered"
    assert len(admitted) == 3, "both sends of the execution and the later message are admitted"
    first, second, _later = admitted
    # The execution's own slot keeps the id older builds minted; the other send has its own.
    assert first["delivery_id"] == _legacy_delivery_id(job["id"], execution_id)
    assert second["delivery_id"] != first["delivery_id"]
    assert [r["notification_category"] for r in (first, second)] == [
        "diagnostic" if for_failure(kind) else "result" for kind in (first_kind, second_kind)]
    assert text(second_kind) in second["message"] and text(first_kind) in first["message"]


def test_an_existing_receipt_of_the_executions_own_slot_still_settles_its_send(bot_chat):
    """A receipt written under the id older builds minted is this send's own: honoured, not re-admitted."""
    from cron.scheduler_delivery import bot_chat_message
    from hermes_constants import get_hermes_home
    from tools import bot_live_delivery as mailbox

    admitted = bot_chat
    job, execution_id, snapshot = _bot_job_and_execution()
    mailbox.authority_delivery(get_hermes_home().resolve(), {
        "id": _legacy_delivery_id(job["id"], execution_id),
        "message": bot_chat_message(snapshot, "ORIGINAL result")})
    admitted.clear()
    key, _ = s._enqueue_obligation("result", execution_id, dict(snapshot), "ORIGINAL result", for_failure=False)
    assert key == execution_id
    assert s.drain_delivery_queue({}, None) == 1
    assert q.get_status(key)["status"] == "delivered"
    assert admitted == []


def test_a_genuinely_different_payload_under_one_id_is_still_refused_and_strands_nothing(bot_chat):
    from hermes_constants import get_hermes_home
    from tools import bot_live_delivery as mailbox

    admitted = bot_chat
    job, execution_id, snapshot = _bot_job_and_execution()
    mailbox.authority_delivery(get_hermes_home().resolve(), {
        "id": _legacy_delivery_id(job["id"], execution_id), "message": "SOMETHING ELSE ENTIRELY"})
    admitted.clear()
    s._enqueue_obligation("result", execution_id, dict(snapshot), "ORIGINAL result", for_failure=False)
    _later_message()
    for _ in range(2):
        _due_now()
        s.drain_delivery_queue({}, None)
    row = q.get_status(execution_id)
    assert row["status"] == "pending" and "different payload" in row["error"] and row["content"]
    assert q.get_status("later-eid")["status"] == "delivered"
    assert [r["message"].endswith("LATER B") for r in admitted] == [True]


# --- G3B-COLLISION-03 ------------------------------------------------------------------------------

@pytest.mark.parametrize("notice_state", ["delivered", "pending"])
def test_a_ledger_kept_result_stays_owed_until_its_own_send_settles_it(fanout, monkeypatch, notice_state):
    from cron.scheduler_worker_failure import record_unknown_worker_outcome

    runs, sends, replies = fanout
    job, claimed, execution_id = _dead_worker_fire("kept-original", "D0AAAAAAA")
    if notice_state == "pending":
        replies["D0AAAAAAA"] = ["ReadTimeout"]
    assert record_unknown_worker_outcome(claimed, adapters={}, loop=None)
    real = q.enqueue

    def refuse(*a, **kw):
        raise sqlite3.OperationalError("queue write refused")
    monkeypatch.setattr(q, "enqueue", refuse)
    _recover_original_result(monkeypatch, job, execution_id, "ORIGINAL KEPT RESULT")
    assert [kind for _, kind, _ in ex.owed_deliveries()] == ["result"]
    monkeypatch.setattr(q, "enqueue", real)
    if notice_state == "pending":
        _due_now()
        assert s.drain_delivery_queue({}, None) == 1  # the notice arrives while the result is kept
    assert q.get_status(execution_id)["status"] == "delivered"  # the notice
    assert not any("ORIGINAL KEPT RESULT" in message for _, message in sends)
    assert ex.get_execution(execution_id)["delivery_outcome"] == "queued"
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"

    # The queue takes writes again: the kept result is queued beside the notice and its own send settles it.
    assert s.requeue_kept_deliveries() == 1
    assert ex.owed_deliveries() == []
    assert ex.get_execution(execution_id)["delivery_outcome"] == "queued"
    _due_now()
    assert s.drain_delivery_queue({}, None) == 1
    assert [chat for chat, message in sends if "ORIGINAL KEPT RESULT" in message] == ["D0AAAAAAA"]
    assert q.get_status(f"{execution_id}#result")["status"] == "delivered"
    assert ex.get_execution(execution_id)["delivery_outcome"] == "delivered"
    assert jobs.get_job(job["id"])["last_status"] == "ok"
    assert runs == []


# --- G3B-RECIPIENT-01 ------------------------------------------------------------------------------

def _home_channel(tmp_path, chat):
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "    home_channel:\n      platform: slack\n      chat_id: " + chat + "\n")


def test_a_resend_keeps_the_recipient_its_first_attempt_resolved(fanout, tmp_path):
    runs, sends, replies = fanout
    _home_channel(tmp_path, "D0AAAAAAA")
    job = jobs.create_job(prompt="private report", schedule="every 1h", deliver="slack", name="audience")
    s.run_one_job(job)
    execution_id = ex.latest_execution(job["id"])["id"]
    replies["D0AAAAAAA"] = ["ReadTimeout", "ReadTimeout"]
    assert s.drain_delivery_queue({}, None) == 1
    with q._transaction() as conn:
        bound = json.loads(conn.execute(
            "SELECT binding_json FROM deliveries WHERE execution_id=?", (execution_id,)).fetchone()[0])
    assert bound["targets"]["slack"]["chat_id"] == "D0AAAAAAA"
    _home_channel(tmp_path, "D0BBBBBBB")  # the default changes; the owed report is not readdressed
    for _ in range(2):  # another timeout (still owed, still bound), then delivered
        _due_now()
        assert s.drain_delivery_queue({}, None) == 1
    assert [chat for chat, _ in sends] == ["D0AAAAAAA"] * 3
    assert q.get_status(execution_id)["status"] == "delivered"
    assert jobs.get_job(job["id"])["last_status"] == "ok"
    assert runs == [job["id"]]


def test_an_unstorable_binding_sends_nothing_and_the_send_stays_owed(fanout, tmp_path, monkeypatch):
    runs, sends, _replies = fanout
    _home_channel(tmp_path, "D0AAAAAAA")
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="slack", name="audience")
    s.run_one_job(job)
    execution_id = ex.latest_execution(job["id"])["id"]
    real = q.bind_recipients

    def refuse(*a, **kw):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(q, "bind_recipients", refuse)
    assert s.drain_delivery_queue({}, None) == 1
    row = q.get_status(execution_id)
    assert sends == [] and row["status"] == "pending" and "recipients not stored" in row["error"]
    monkeypatch.setattr(q, "bind_recipients", real)
    _due_now()
    assert s.drain_delivery_queue({}, None) == 1
    assert [chat for chat, _ in sends] == ["D0AAAAAAA"] and runs == [job["id"]]


def test_a_ledger_kept_send_keeps_the_recipient_it_resolved_when_kept(fanout, tmp_path, monkeypatch):
    runs, sends, _replies = fanout
    _home_channel(tmp_path, "D0AAAAAAA")
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="slack", name="audience")
    real = q.enqueue

    def refuse(*a, **kw):
        raise sqlite3.OperationalError("queue write refused")
    monkeypatch.setattr(q, "enqueue", refuse)
    s.run_one_job(job)
    [(execution_id, kind, payload)] = ex.owed_deliveries()
    assert kind == "result" and payload["binding"]["targets"]["slack"]["chat_id"] == "D0AAAAAAA"
    _home_channel(tmp_path, "D0BBBBBBB")
    monkeypatch.setattr(q, "enqueue", real)
    assert s.requeue_kept_deliveries() == 1
    assert s.drain_delivery_queue({}, None) == 1
    assert [chat for chat, _ in sends] == ["D0AAAAAAA"]
    assert q.get_status(execution_id)["status"] == "delivered" and runs == [job["id"]]


def test_a_kept_result_sent_by_a_drain_before_its_ledger_entry_cleared_still_settles(fanout, tmp_path,
                                                                                     monkeypatch):
    runs, sends, _replies = fanout
    _home_channel(tmp_path, "D0AAAAAAA")
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="slack", name="window")
    real_enqueue, real_clear = q.enqueue, s._clear_owed_delivery

    def refuse(*a, **kw):
        raise sqlite3.OperationalError("queue write refused")
    monkeypatch.setattr(q, "enqueue", refuse)
    s.run_one_job(job)
    [(execution_id, _kind, _payload)] = ex.owed_deliveries()
    monkeypatch.setattr(q, "enqueue", real_enqueue)

    def drain_then_clear(eid, kind):
        assert s.drain_delivery_queue({}, None) == 1  # another process's drain wins the window
        assert ex.get_execution(eid)["delivery_outcome"] == "queued"  # it still read as kept
        real_clear(eid, kind)
    monkeypatch.setattr(s, "_clear_owed_delivery", drain_then_clear)
    assert s.requeue_kept_deliveries() == 1
    assert [chat for chat, _ in sends] == ["D0AAAAAAA"] and runs == [job["id"]]
    assert ex.get_execution(execution_id)["delivery_outcome"] == "delivered"
    assert jobs.get_job(job["id"])["last_status"] == "ok"
