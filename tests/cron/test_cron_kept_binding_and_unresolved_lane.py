"""G3B r9-assessment repairs (t_034a540c/run9051): an owed cron send goes only to the recipients it is
bound to, and never leaves a requested lane unsent while it is booked delivered. At least once,
duplicates accepted (Eric's instruction for t_034a540c); no producing job runs again.

1. G3B-RECIPIENT-02: a crash notice the queue refused is kept on its run's ledger with the recipients
   it resolved, and sent directly at once -- to those recipients, even when the home channel changed
   in between, and dropped from the ledger only once sent there. A kept binding that cannot be read,
   or belongs to another profile, sends nothing: the notice stays kept for a later tick.
2. G3B-FANOUT-UNRESOLVED-01: a fan-out one of whose requested lanes has no recipient yet (a bare
   platform with no home channel) sends the lanes that resolve and stays owed, held for a later
   drain, without holding back later messages. Once the lane resolves, a drain sends it (and resends
   the others to the recipients already bound: duplicates accepted); until then it stays visibly owed.

Composed path: the real job entry, queue, ledger, resolver and drain. Substituted: the job body and the
outgoing Slack transport (the ``fanout`` fixture), and the queue's writes where it refuses them.
"""
from __future__ import annotations

import sqlite3

import pytest

from cron import delivery_queue as q, executions as ex, jobs, scheduler as s

pytest_plugins = ("tests.cron.test_delivery_queue_fanout_at_least_once",)  # the ``fanout`` fixture


def _slack_config(tmp_path, home=None):
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        + (f"    home_channel:\n      platform: slack\n      chat_id: {home}\n" if home else ""))


def _due_now():
    with q._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


def _chats(sends):
    return [chat for chat, _ in sends]


# --- G3B-RECIPIENT-02 ------------------------------------------------------------------------------

def _crash_with_queue_refused(monkeypatch, deliver, after_keep):
    """Run a job whose body raises while the queue refuses writes; *after_keep* runs once its crash
    notice is kept on the ledger, before the notice is sent directly. Returns the job and the
    ledger's kept sends at that moment."""
    runs = []
    job = jobs.create_job(prompt="private report", schedule="every 1h", deliver=deliver, name="crashed")

    def crash(job, **kw):
        runs.append(job["id"])
        raise RuntimeError("private failure detail")

    def refuse(*a, **kw):
        raise sqlite3.OperationalError("queue write refused")
    real_run, real_enqueue, real_keep = s.run_job, q.enqueue, s._keep_owed_delivery
    kept = []

    def keep_then(*a, **kw):
        result = real_keep(*a, **kw)
        kept.extend(ex.owed_deliveries())
        after_keep()
        return result
    monkeypatch.setattr(s, "run_job", crash)
    monkeypatch.setattr(q, "enqueue", refuse)
    monkeypatch.setattr(s, "_keep_owed_delivery", keep_then)
    s.run_one_job(job)
    for owner, name, real in ((s, "run_job", real_run), (q, "enqueue", real_enqueue),
                              (s, "_keep_owed_delivery", real_keep)):
        monkeypatch.setattr(owner, name, real)  # the queue takes writes again
    assert runs == [job["id"]]
    return job, kept


def test_a_kept_crash_notice_sent_directly_goes_to_the_recipient_it_was_kept_with(fanout, tmp_path,
                                                                                 monkeypatch):
    _runs, sends, _replies = fanout
    _slack_config(tmp_path, "D0AAAAAAA")
    job, kept = _crash_with_queue_refused(monkeypatch, "slack",
                                          lambda: _slack_config(tmp_path, "D0BBBBBBB"))
    [(_execution_id, kind, payload)] = kept
    assert kind == "failure-notice" and payload["binding"]["targets"]["slack"]["chat_id"] == "D0AAAAAAA"
    assert _chats(sends) == ["D0AAAAAAA"]  # never the home channel configured after it was kept
    assert ex.owed_deliveries() == []  # sent to its own recipient: dropped from the ledger
    assert ex.latest_execution(job["id"])["delivery_outcome"] == "delivered"
    assert s.requeue_kept_deliveries() == 0 and s.drain_delivery_queue({}, None) == 0


@pytest.mark.parametrize("damage", ["unreadable", "another-profile"])
def test_a_kept_binding_that_cannot_be_applied_sends_nothing_and_stays_kept(fanout, tmp_path, monkeypatch,
                                                                           damage):
    _runs, sends, _replies = fanout
    _slack_config(tmp_path, "D0AAAAAAA")

    def damage_binding():
        [(execution_id, kind, payload)] = ex.owed_deliveries()
        binding = ("not a binding" if damage == "unreadable"
                   else {**payload["binding"], "profile_home": str(tmp_path / "elsewhere")})
        ex.keep_owed_delivery(execution_id, kind, {**payload, "binding": binding})
        _slack_config(tmp_path, "D0BBBBBBB")
    job, _kept = _crash_with_queue_refused(monkeypatch, "slack", damage_binding)
    assert sends == []  # never a guessed recipient
    [(_execution_id, kind, _payload)] = ex.owed_deliveries()
    assert kind == "failure-notice"
    assert ex.latest_execution(job["id"])["delivery_outcome"] == "queued"  # still owed, not delivered
    s.run_one_job(jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0CCCCCCC", name="later"))
    assert s.drain_delivery_queue({}, None) == 1 and _chats(sends) == ["D0CCCCCCC"]  # later ones flow


def test_a_kept_fanout_notice_with_an_unresolved_lane_stays_kept_until_that_lane_is_sent(fanout, tmp_path,
                                                                                         monkeypatch):
    _runs, sends, _replies = fanout
    _slack_config(tmp_path)
    job, _kept = _crash_with_queue_refused(monkeypatch, "slack:D0AAAAAAA,slack", lambda: None)
    assert _chats(sends) == ["D0AAAAAAA"]
    [(_execution_id, kind, _payload)] = ex.owed_deliveries()  # the home lane was not sent: still kept
    assert kind == "failure-notice"
    _slack_config(tmp_path, "D0BBBBBBB")
    assert s.requeue_kept_deliveries() == 1 and s.drain_delivery_queue({}, None) == 1
    assert sorted(_chats(sends)) == ["D0AAAAAAA", "D0AAAAAAA", "D0BBBBBBB"]  # A again: accepted
    assert ex.latest_execution(job["id"])["delivery_outcome"] == "delivered"


# --- G3B-FANOUT-UNRESOLVED-01 ----------------------------------------------------------------------

def test_a_fanout_lane_without_a_recipient_stays_owed_and_is_sent_once_it_resolves(fanout, tmp_path):
    runs, sends, _replies = fanout
    _slack_config(tmp_path)
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="slack:D0AAAAAAA,slack", name="lanes")
    s.run_one_job(job)
    execution_id = ex.latest_execution(job["id"])["id"]
    assert s.drain_delivery_queue({}, None) == 1
    row = q.get_status(execution_id)
    assert _chats(sends) == ["D0AAAAAAA"]
    assert row["status"] == "pending" and "no delivery target resolved for 'slack'" in row["error"]
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"

    later = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0CCCCCCC", name="later")
    s.run_one_job(later)
    assert s.drain_delivery_queue({}, None) == 1  # the held row is not claimed ahead of it
    assert q.get_status(ex.latest_execution(later["id"])["id"])["status"] == "delivered"
    for _ in range(2):  # never resolving: resent each time it is due, and still owed
        _due_now()
        assert s.drain_delivery_queue({}, None) == 1
        assert q.get_status(execution_id)["status"] == "pending"

    _slack_config(tmp_path, "D0BBBBBBB")
    _due_now()
    assert s.drain_delivery_queue({}, None) == 1
    assert _chats(sends)[-2:] == ["D0AAAAAAA", "D0BBBBBBB"]  # the resolved lane kept its recipient
    assert set(_chats(sends)) == {"D0AAAAAAA", "D0BBBBBBB", "D0CCCCCCC"}
    assert q.get_status(execution_id)["status"] == "delivered"
    assert jobs.get_job(job["id"])["last_status"] == "ok"
    assert runs == [job["id"], later["id"]]
