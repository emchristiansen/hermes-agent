"""G3 cron result sends that used to bypass the durable delivery queue (owner8288, CRON-BYPASSES8288):
a ``no_agent`` script's result and a crashed run's failure notice. Both now go through the queue under
the run's own execution id, like an agent run's result, and the producing process still sends them at
once (its first attempt at the row it just queued, with the adapters a direct send used). A returned
error (a timeout), a raised exception or a gateway that dies mid-send leaves the notice owed and resent
-- at least once, duplicates accepted (Eric's instruction for t_034a540c) -- a later result is not held
behind it, and the job (the script) is never run again.

Composed path: the real ``scheduler.run_one_job`` books the run, queues the notice in the real
``cron/deliveries.db`` and sends it through ``scheduler.drain_delivery_queue`` -> ``_deliver_result`` to
Slack via a recording standalone sender; later sends are the gateway's housekeeping drain.
"""
from __future__ import annotations

import pytest

from cron import delivery_queue, executions, jobs, scheduler

pytest_plugins = ("tests.cron.test_delivery_queue_fanout_at_least_once",)  # the ``fanout`` fixture


@pytest.fixture
def scripted(fanout, monkeypatch):
    """``fanout`` plus a ``run_job`` that crashes for jobs named ``crash*`` (raised out of run_job)."""
    runs, sends, replies = fanout

    def run_job(job, **kw):
        runs.append(job["id"])
        if job["name"].startswith("crash"):
            raise RuntimeError(f"{job['name']} exploded")
        return True, "raw", f"script output of {job['name']}", None
    monkeypatch.setattr(scheduler, "run_job", run_job)
    return runs, sends, replies


def _no_agent_run(tmp_path, name, chat):
    script = tmp_path / f"{name}.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o755)
    job = jobs.create_job(prompt=None, schedule="every 1h", deliver=f"slack:{chat}", name=name,
                          script=str(script), no_agent=True)
    assert job["no_agent"] is True
    scheduler.run_one_job(job)
    return job["id"], executions.latest_execution(job["id"])["id"]


def _backoff_elapsed():
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


def _to(sends, chat):
    return [message for sent_chat, message in sends if sent_chat == chat]


def test_a_no_agent_result_is_sent_at_once_and_a_returned_timeout_is_resent_without_rerunning_it(
        scripted, tmp_path):
    runs, sends, replies = scripted
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]
    a_job, a_exec = _no_agent_run(tmp_path, "watch-a", "D0AAAAAAA")
    row = delivery_queue.get_status(a_exec)  # the first attempt left with the run, and timed out
    assert (row["status"], row["attempts"]) == ("pending", 1) and "may duplicate" in row["error"]
    assert len(_to(sends, "D0AAAAAAA")) == 1
    assert jobs.get_job(a_job)["last_status"] == "delivery_queued"  # owed, not failed or dropped
    assert executions.get_execution(a_exec)["delivery_outcome"] == "queued"
    b_job, b_exec = _no_agent_run(tmp_path, "watch-b", "D0BBBBBBB")
    # B is not held behind A: it is delivered with its own run, no drain needed.
    assert delivery_queue.get_status(b_exec)["status"] == "delivered" and len(_to(sends, "D0BBBBBBB")) == 1
    assert jobs.get_job(b_job)["last_status"] == "ok"
    assert executions.get_execution(b_exec)["delivery_outcome"] == "delivered"
    assert scheduler.drain_delivery_queue(None, None) == 0  # A waits out its backoff
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1
    assert delivery_queue.get_status(a_exec)["status"] == "delivered"
    assert len(_to(sends, "D0AAAAAAA")) == 2 and len(set(_to(sends, "D0AAAAAAA"))) == 1  # duplicate accepted
    assert "script output of watch-a" in _to(sends, "D0AAAAAAA")[0]
    assert runs.count(a_job) == 1 and runs.count(b_job) == 1  # the script never ran again
    assert jobs.get_job(a_job)["last_status"] == "ok"
    assert executions.get_execution(a_exec)["delivery_outcome"] == "delivered"


def test_a_no_agent_result_survives_a_raised_send_and_a_gateway_dying_mid_send(scripted, tmp_path, monkeypatch):
    runs, sends, _replies = scripted
    real = scheduler._deliver_result
    raised = []

    def explode_once(job, content, **kw):
        if not raised:
            raised.append(1)
            raise ConnectionError("connection reset")
        return real(job, content, **kw)
    monkeypatch.setattr(scheduler, "_deliver_result", explode_once)
    a_job, a_exec = _no_agent_run(tmp_path, "watch-a", "D0AAAAAAA")
    assert raised and delivery_queue.get_status(a_exec)["status"] == "pending"
    assert jobs.get_job(a_job)["last_status"] == "delivery_queued"
    # A gateway claims it and dies before recording anything (restart): it is resent, never lost.
    _backoff_elapsed()
    claimed = delivery_queue.claim_next()
    assert claimed["execution_id"] == a_exec
    delivery_queue._ACTIVE_DELIVERIES.discard(a_exec)
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET owner_process_id='dead-gateway', owner_pid=999999 "
                     "WHERE execution_id=?", (a_exec,))
    assert delivery_queue.recover_abandoned() == 1
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1
    assert delivery_queue.get_status(a_exec)["status"] == "delivered"
    assert len(_to(sends, "D0AAAAAAA")) == 1 and runs.count(a_job) == 1
    assert jobs.get_job(a_job)["last_status"] == "ok"


def test_a_crashed_runs_failure_notice_is_queued_resent_and_alerts_its_incident(scripted):
    """A run that raised out of run_job: its failure notice is queued under its own execution id and
    sent at once; a returned timeout keeps it owed while a later result goes out; once resent, the
    incident is marked alerted by the drain. The crashed job is not run again."""
    from cron.incidents import list_incidents
    runs, sends, replies = scripted
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0AAAAAAA", name="crash-a")
    scheduler.run_one_job(job)
    crash_exec = executions.latest_execution(job["id"])["id"]
    row = delivery_queue.get_status(crash_exec)
    assert row["status"] == "pending" and row["for_failure"] and "crash-a exploded" in row["content"]
    assert row["attempts"] == 1 and len(_to(sends, "D0AAAAAAA")) == 1  # the first attempt went out
    assert executions.get_execution(crash_exec)["delivery_outcome"] == "queued"
    incident = next(i for i in list_incidents() if i["job_id"] == job["id"])
    assert incident["state"] != "alerted"
    later = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0BBBBBBB", name="later")
    scheduler.run_one_job(later)
    later_exec = executions.latest_execution(later["id"])["id"]
    assert scheduler.drain_delivery_queue(None, None) == 1  # the later result is not held behind it
    assert delivery_queue.get_status(later_exec)["status"] == "delivered"
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1
    assert delivery_queue.get_status(crash_exec)["status"] == "delivered"
    assert len(_to(sends, "D0AAAAAAA")) == 2  # the notice, twice: duplicate accepted
    assert next(i for i in list_incidents() if i["job_id"] == job["id"])["state"] == "alerted"
    assert executions.get_execution(crash_exec)["delivery_outcome"] == "delivered"
    assert runs.count(job["id"]) == 1


def test_a_crashed_runs_notice_leaves_with_the_run_where_no_drain_runs(scripted):
    """No gateway drain covers this queue: the notice still leaves with the run, as it did before it
    was queued, and the incident is alerted."""
    from cron.incidents import list_incidents
    runs, sends, _replies = scripted
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0AAAAAAA", name="crash-a")
    scheduler.run_one_job(job)
    crash_exec = executions.latest_execution(job["id"])["id"]
    assert delivery_queue.get_status(crash_exec)["status"] == "delivered"
    assert len(_to(sends, "D0AAAAAAA")) == 1
    assert executions.get_execution(crash_exec)["delivery_outcome"] == "delivered"
    assert next(i for i in list_incidents() if i["job_id"] == job["id"])["state"] == "alerted"
    assert runs.count(job["id"]) == 1
