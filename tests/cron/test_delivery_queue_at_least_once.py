"""G3 cron result delivery: an uncertain send is resent, never lost, never strands later results,
and resending never re-runs the job that produced it.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once; duplicates are accepted; uncertainty about one message must not hold back the others.

Composed path: the real scheduler (``run_one_job`` with a recording ``run_job``) books each run and
queues its result in the real ``cron/deliveries.db``; the real ``drain`` claims, sends through a
recording transport and writes the outcome back onto the job and the execution ledger. A gateway
"dies" mid-send by leaving its claim behind with a dead owner (as a crash leaves it).
"""
from __future__ import annotations

import time

import pytest

from cron import delivery_queue, executions, jobs, scheduler


@pytest.fixture
def cron_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runs = []

    def run_job(job, **kw):
        runs.append(job["id"])
        return True, "raw", f"result of {job['name']} #{len(runs)}", None
    monkeypatch.setattr(scheduler, "run_job", run_job)
    return runs


def _run(name):
    """One real scheduled run whose result lands in the delivery queue; its execution id."""
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture", name=name)
    scheduler.run_one_job(job)
    execution = executions.latest_execution(job["id"])
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"
    return job["id"], execution["id"]


def _die_mid_send(execution_id=None):
    """A gateway claims the oldest due row, the transport accepts it (or not: unknown), and the
    gateway dies before it records the outcome."""
    claimed = delivery_queue.claim_next()
    assert claimed is not None
    if execution_id is not None:
        assert claimed["execution_id"] == execution_id
    delivery_queue._ACTIVE_DELIVERIES.discard(claimed["execution_id"])
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET owner_process_id='dead-gateway', owner_pid=999999 "
                     "WHERE execution_id=?", (claimed["execution_id"],))
    return claimed


def _backoff_elapsed():
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending' AND not_before IS NOT NULL")


def test_lost_ack_does_not_strand_later_results_and_is_resent_until_delivered(cron_home):
    first_job, first = _run("first")
    sent = []

    def transport(job, content, for_failure):
        sent.append(content)
    # Attempt 1: the gateway sends the first result and dies before recording it (lost ACK).
    claimed = _die_mid_send(first)
    sent.append(claimed["content"])  # the platform got it; nobody knows
    later = [_run(f"later-{n}") for n in range(3)]

    # The next gateway's drain: the uncertain row is back in ``pending`` with its content but backs
    # off, so the three later results go out now; the first is not resent yet.
    assert delivery_queue.drain(transport) == 3
    row = delivery_queue.get_status(first)
    assert (row["status"], row["attempts"]) == ("pending", 1)
    assert row["content"] == claimed["content"]
    for job_id, execution_id in later:
        assert delivery_queue.get_status(execution_id)["status"] == "delivered"
        assert jobs.get_job(job_id)["last_status"] == "ok"
    # Repeated uncertainty: two more claims of the first result die mid-send; it stays retryable.
    for attempt in (2, 3):
        _backoff_elapsed()
        assert delivery_queue.recover_abandoned() == 0
        _die_mid_send(first)
        sent.append(claimed["content"])
        assert delivery_queue.recover_abandoned() == 1
        assert delivery_queue.get_status(first)["attempts"] == attempt
    _backoff_elapsed()
    assert delivery_queue.drain(transport) == 1
    # Delivered at least once -- here four times, duplicates accepted -- and the job ran ONCE.
    assert sent.count(claimed["content"]) == 4
    assert cron_home.count(first_job) == 1
    assert delivery_queue.get_status(first)["status"] == "delivered"
    assert jobs.get_job(first_job)["last_status"] == "ok"
    assert executions.get_execution(first)["delivery_outcome"] == "delivered"


def test_gateway_that_cannot_persist_its_outcome_resends_and_never_reruns_the_job(cron_home, monkeypatch):
    job_id, _execution_id = _run("persist")
    sent = []
    real_finish = delivery_queue._finish

    def disk_full(*args, **kwargs):
        raise OSError("No space left on device")
    monkeypatch.setattr(delivery_queue, "_finish", disk_full)
    with pytest.raises(OSError):
        delivery_queue.drain(lambda job, content, for_failure: sent.append(content))
    monkeypatch.setattr(delivery_queue, "_finish", real_finish)
    assert delivery_queue.recover_abandoned() == 1  # same process, no longer sending: uncertain
    _backoff_elapsed()
    assert delivery_queue.drain(lambda job, content, for_failure: sent.append(content)) == 1
    assert len(sent) == 2 and sent[0] == sent[1]
    assert cron_home == [job_id]
    assert jobs.get_job(job_id)["last_status"] == "ok"


def test_an_interrupted_send_is_uncertain_not_failed(cron_home):
    job_id, execution_id = _run("interrupt")

    def interrupted(job, content, for_failure):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        delivery_queue.drain(interrupted)
    row = delivery_queue.get_status(execution_id)
    assert row["status"] == "delivering" and row["content"]
    assert delivery_queue.recover_abandoned() == 1
    _backoff_elapsed()
    sent = []
    assert delivery_queue.drain(lambda job, content, for_failure: sent.append(content)) == 1
    assert sent and jobs.get_job(job_id)["last_status"] == "ok"


def test_a_returned_timeout_is_resent_and_later_results_go_first(cron_home):
    """A transport that RETURNS an error (a timeout, a 5xx) may still have delivered: the row keeps
    its content, backs off behind later results and is resent until delivered; the run says why it
    is still owed meanwhile, and the job runs once."""
    first_job, first = _run("returned-timeout")
    later_job, later = _run("later")
    sent = []

    def flaky(job, content, for_failure):  # the first result times out on its first three sends
        sent.append(content)
        return "ReadTimeout: read timed out" if sent.count(content) < 4 and job["id"] == first_job else None
    assert delivery_queue.drain(flaky) == 2  # first errs and backs off; later delivered
    row = delivery_queue.get_status(first)
    assert (row["status"], row["attempts"]) == ("pending", 1) and row["content"]
    assert delivery_queue.get_status(later)["status"] == "delivered"
    job = jobs.get_job(first_job)
    assert job["last_status"] == "delivery_queued" and "ReadTimeout" in job["last_delivery_error"]
    for attempt in (2, 3):  # repeated returned errors stay retryable
        _backoff_elapsed()
        assert delivery_queue.drain(flaky) == 1
        assert delivery_queue.get_status(first)["attempts"] == attempt
    _backoff_elapsed()
    assert delivery_queue.drain(flaky) == 1
    assert delivery_queue.get_status(first)["status"] == "delivered"
    assert sent.count(row["content"]) == 4  # duplicates accepted
    assert jobs.get_job(first_job)["last_status"] == "ok"
    assert jobs.get_job(first_job)["last_delivery_error"] is None
    assert cron_home.count(first_job) == 1 and cron_home.count(later_job) == 1


def test_a_raised_ordinary_exception_is_resent(cron_home):
    job_id, execution_id = _run("raised")
    calls = []

    def raises_once(job, content, for_failure):
        calls.append(content)
        if len(calls) == 1:
            raise ConnectionResetError("connection reset by peer")
    assert delivery_queue.drain(raises_once) == 1
    assert delivery_queue.get_status(execution_id)["status"] == "pending"
    _backoff_elapsed()
    assert delivery_queue.drain(raises_once) == 1
    assert len(calls) == 2 and calls[0] == calls[1]
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert cron_home == [job_id]


def test_a_refused_send_is_held_not_dropped_and_resent_once_a_target_accepts(cron_home):
    """Every target refused (dead chat) or none resolved (config outage): still owed. The row is
    held -- content kept, not pruned -- at the longest backoff, and a later drain resends it."""
    job_id, execution_id = _run("refused")
    later_job, later = _run("after-refused")
    refused = delivery_queue.Refused("Forbidden: bot was blocked by the user")
    assert delivery_queue.drain(lambda job, content, for_failure: refused if job["id"] == job_id else None) == 2
    row = delivery_queue.get_status(execution_id)
    assert row["status"] == "pending" and row["content"] and "refused; held" in row["error"]
    assert row["not_before"] - time.time() > delivery_queue.RETRY_BACKOFF_SECONDS[-1] - 60
    assert delivery_queue.get_status(later)["status"] == "delivered"
    assert jobs.get_job(job_id)["last_status"] == "delivery_queued"
    for _ in range(delivery_queue.MAX_TERMINAL_DELIVERIES + 5):  # terminal churn never prunes it
        delivery_queue.enqueue(f"filler-{_}", {"id": "filler"}, "x")
    delivery_queue.drain(lambda job, content, for_failure: None, limit=10_000)
    assert delivery_queue.get_status(execution_id)["content"] == row["content"]
    _backoff_elapsed()  # the recipient came back
    sent = []
    assert delivery_queue.drain(lambda job, content, for_failure: sent.append(content)) == 1
    assert sent == [row["content"]] and delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert jobs.get_job(job_id)["last_status"] == "ok" and cron_home.count(job_id) == 1
    assert cron_home.count(later_job) == 1


def test_only_a_media_policy_drop_is_terminal(cron_home):
    """The text went out and the media policy drops the attachments on every lane: an explicit
    policy disposition, booked failed and surfaced (the policy, not uncertainty, decided it)."""
    job_id, execution_id = _run("policy")
    dropped = delivery_queue.PolicyDropped("1 media attachment(s) dropped by media path policy")
    assert delivery_queue.drain(lambda job, content, for_failure: dropped) == 1
    assert delivery_queue.get_status(execution_id)["status"] == "failed"
    assert jobs.get_job(job_id)["last_status"] == "delivery_failed"


def test_worker_wait_timeout_books_queued_and_the_drain_writes_the_real_outcome(cron_home, monkeypatch):
    """A restart-safe worker whose wait budget runs out while the gateway is mid-send: the send is
    not fenced, the run is booked ``delivery_queued`` (not delivered, not failed), and the
    gateway's own completion is written back onto the run."""
    from cron.scheduler_delivery import _deliver_result
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture", name="worker")
    job["execution_id"] = "exec-worker"
    monkeypatch.setenv("_HERMES_CRON_EXTERNAL_WORKER", "exec-worker")
    monkeypatch.setattr(delivery_queue, "DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS", 0.0)
    real_enqueue = delivery_queue.enqueue

    def enqueue_then_gateway_claims(*args, **kwargs):
        row = real_enqueue(*args, **kwargs)
        assert delivery_queue.claim_next()["execution_id"] == "exec-worker"  # a live gateway is sending
        return row
    monkeypatch.setattr(delivery_queue, "enqueue", enqueue_then_gateway_claims)
    assert _deliver_result(job, "worker result", adapters=None) is None
    assert job["last_delivery_queued"] == {"canonical": {"status": "delivering", "execution_id": "exec-worker"}}
    assert delivery_queue.get_status("exec-worker")["status"] == "delivering"
    assert delivery_queue._finish("exec-worker", error=None)
    assert delivery_queue.get_status("exec-worker")["status"] == "delivered"


def test_a_restarted_gateway_process_resends_the_dead_ones_claim(cron_home, monkeypatch):
    job_id, execution_id = _run("restart")
    _die_mid_send(execution_id)
    monkeypatch.setattr(delivery_queue, "_PROCESS_ID", "next-gateway-process")
    monkeypatch.setattr(delivery_queue, "RETRY_BACKOFF_SECONDS", (0.0,))
    sent = []
    assert delivery_queue.drain(lambda job, content, for_failure: sent.append(content)) == 1
    assert len(sent) == 1 and cron_home == [job_id]
    assert executions.get_execution(execution_id)["delivery_outcome"] == "delivered"


def test_a_claim_left_by_the_previous_build_is_resent_after_upgrade(cron_home, monkeypatch):
    """Upgrade path: the previous build's queue (no ``attempts``/``not_before`` columns) holds a
    ``delivering`` row whose gateway died. The new build migrates the table on first open and
    resends the row instead of fencing it ``unknown``; the job is not run again."""
    import sqlite3

    job_id, execution_id = _run("upgraded")
    path = delivery_queue.queue_path()
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM deliveries WHERE execution_id=?", (execution_id,)).fetchone())
        conn.execute("DROP TABLE deliveries")
        conn.execute(
            """CREATE TABLE deliveries (
                 execution_id TEXT PRIMARY KEY,
                 job_json TEXT NOT NULL,
                 content TEXT NOT NULL,
                 for_failure INTEGER NOT NULL DEFAULT 0,
                 status TEXT NOT NULL CHECK(status IN
                   ('pending','delivering','delivered','failed','unknown','suppressed')),
                 owner_process_id TEXT,
                 owner_pid INTEGER,
                 owner_started_at INTEGER,
                 created_at TEXT NOT NULL,
                 finished_at TEXT,
                 error TEXT
               )"""
        )
        conn.execute(
            "INSERT INTO deliveries (execution_id, job_json, content, for_failure, status, "
            "owner_process_id, owner_pid, owner_started_at, created_at) "
            "VALUES (?, ?, ?, ?, 'delivering', 'previous-build-gateway', 999999, 1, ?)",
            (execution_id, row["job_json"], row["content"], row["for_failure"], row["created_at"]),
        )
    monkeypatch.setattr(delivery_queue, "RETRY_BACKOFF_SECONDS", (0.0,))
    sent = []
    assert delivery_queue.drain(lambda job, content, for_failure: sent.append(content)) == 1
    assert sent == [row["content"]]
    assert cron_home == [job_id]
    status = delivery_queue.get_status(execution_id)
    assert (status["status"], status["attempts"]) == ("delivered", 1)
    assert jobs.get_job(job_id)["last_status"] == "ok"
