"""G3 cron fan-out through the composed path: ``scheduler.run_one_job`` queues the result, the real
``scheduler.drain_delivery_queue`` -> ``_deliver_result`` sends it to two Slack targets through a
recording standalone sender. One target failing (a returned timeout) is uncertain: the WHOLE result
is resent, so the target that already got it gets a duplicate (accepted, Eric's instruction for
t_034a540c), until every target has it; the job runs once. A target that refuses the whole chat
holds the result (still owed), never drops it.
"""
from __future__ import annotations

import pytest

from cron import delivery_queue, executions, jobs, scheduler


@pytest.fixture
def fanout(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n")
    from gateway import config as gwconfig
    for attr in ("_config_cache", "_CONFIG_CACHE", "_cached_config"):
        if hasattr(gwconfig, attr):
            monkeypatch.setattr(gwconfig, attr, None)
    runs = []

    def run_job(job, **kw):
        runs.append(job["id"])
        return True, "raw", f"report #{len(runs)}", None
    monkeypatch.setattr(scheduler, "run_job", run_job)
    sends = []
    replies = {}

    async def sender(pconfig, chat_id, message, *, thread_id=None, media_files=None,
                     force_document=False, caption=None):
        sends.append((chat_id, message))
        reply = replies.get(chat_id, [])
        error = reply.pop(0) if reply else None
        if error:
            return {"error": error}
        return {"success": True, "platform": "slack", "chat_id": chat_id, "message_id": str(len(sends))}

    import gateway.platform_registry as reg
    from hermes_cli import plugins
    entry = reg.platform_registry.get("slack")
    if entry is None:
        plugins.discover_plugins()
        entry = reg.platform_registry.get("slack")
    if entry is None:
        pytest.skip("slack platform entry not registered in this environment")
    monkeypatch.setattr(entry, "standalone_sender_fn", sender)
    monkeypatch.setattr(plugins, "discover_plugins", lambda *a, **k: None)
    return runs, sends, replies


def _queued_run(deliver):
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver=deliver, name="fanout")
    scheduler.run_one_job(job)
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"
    return job["id"], executions.latest_execution(job["id"])["id"]


def _backoff_elapsed():
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


def test_partial_fanout_failure_resends_to_every_target_until_all_have_it(fanout):
    runs, sends, replies = fanout
    job_id, execution_id = _queued_run("slack:D0AAAAAAA,slack:D0BBBBBBB")
    replies["D0BBBBBBB"] = ["ReadTimeout: read timed out", "ReadTimeout: read timed out"]

    assert scheduler.drain_delivery_queue(None, None) == 1
    assert [chat for chat, _ in sends] == ["D0AAAAAAA", "D0BBBBBBB"]
    row = delivery_queue.get_status(execution_id)
    assert (row["status"], row["attempts"]) == ("pending", 1)
    later_id, later_execution = _queued_run("slack:D0CCCCCCC")
    assert scheduler.drain_delivery_queue(None, None) == 1  # the later result is not held behind it
    assert delivery_queue.get_status(later_execution)["status"] == "delivered"
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1  # second timeout on B
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1  # B finally accepts
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    to_a = [message for chat, message in sends if chat == "D0AAAAAAA"]
    to_b = [message for chat, message in sends if chat == "D0BBBBBBB"]
    assert len(to_a) == 3 and len(set(to_a)) == 1  # A's duplicates are accepted
    assert len(to_b) == 3 and to_b[-1] == to_a[0]  # B got the same bytes
    assert runs.count(job_id) == 1 and runs.count(later_id) == 1
    assert jobs.get_job(job_id)["last_status"] == "ok"


def test_a_whole_chat_refusal_holds_the_result_for_a_later_drain(fanout):
    runs, sends, replies = fanout
    job_id, execution_id = _queued_run("slack:D0DDDDDDD")
    replies["D0DDDDDDD"] = ["Forbidden: bot was blocked by the user"]

    assert scheduler.drain_delivery_queue(None, None) == 1
    row = delivery_queue.get_status(execution_id)
    assert row["status"] == "pending" and row["content"]
    assert "refused; held" in row["error"]
    assert jobs.get_job(job_id)["last_status"] == "delivery_queued"
    assert scheduler.drain_delivery_queue(None, None) == 0  # held, not hammered
    _backoff_elapsed()  # the recipient is restored
    assert scheduler.drain_delivery_queue(None, None) == 1
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert len(sends) == 2 and sends[0] == sends[1] and runs == [job_id]


def test_no_resolvable_target_is_a_held_config_outage_not_a_drop(fanout, tmp_path):
    """``deliver=slack`` with no Slack home channel configured resolves no target: a config outage,
    not success or cancellation. The result is held and goes out once the home channel exists."""
    runs, sends, _replies = fanout
    job_id, execution_id = _queued_run("slack")
    assert scheduler.drain_delivery_queue(None, None) == 1
    row = delivery_queue.get_status(execution_id)
    assert row["status"] == "pending" and row["content"] and "no delivery target resolved" in row["error"]
    assert jobs.get_job(job_id)["last_status"] == "delivery_queued" and sends == []
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "    home_channel:\n      platform: slack\n      chat_id: D0EEEEEEE\n")
    _backoff_elapsed()
    assert scheduler.drain_delivery_queue(None, None) == 1
    assert [chat for chat, _ in sends] == ["D0EEEEEEE"]
    assert delivery_queue.get_status(execution_id)["status"] == "delivered" and runs == [job_id]
