"""Write a queued cron delivery's terminal outcome back onto the run that queued it.

An agent run hands its send to ``cron.delivery_queue`` and books ``last_status =
"delivery_queued"`` / ledger ``delivery_outcome = "queued"``. Once a gateway drain sends,
refuses, suppresses or fences the send ``unknown``, the job record and the execution
ledger must carry the real result (main's inline ``ok``/``delivered`` and
``delivery_failed``/``failed`` + ``last_delivery_error``); otherwise ``hermes cron list``
says "delivery still in progress" forever and refused sends never surface.

The run's outcome is its RESULT's delivery. That is the execution's own queue row, unless the result
had to be queued under its own key because the slot already held another delivery of the execution
(``delivery_queue.obligation_key(execution_id, "result")``, e.g. a crash notice queued before the
result was recovered): then that row decides (:func:`_outcome_row`). A result kept on the run's
ledger row because the queue refused it has no row yet; it is still owed, so the run stays queued.
A crash notice queued beside the result (``#failure-notice``) never settles the run, so neither send
certifies the other's delivery.

Both sides call :func:`settle_queued_delivery`: the drain right after it terminalizes a
row, and the run right after its own bookkeeping (a drain can finish before the run's
``mark_job_run`` lands). Every write is fenced on the execution id, so the call is
idempotent and never rewrites a later run's status.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Queue terminal status -> ledger delivery_outcome. ``unknown`` (left by older builds, whose fence
# dropped an uncertain send instead of resending it) is surfaced as a failure: the user cannot be
# told the result arrived. Current builds return an uncertain send to ``pending`` (not terminal).
_LEDGER_OUTCOME = {
    "delivered": "delivered", "suppressed": "suppressed", "failed": "failed", "unknown": "failed",
}


def _settle_job_record(job_id: str, execution_id: str, delivery_error: Optional[str]) -> bool:
    """Stamp the outcome onto the job only while *execution_id* is still its current run:
    the ledger's latest attempt for the job AND the job's latest recorded completion."""
    from cron.executions import latest_execution
    from cron.jobs import _with_job, save_jobs

    latest = latest_execution(job_id)
    if latest is None or latest.get("id") != execution_id:
        return False

    def apply(jobs, _i, job):
        completions = job.get("canonical_completions") or []
        if not completions or completions[-1] != execution_id:
            return False
        status = job.get("last_status")
        if status == "delivery_queued":
            status = "delivery_failed" if delivery_error else "ok"
        if (status, delivery_error) == (job.get("last_status"), job.get("last_delivery_error")):
            return True
        job["last_status"] = status
        job["last_delivery_error"] = delivery_error
        save_jobs(jobs)
        return True

    return bool(_with_job(job_id, apply, missing=False))


def _execution_of(key: str) -> Optional[str]:
    """The execution whose outcome the queue row *key* can decide: its own slot's, or its result's
    under the result's own key; None for any other send of the execution."""
    from cron.delivery_queue import split_obligation_key

    execution_id, kind = split_obligation_key(key)
    return execution_id if kind in (None, "result") else None


def _outcome_row(execution_id: str) -> Optional[dict]:
    """The queue row of *execution_id*'s result: under the result's own key when it has one. A result
    the run's ledger row still keeps (the queue refused it; a later tick queues it) has no queue row
    yet, but it is owed, never delivered: its state is ``pending``, whatever the execution's own slot
    holds (another send of the run, such as its crash notice, never certifies it). An unreadable
    ledger is not evidence of delivery either: the result is treated as still owed."""
    from cron.delivery_queue import get_status, obligation_key

    row = get_status(obligation_key(str(execution_id), "result"))
    if row is not None:
        return row
    try:
        from cron.executions import get_execution

        kept = "result" in json.loads((get_execution(str(execution_id)) or {}).get("owed_deliveries") or "{}")
    except Exception:
        logger.warning("Execution %s: run ledger unreadable; its result is treated as owed", execution_id,
                       exc_info=True)
        kept = True
    if kept:
        return {"execution_id": str(execution_id), "status": "pending", "error": None}
    return get_status(str(execution_id))


def _terminal(execution_id: str) -> Optional[tuple[str, Optional[str]]]:
    """``(ledger_outcome, delivery_error)`` once the result's queue row is terminal, else None."""
    row = _outcome_row(execution_id)
    if not row or row["status"] not in _LEDGER_OUTCOME:
        return None
    delivery_error = None
    if row["status"] in ("failed", "unknown"):
        delivery_error = str(row.get("error") or f"delivery {row['status']}")
    return _LEDGER_OUTCOME[row["status"]], delivery_error


def settled_outcome(execution_id: str) -> Optional[str]:
    """The ledger outcome a drain already reached for *execution_id* (None while queued)."""
    terminal = _terminal(execution_id)
    return terminal[0] if terminal else None


def settle_queued_delivery(job_id: Optional[str], execution_id: Optional[str]) -> bool:
    """Apply the queue's terminal outcome for *execution_id* (an execution id, or the queue key of one
    of its sends); False while still in flight or for a send that does not decide the run."""
    if not job_id or not execution_id:
        return False
    execution_id = _execution_of(str(execution_id))
    if execution_id is None:
        return False
    terminal = _terminal(execution_id)
    if terminal is None:
        return False
    from cron.executions import settle_delivery_outcome

    settle_delivery_outcome(str(execution_id), terminal[0])
    _settle_job_record(str(job_id), str(execution_id), terminal[1])
    return True


def settle_quietly(job_id: Optional[str], execution_id: Optional[str]) -> None:
    """Bookkeeping failure must not undo a terminal at-most-once send or fail its run."""
    try:
        settle_queued_delivery(job_id, execution_id)
    except Exception:
        logger.warning("Cron delivery %s: outcome write-back failed", execution_id, exc_info=True)


def note_owed_delivery(job_id: Optional[str], execution_id: Optional[str]) -> bool:
    """Surface why a queued send is still owed (resending after an error, or held after a refusal):
    the run stays ``delivery_queued`` -- not delivered, not dropped -- with the queue's reason as
    ``last_delivery_error``, until a drain delivers it and :func:`settle_queued_delivery` clears it."""
    if not job_id or not execution_id:
        return False
    from cron.executions import latest_execution
    from cron.jobs import _with_job, save_jobs

    execution_id = _execution_of(str(execution_id))
    if execution_id is None:
        return False
    row = _outcome_row(execution_id)
    if not row or row["status"] != "pending" or not row.get("error"):
        return False
    latest = latest_execution(str(job_id))
    if latest is None or latest.get("id") != str(execution_id):
        return False

    def apply(jobs, _i, job):
        completions = job.get("canonical_completions") or []
        if not completions or completions[-1] != str(execution_id):
            return False
        if job.get("last_status") != "delivery_queued":
            return False
        if job.get("last_delivery_error") != row["error"]:
            job["last_delivery_error"] = row["error"]
            save_jobs(jobs)
        return True

    return bool(_with_job(str(job_id), apply, missing=False))


def note_owed_quietly(job_id: Optional[str], execution_id: Optional[str]) -> None:
    """A failed status note must not disturb the resend it describes."""
    try:
        note_owed_delivery(job_id, execution_id)
    except Exception:
        logger.warning("Cron delivery %s: owed-status note failed", execution_id, exc_info=True)
