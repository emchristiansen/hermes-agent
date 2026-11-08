"""Run-ledger custody of a cron send the delivery queue refused.

When ``cron.delivery_queue`` cannot be written, the scheduler keeps the exact send -- its text, the
job snapshot it is addressed with and the recipients it resolved to -- on its run's ledger row
(``executions.owed_deliveries``). A later tick queues it (``scheduler.requeue_kept_deliveries``) and
drops it from the row. Until then the send is owed: queued, never delivered
(``cron.delivery_outcome``). No job runs again. A kept send also sent directly at once
(:func:`send_kept_directly`) goes to the recipients it was kept with, as its queued resend would.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def keep_owed_send(kind: str, execution_id: str, queued_job: dict, content: str, *,
                   for_failure: bool) -> Optional[str]:
    """Keep a send the delivery queue refused -- its exact text and the job snapshot it is addressed
    with -- on its run's ledger row, for a later tick to queue (``requeue_kept_deliveries``). None
    once kept, else why not. The snapshot and the recipients it resolves to now
    (``delivery_binding.recipient_binding``) address it later, so neither an edited or removed job
    nor a changed home channel re-addresses or loses it."""
    from cron.delivery_binding import recipient_binding
    from cron.executions import keep_owed_delivery

    payload = {"job": queued_job, "content": content, "for_failure": bool(for_failure),
               "binding": recipient_binding(queued_job, for_failure=for_failure)}
    try:
        if keep_owed_delivery(str(execution_id), kind, payload):
            return None
        return "the run's ledger row no longer exists"
    except Exception as exc:
        logger.error("Execution %s: %s could not be kept on its ledger row", execution_id, kind, exc_info=True)
        return f"{type(exc).__name__}: {exc}"


def clear_owed_send(execution_id: str, kind: str) -> None:
    """Drop a kept send once the queue holds it (or it was sent directly)."""
    from cron.executions import clear_owed_delivery

    try:
        clear_owed_delivery(execution_id, kind)
    except Exception:
        logger.warning("Execution %s: kept %s not cleared; it may be sent again", execution_id, kind,
                       exc_info=True)


def send_kept_directly(kind: str, execution_id: str, job: dict, send: Callable[[], Optional[str]]) -> Optional[str]:
    """Send the kept *kind* of *execution_id* directly at once: *send* (``_deliver_result`` of *job*)
    runs as a queued resend of it would (``delivery_queue.sending``), bound by the binding read back
    from its ledger row, so a home channel changed since it was kept never readdresses it; a lane that
    resolves only now is bound on that row before it is sent. Dropped from the row once sent (None),
    else kept, and *send*'s error is returned -- or why nothing was sent: the kept send or its binding
    cannot be read, and it is never sent to a guessed recipient."""
    from cron.delivery_queue import sending
    from cron.executions import keep_owed_delivery, owed_deliveries

    try:
        payload = next((kept for eid, kept_kind, kept in owed_deliveries()
                        if eid == str(execution_id) and kept_kind == kind), None)
    except Exception as exc:
        logger.error("Execution %s: kept %s not read back; not sent directly", execution_id, kind, exc_info=True)
        return f"kept {kind} not read back ({type(exc).__name__}: {exc}); not sent, still owed"
    if payload is None:
        return f"kept {kind} no longer on its ledger row (queued by a later tick); not sent directly"
    binding = payload.get("binding")
    if binding is not None and not (isinstance(binding, dict) and isinstance(binding.get("targets"), dict)):
        return f"kept {kind}: its recipient binding is unreadable; not sent, still owed"

    def store_binding(updated: dict) -> None:
        if not keep_owed_delivery(str(execution_id), kind, {**payload, "binding": updated}):
            raise RuntimeError("the run's ledger row no longer exists")

    with sending({"execution_id": str(execution_id), "job": job, "binding": binding,
                  "store_binding": store_binding}):
        error = send()
    if error is None:
        clear_owed_send(str(execution_id), kind)
    return error
