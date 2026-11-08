"""A cron target's live send that is neither confirmed nor plainly failed, and what may follow it.

Delivery is AT LEAST ONCE (Eric's instruction for t_034a540c: a duplicate is fine, a lost message
is not, and one uncertain message never holds back the others). Two outcomes of a live send are
neither "delivered" nor "failed, so try the standalone sender now":

* **Still in flight** (G3B-LIVE-TIMEOUT-01). The send began on the gateway loop but did not confirm
  within ``_LIVE_SEND_CONFIRM_TIMEOUT_SECS``; it may yet land, fail, or never finish. It is not
  delivered: the send reports an error, so its queued row goes back to ``pending`` with its content
  and recipient binding and is resent after the ordinary backoff (possibly a duplicate) by any drain,
  in this process or after its death, while later rows are sent meanwhile. The pending send is left
  running, never cancelled, and no standalone send is stacked on it at once: the resend is the retry.
* **Refused until a deadline** (G3B-FLOOD-01). The platform refused the send and said how long to wait
  (``SendResult.retry_after``, raised by the router as ``gateway.delivery.RefusedDeliveryError``, or the
  adapters' ``flood_control:<seconds>`` / the platform's "Retry in N seconds" text, read by
  ``gateway.delivery_ledger``). Nothing sends it to that target sooner: no standalone fallback, and its
  queued row is not claimed until that wait has passed (``delivery_queue.RefusedUntil``), across
  restarts. A refusal that names no readable wait is an ordinary error: no cooldown is guessed.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Set on the job by ``_deliver_result``; read once by the queue consumer (:func:`queue_outcome`).
RETRY_AFTER_KEY = "_delivery_retry_after"


def refusal_wait(refusal: Any) -> Optional[float]:
    """Seconds a refusal asks the sender to wait, or None when it names none: a raised
    ``RefusedDeliveryError`` (or one carrying a failed result), a standalone sender's result dict, or
    the error text of either."""
    from gateway.delivery_ledger import flood_wait_seconds, is_flood_error

    result = getattr(refusal, "result", refusal)
    raw = getattr(refusal, "retry_after", None)
    if raw is None:
        raw = result.get("retry_after") if isinstance(result, dict) else getattr(result, "retry_after", None)
    try:
        wait = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        wait = 0.0
    if wait <= 0:
        text = result.get("error") if isinstance(result, dict) else str(refusal)
        wait = flood_wait_seconds(text, default=0.0) if is_flood_error(text) else 0.0
    return wait if wait > 0 else None


def note_refusal(t: Any, refusal: Any, target_errors: list) -> None:
    """Record a target's refusal that names a wait: no other lane may send to it now
    (:func:`withhold_fallback`), and the queued row waits at least that long (:func:`queue_outcome`)."""
    wait = refusal_wait(refusal)
    if wait is None:
        return
    job = t.job
    job[RETRY_AFTER_KEY] = max(float(job.get(RETRY_AFTER_KEY) or 0.0), wait)
    t.withheld = f"{t.where} refused the send for {wait:g}s; not sent by any lane before then"
    if t.withheld not in target_errors:
        target_errors.append(t.withheld)
    logger.warning("Job '%s': %s", job.get("id"), t.withheld)


def note_in_flight(t: Any, waited: float, target_errors: list) -> tuple[bool, bool, Any]:
    """The live send to *t* began but did not confirm within *waited* seconds: an uncertain send,
    resent later (see module doc). Returns ``_live_send_text``'s ``(adapter_ok, timed_out, message_id)``."""
    t.withheld = (f"live adapter send to {t.where} still in flight after {waited:g}s; outcome unknown, "
                  "resent later (may duplicate)")
    logger.warning("Job '%s': %s", t.job.get("id"), t.withheld)
    target_errors.append(t.withheld)
    return False, True, None


def withhold_fallback(t: Any, target_errors: list, delivery_errors: list) -> bool:
    """True when the live lane left *t* in flight or refused: its errors are the target's outcome and
    the standalone sender is not tried now."""
    if not getattr(t, "withheld", None):
        return False
    delivery_errors.extend(target_errors)
    return True


def queue_outcome(job: dict, error: Optional[str]):
    """The delivery queue's outcome (``delivery_queue.SendOutcome``) for *job*'s send that returned
    *error*: a platform's wait wins over every other disposition, so the row is never claimed sooner."""
    from cron.delivery_queue import PolicyDropped, Refused, RefusedUntil

    disposition = job.pop("_delivery_disposition", None)
    retry_after = job.pop(RETRY_AFTER_KEY, None)
    if error and retry_after:
        return RefusedUntil(error, float(retry_after), held=disposition == "refused")
    if error and disposition == "refused":
        return Refused(error)
    if error and disposition == "policy":
        return PolicyDropped(error)
    return error
