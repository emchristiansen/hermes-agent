"""Identity and recipients of one queued cron send, stable across its resends.

A queued send (``cron.delivery_queue``) is resent until it is known delivered: at least once,
duplicates accepted. Two things must not change between its attempts.

* **Its own identity.** An execution can owe two sends (its result and a crash notice), queued under
  distinct keys (``<eid>``, ``<eid>#result``, ``<eid>#failure-notice``). A consumer that keys a
  durable receipt (Bot Chat's delivery id) must key each send by its own obligation, or the second
  send finds the first one's receipt and is refused as a different payload.
  :func:`obligation_identity` is the execution id for the execution's own slot -- unchanged, so a
  receipt written before this existed still matches its send -- and the send's own queue key
  otherwise.
* **Its recipients.** Before the first uncertain attempt, the exact profile/platform/chat/thread each
  lane part resolved to is stored on the row (``delivery_queue.bind_recipients``), and every resend
  reuses it: a home channel that changes after the first attempt never readdresses an owed message
  (:func:`bound_targets`). A part that has never resolved (no home channel configured yet) is not
  bound, so it resolves when it first can; once resolved it is bound too. Such a part leaves the
  send owed (``unresolved``), never delivered without it. A send kept on its run's ledger row
  (``cron.owed_custody``) and sent directly is bound by the binding kept with it, the same way.
* **Its broadcast audience** (G3B-RECIPIENT-03). A routing token (``all``: every platform with a home
  channel) is expanded once, when the first recipients are bound, and its member parts are stored
  with them (``broadcast``); every resend reuses that membership. A home channel configured, or
  removed, after that neither adds a recipient to nor drops one from the owed send; a later send
  expands under its own, current configuration. A token that expanded to nobody while nothing was
  sent binds nothing and expands again, like any part that never resolved.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def obligation_identity(job: dict) -> Optional[str]:
    """The run id a receipt-keyed consumer hashes for this send of *job* (see module doc)."""
    from cron.delivery_queue import sending_row, split_obligation_key

    execution_id = job.get("execution_id")
    row = sending_row(job)
    key = str(row["execution_id"]) if row else None
    if execution_id and key and key != str(execution_id) and split_obligation_key(key)[0] == str(execution_id):
        return key
    return execution_id


def _broadcast(members: dict) -> dict:
    """The ``broadcast`` entry of a binding: each routing token's member parts (see module doc)."""
    return {"broadcast": members} if members else {}


def bound_targets(job: dict, *, for_failure: bool,
                  unresolved: Optional[list] = None) -> tuple[list[dict], Optional[str]]:
    """``(targets, error)`` for one attempt of *job*'s send. A queued send reuses the recipients its
    row is bound to and binds every newly resolved one before the send; *error* (nothing may be
    sent) when that binding cannot be stored, or the row is bound to another profile. A send that
    is not a queued row resolves under the current configuration, as before. Every requested lane
    part that resolves to no recipient is appended to *unresolved*."""
    from cron.delivery_queue import sending_row
    from cron.scheduler_delivery import _resolve_delivery_targets
    from hermes_constants import get_hermes_home

    row = sending_row(job)
    if row is None:
        return _resolve_delivery_targets(job, for_failure=for_failure, unresolved_parts=unresolved), None
    key = row["execution_id"]
    home = str(get_hermes_home().resolve())
    binding = row.get("binding") or {}
    bound = binding.get("targets") or {}
    members = dict(binding.get("broadcast") or {})
    if bound and binding.get("profile_home") != home:
        # Kept, never readdressed: held for its own profile's drain, and the reason stays visible.
        job["_delivery_disposition"] = "refused"
        return [], (f"recipients of this send are bound to profile {binding.get('profile_home')}; "
                    f"not sent from {home}")
    resolved: dict = {}
    targets = _resolve_delivery_targets(job, for_failure=for_failure, bound=bound, resolved_parts=resolved,
                                        unresolved_parts=unresolved, members=members)
    if resolved:
        updated = {"profile_home": home, "targets": {**resolved, **bound}, **_broadcast(members)}
        try:
            from cron.delivery_queue import bind_recipients

            # A kept send stores it on its ledger row; a queued send on its queue row.
            store = row.get("store_binding") or (lambda binding: bind_recipients(str(key), binding))
            store(updated)
        except Exception as exc:
            # Not sent: a resend could otherwise readdress it. Uncertain, so the queue resends it.
            logger.warning("Cron delivery %s: recipients not stored; not sent yet", key, exc_info=True)
            return [], f"recipients not stored before the send ({type(exc).__name__}: {exc}); resent later"
        row["binding"] = updated
    return targets, None


def recipient_binding(job: dict, *, for_failure: bool) -> Optional[dict]:
    """The binding (see module doc) of *job*'s send under the current configuration, for a send kept
    outside the queue that may be sent directly at once; None when nothing resolves (it resolves
    when it is first queued) or resolution fails."""
    from cron.scheduler_delivery import _resolve_delivery_targets
    from hermes_constants import get_hermes_home

    resolved: dict = {}
    members: dict = {}
    try:
        _resolve_delivery_targets(job, for_failure=for_failure, resolved_parts=resolved, members=members)
        home = str(get_hermes_home().resolve())
    except Exception:
        logger.warning("Cron job %s: recipients not resolved for a kept send; resolved when queued",
                       job.get("id"), exc_info=True)
        return None
    return {"profile_home": home, "targets": resolved, **_broadcast(members)} if resolved else None
