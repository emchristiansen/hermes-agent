"""A person's message whose turn an owner's end cut short runs again: at least once.

Eric's rule: "A replay is completely fine. I don't give a fuck whether the same message is sent twice.
I just want all messages to be delivered at least once." A turn in flight when its owner stopped (or
died) was settled ``interrupted`` or fenced ``unknown`` and never answered: the person had to resend it.

The person's message is queued again in its own FIFO place (its ``seq``, the same admission, a new claim and
generation), so the next owner runs it as an ordinary turn. Only a turn that reached no tool is queued again, and
never while its claim has a worker execution nobody proved ended. The decision and its durable markers live in the
store (``persistence/sqlite/authority/_redelivery.py``), each written in the transaction that decides it:

- the claim's transcript mark, written by ``admissions.claim``;
- the owed redelivery: a stopping owner's interrupted settlement (``admissions.settle`` with a ``TurnBoundary``
  carrying ``redelivery_notice``, ``gateway.session_results.finish_result``), the failed settlement's fallback fence
  (``admissions.mark_unknown(owe_redelivery=True)``, ``gateway.session_settlement_recovery``) and the next owner's
  boot fence (``admissions.recover``). The boot queues every one it finds again (:func:`redeliver_recovered_messages`),
  so a boot cut short after the fence still runs the turn at the next boot (MR-RECOVERY-17), and until then the marker
  keeps the turn's accepted media held (MR-MEDIA-18, ``admissions.unheld_media``).

This module keeps the gateway's copy for each case.
"""
from __future__ import annotations

import logging

# The durable marker keys, for readers that inspect the ledger (tests, diagnostics).
from persistence.sqlite.authority._redelivery import CLAIM_MARK_PREFIX, REDELIVER_PREFIX  # noqa: F401

logger = logging.getLogger(__name__)

# The next owner's boot queued the lost turn again (the transcript boundary it writes there).
REDELIVERY_NOTICE = ('Hermes restarted before this turn finished. It had not run any tools, so your message '
                     'will run again (you may see it answered twice).')
# A stopping owner owes the redelivery; the next owner's boot runs it. The live warning and the transcript carry the
# same copy, by cause.
RESTART_REDELIVERY_NOTICE = ('Gateway restarting: this turn was interrupted before it ran any tools, so your message '
                             'will run again once Hermes reconnects (you may see it answered twice).')
SHUTDOWN_REDELIVERY_NOTICE = ('Gateway shutting down: this turn was interrupted before it ran any tools, so your '
                              'message will run again once Hermes is back (you may see it answered twice).')


def redelivery_notice(owner_stop_notice):
    """The owed-redelivery copy for the owner-stop cause that ``owner_stop_notice`` names."""
    from gateway.session_settlement_recovery import RESTART_INTERRUPT_NOTICE
    return RESTART_REDELIVERY_NOTICE if owner_stop_notice == RESTART_INTERRUPT_NOTICE else SHUTDOWN_REDELIVERY_NOTICE


def owner_stop_cause(notice) -> bool:
    """True when ``notice`` is an owner-stop interruption's copy (restart or shutdown): the cause that owes a
    redeliverable person's message its redelivery."""
    from gateway.session_settlement_recovery import RESTART_INTERRUPT_NOTICE, SHUTDOWN_INTERRUPT_NOTICE
    return notice in (RESTART_INTERRUPT_NOTICE, SHUTDOWN_INTERRUPT_NOTICE)


def owes_failed_owner_stop(captured) -> bool:
    """A failed settlement's fence keeps a redelivery owed only for this claim's own captured owner-stop
    interruption: never for a completed answer, a user Stop or absent proof (the store then also refuses tool-bearing
    and automation work)."""
    from gateway.session_settlement_recovery import owner_stop_notice
    value = (captured or {}).get('result') or {}
    return bool(value.get('interrupted')) and owner_stop_cause(owner_stop_notice(captured, 'interrupted'))


def redeliver_recovered_messages(persistence, epoch) -> int:
    """Boot, after ``admissions.recover`` fenced the previous owner's turns: queue again every owed redelivery. A lost
    turn's transcript gets ``REDELIVERY_NOTICE`` as its boundary. Returns how many were queued again."""
    return persistence.admissions.redeliver_recovered(epoch=epoch, notice=REDELIVERY_NOTICE)
