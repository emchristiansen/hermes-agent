"""An ``unknown`` turn nobody is waiting on settles as interrupted (#134889 GW-10, #139532).

A turn lost across an owner restart is fenced ``unknown`` and pauses its session's FIFO, because
only the person who sent it knows whether to resend it. An automation delivery has no such person:
a cron run (``CRON_PRINCIPAL_ID``), a process completion or heartbeat (``automation:<route>``,
``local_automation_v1``, a native envelope's ``automation`` block) or a webhook delivery
(``webhook_delivery``) or a Kanban card attempt (``kanban_card_v1``, set by the dispatcher). Pausing on it stalls every message queued behind it until an operator
notices (a Bot Chat sat ten hours behind one).

Such a row settles through the same fenced resolution a person's Discard uses
(``resolve_unknown_session_input``): terminal ``interrupted``, with a Hermes transcript notice
committed in the same transaction. No second recovery store.

What happens to its content depends on what the input is (``redelivers_message``):

* A message (a process completion, heartbeat, route wake, Bot Chat delivery, webhook event): it is
  delivered AT LEAST ONCE. Before the lost row settles, a copy is queued at the FIFO tail
  (``readmit_lost_message``): same principal, target, lineage and payload bytes, under a request id
  built from the producer identity (``<root>|recovered:<lost admission>``; the root is the identity,
  or its digest when long, ``build_recovered_request_id``), so the source occurrence stays linked,
  every consumer can check the copy against its unchanged descriptor (``request_derives_from``) and
  a repeated recovery of the same lost row adds nothing. Inputs queued behind the lost
  row run first; the copy may duplicate a message the agent partly handled, which is accepted. A
  copy that is lost again is recovered again, the same way.
* A Bot Chat delivery ``bot:<key>`` (``correlated_bot_delivery``): its sender holds a receipt, so
  Bot Chat recovers it (``gateway.session_bot.recover_lost_delivery``, from the owner loop, BEFORE the
  row settles) and G34 maps the typed disposition: a bound retry or the original's selected answer
  settles the row with no copy; only a well-formed ``NotEligible`` (or a build without that
  recovery) falls back to the copy above (delivered at least once; its reply has no receipt route).
  Anything else keeps the row ``unknown`` -- never guessed. For the authority's claim that steps past
  its deferrals, a failed recovery closes the lost turn's transcript (so no later input merges into
  it) and is deferred on the authority's backoff while the session's later inputs move; otherwise a
  storage fault is retried in place, holding the session. Boot and the owner's stop leave the row
  ``unknown`` for a drain.
* A scheduler-owned execution (a cron run, ``CRON_PRINCIPAL_ID``; a Kanban card attempt): never
  re-run here. The cron scheduler owns its execution and result delivery (``cron.delivery_queue``);
  a card attempt carries ``OWNER_RESTART`` below.

A Kanban card attempt lost because its owner itself ended (this owner already stopping or restarting
when it fenced the lost worker, or a predecessor that left the turn in flight) carries that cause
durably: ``OWNER_RESTART``, committed in the same transaction as its ``unknown`` fence. Its terminal
settlement first publishes the cause as the run's result (``publish_owed_restart``), so the
dispatcher requeues the card without counting a failure. The states are:

* ``unknown``/``OWNER_RESTART``: owed. The receipt reads as in flight. Boot tries once; the drain
  retries a storage failure in place while its owner serves. An ending owner leaves it to the next
  boot.
* the result is recorded, or provably moot (a stale run or claim, a result the interpreter already
  recorded, no board for the attempt): it settles ``terminal``/``interrupted``. That write replaces
  the cause, and a repeat publication finds the result and records nothing.

A turn lost under a live, continuing owner never carries the cause, so it keeps its crash booking.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import enum
import re
import sqlite3
from collections.abc import Mapping
from typing import Any, Optional

from hermes_state_keys import CRON_PRINCIPAL_ID, admission_fingerprint

logger = logging.getLogger(__name__)


def is_unattended(row) -> bool:
    """True for an admission no person submitted (so nobody can be asked to resend it)."""
    principal = row.get('principal_id') or ''
    if principal == CRON_PRINCIPAL_ID or principal.startswith('automation:'):
        return True
    payload = row.get('payload') or {}
    native = payload.get('native_text_v1') or {}
    # A webhook delivery: the provider already got its 202 and nobody can be asked to resend it.
    # A Kanban card attempt (#134889 KB-8): the dispatcher's marker, committed only by
    # ``SessionAuthority.submit(_kanban_card=...)``; a card row main minted without it still pauses.
    return ('local_automation_v1' in payload or 'kanban_card_v1' in payload
            or 'automation' in native or 'webhook_delivery' in native)


def _unattended_unknown(rows):
    return [row for row in rows if row['status'] == 'unknown' and is_unattended(row)]


def redelivers_message(row) -> bool:
    """True for an unattended input that is a message to deliver, not an execution to re-run: every
    unattended class except a cron run (the scheduler owns it) and a Kanban card attempt (the
    dispatcher requeues the card on ``OWNER_RESTART``)."""
    return (is_unattended(row) and (row.get('principal_id') or '') != CRON_PRINCIPAL_ID
            and 'kanban_card_v1' not in (row.get('payload') or {}))


# A recovered copy's request id is ``<root>|recovered:<lost token>``. Built only by
# ``build_recovered_request_id``; read only by ``parse_recovered_request_id`` and
# ``request_derives_from``, so producer and consumers share one encoding.
RECOVERED_SEPARATOR = '|recovered:'
_MAX_REQUEST_ID = 1024  # hermes_state_runtime._text
_LOST_TOKEN_MAX = 32  # an admission id is a uuid4 hex (hermes_state_runtime.admit_session_input)
_LOST_TOKEN = re.compile(rf'[A-Za-z0-9_-]{{1,{_LOST_TOKEN_MAX}}}')
_DIGEST_PREFIX = 'sha256:'
_DIGEST_ROOT = re.compile(r'sha256:[0-9a-f]{64}')
_MAX_VERBATIM_ROOT = _MAX_REQUEST_ID - len(RECOVERED_SEPARATOR) - _LOST_TOKEN_MAX


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def recovery_root(identity: str) -> str:
    """The root a copy of the message with producer identity ``identity`` is keyed under: the identity
    itself when it fits beside the longest suffix and cannot be read as a digest, else
    ``sha256:<its digest>``. One-to-one: a verbatim root never starts with ``sha256:``, so a digest
    root stands for exactly the identity it is recomputed from (it is compared, never reversed)."""
    if len(identity) <= _MAX_VERBATIM_ROOT and not identity.startswith(_DIGEST_PREFIX):
        return identity
    return _DIGEST_PREFIX + _digest(identity)


def _lost_token(admission_id: str) -> str:
    # A legacy import keeps its arbitrary admission id: bounded and separator-free here.
    return admission_id if _LOST_TOKEN.fullmatch(admission_id) else _digest(admission_id)[:_LOST_TOKEN_MAX]


def build_recovered_request_id(identity: str, lost_admission_id: str) -> str:
    """The request id of the copy of lost admission ``lost_admission_id``, whose producer identity is
    ``identity`` (at most ``_MAX_REQUEST_ID`` characters for any identity the store accepted)."""
    return recovery_root(identity) + RECOVERED_SEPARATOR + _lost_token(lost_admission_id)


def parse_recovered_request_id(request_id: str) -> Optional[tuple[str, str]]:
    """``(root, lost token)`` when ``request_id`` has a copy's shape: split at its LAST separator, a
    token ``_lost_token`` can produce and a root ``recovery_root`` can produce; else None. Shape is not
    provenance (an original identity may itself end that way): ``request_derives_from`` decides
    against a row's own identity."""
    root, separator, token = request_id.rpartition(RECOVERED_SEPARATOR)
    if not separator or not _LOST_TOKEN.fullmatch(token):
        return None
    verbatim = 0 < len(root) <= _MAX_VERBATIM_ROOT and not root.startswith(_DIGEST_PREFIX)
    return (root, token) if verbatim or _DIGEST_ROOT.fullmatch(root) else None


def request_derives_from(request_id, identity) -> bool:
    """True when ``request_id`` is the producer identity ``identity`` itself or a copy's request id
    built from it (``build_recovered_request_id``, any lost admission): the binding a consumer checks
    between a row's request id and its descriptor. False for anything else or a malformed value."""
    if not isinstance(request_id, str) or not isinstance(identity, str) or not identity:
        return False
    if request_id == identity:
        return True
    parsed = parse_recovered_request_id(request_id)
    return parsed is not None and parsed[0] == recovery_root(identity)


def descriptor_identity(row) -> Optional[str]:
    """The producer identity a row's automation descriptor names (``local_automation_v1`` or a native
    envelope's ``automation``); None for an input without one (a webhook delivery)."""
    payload = row.get('payload') or {}
    descriptor = payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation')
    identity = descriptor.get('identity') if isinstance(descriptor, dict) else None
    return identity if isinstance(identity, str) and identity else None


def correlated_bot_delivery(row) -> bool:
    """A lost Bot Chat delivery admission ``bot:<key>`` (its local descriptor names the same identity):
    its sender holds a receipt, so its recovery is Bot Chat's own (``gateway.session_bot.recover_lost_
    delivery``: the receipt follows the delivery's derived retry to the reply), never a G34 copy whose
    reply nobody would receive. A lost retry or recovered copy is not one (a delivery has one retry)."""
    request_id = row['request_id']
    descriptor = (row.get('payload') or {}).get('local_automation_v1') or {}
    return (request_id.startswith('bot:') and not request_id.endswith(':retry')
            and RECOVERED_SEPARATOR not in request_id and descriptor.get('identity') == request_id)


def recovered_request_id(row) -> str:
    """The copy's request id: the original's root plus the lost admission it recovers. Deterministic,
    so recovering the same lost row twice (a crash between the copy and the settlement) adds one
    copy; a copy that is itself lost gets ``<root>|recovered:<its own id>``, never a growing chain.

    The root comes from the producer identity its descriptor names whenever the lost row's request
    id derives from it (the original or a copy), so a long or separator-bearing identity keeps one
    root across every recovery. Only an input without a descriptor (a webhook delivery, which no
    consumer binds to an identity) reads its root back from a copy-shaped request id."""
    identity = descriptor_identity(row)
    if identity is not None and request_derives_from(row['request_id'], identity):
        return build_recovered_request_id(identity, row['admission_id'])
    parsed = parse_recovered_request_id(row['request_id'])
    root = parsed[0] if parsed is not None else recovery_root(row['request_id'])
    return root + RECOVERED_SEPARATOR + _lost_token(row['admission_id'])


def queue_redelivery(conn, row, epoch) -> None:
    """Queue a copy of the lost message ``row`` at its session's FIFO tail on ``conn`` (the caller's
    write transaction), idempotently: the copy takes ``row``'s principal, target, lineage and payload
    bytes verbatim (only the admission and request ids are new), is a plain ``queue`` input of owner
    ``epoch``, and is exempt from the admission cap: it is not new work but work already accepted.
    A repeat for the same lost row finds the copy by its UNIQUE principal/target/request key."""
    import uuid
    from hermes_state_runtime import RuntimeStoreError
    lost = conn.execute('SELECT payload_json FROM session_admissions WHERE admission_id=?',
                        (row['admission_id'],)).fetchone()
    if lost is None:
        raise RuntimeStoreError('not_found')
    digest = admission_fingerprint(canonical_target=row['target_session_id'], payload={
        'input': json.loads(lost['payload_json']), 'intent': 'queue'})
    conn.execute(
        """INSERT OR IGNORE INTO session_admissions(admission_id,request_id,principal_id,
               target_session_id,lineage_json,payload_json,payload_digest,intent,status,owner_epoch)
           SELECT ?,?,principal_id,target_session_id,lineage_json,payload_json,?,'queue','queued',?
           FROM session_admissions WHERE admission_id=?""",
        (uuid.uuid4().hex, recovered_request_id(row), digest, epoch, row['admission_id']))


def readmit_lost_message(db, epoch, row) -> None:
    """``queue_redelivery`` as its own committed write, BEFORE the lost ``unknown`` row settles: a
    crash in between leaves the row ``unknown`` and the next recovery finds the copy already there.
    Raises ``RuntimeStoreError`` (a fenced epoch) or a storage error; the caller then leaves the row
    unsettled rather than drop the message."""
    from hermes_state_runtime import _epoch

    def write(conn):
        _epoch(conn, epoch)
        queue_redelivery(conn, row, epoch)
    db._execute_write(write)


def owner_ending(authority) -> bool:
    """This owner is stopping or restarting: a drain, a profile retirement, or a stop signal."""
    runner = getattr(authority, 'runner', None)
    return bool(getattr(authority, 'retiring', False) or getattr(runner, '_draining', False)
                or getattr(runner, '_stop_requested_by_signal', False)
                or getattr(runner, '_signal_initiated_shutdown', False)
                or getattr(runner, '_restart_requested', False))


# Transient board/store failures: the owed result stays owed and its terminal receipt waits.
_STORAGE_ERRORS = (OSError, sqlite3.OperationalError)
# Capped backoff for the drain's in-place retry of an owed publication.
_OWED_RETRY_MIN_S, _OWED_RETRY_MAX_S = 0.5, 5.0


def publish_owed_restart(db, row) -> bool:
    """Publish the restart result ``row`` owes (``OWNER_RESTART``) before its terminal settlement, so
    a submitter or dispatcher that reads the terminal receipt also reads the cause. True once the row
    may settle: recorded now, nothing owed, or moot (``record_owner_restart_result`` refuses a stale
    run or claim and never writes over an existing result; an attempt whose board policy is not this
    one's has nowhere to record it). The row's session fences an attempt whose interpreter never
    bound. A store that cannot take the write now raises (``_STORAGE_ERRORS``): the row stays owed.
    Any other failure is logged and settles without it, leaving the ordinary crash booking."""
    from hermes_state_runtime import OWNER_RESTART
    card = (row.get('payload') or {}).get('kanban_card_v1')
    if row.get('outcome') != OWNER_RESTART or card is None:
        return True
    from gateway.session_kanban import card_board_db, record_owner_restart_result
    try:
        with db._read_ctx() as conn:
            board_db = card_board_db(conn, row)
        if board_db is not None and record_owner_restart_result(card, board_db, row.get('target_session_id')):
            logger.info('Kanban attempt %s/%s run %s: owner restart recorded (not replayed)',
                        card.get('board'), card.get('task_id'), card.get('run_id'))
    except _STORAGE_ERRORS:
        raise
    except Exception:
        logger.warning('Kanban attempt %r: owner restart not recordable; settling without it', card, exc_info=True)
    return True


def _readmitted(db, epoch, row) -> bool:
    """``readmit_lost_message`` for a message row; True when the row may settle (copy queued, or
    nothing to redeliver). A copy that cannot be written leaves the row ``unknown``: settling it
    without its copy would drop the message."""
    from hermes_state_runtime import RuntimeStoreError
    if not redelivers_message(row):
        return True
    try:
        readmit_lost_message(db, epoch, row)
    except (RuntimeStoreError, *_STORAGE_ERRORS) as exc:
        logger.warning('Lost automation message %s left unknown: its redelivery was not queued (%r)',
                       row['admission_id'], exc)
        return False
    return True


def _notice(row) -> str:
    from agent.turn_failure_copy import AUTOMATION_INTERRUPTED_NOTICE, AUTOMATION_REDELIVERED_NOTICE
    return AUTOMATION_REDELIVERED_NOTICE if redelivers_message(row) else AUTOMATION_INTERRUPTED_NOTICE


def _settled_log(row) -> None:
    if redelivers_message(row):
        logger.warning('Lost automation message %s on session %s settled interrupted and queued again '
                       'as %s (may duplicate)', row['admission_id'], row['target_session_id'],
                       recovered_request_id(row))
    else:
        logger.info('Lost automation admission %s on session %s settled interrupted (not replayed)',
                    row['admission_id'], row['target_session_id'])


def settle_recovered_unattended(db, epoch) -> int:
    """Boot recovery, right after ``recover_session_inputs`` fenced lost turns ``unknown`` and before
    any FIFO is scheduled: settle every unattended one, queueing a message's copy first. Synchronous;
    runs off the owner loop. A row whose owed restart result, redelivered copy or settlement cannot be
    written now stays ``unknown`` for its drain to retry (``recover_local_sessions`` schedules it)."""
    from gateway.session_ingress_media import release_admission_media
    from gateway.session_results import close_discarded_turn
    from hermes_state_runtime import RuntimeStoreError, _row, resolve_unknown_session_input
    with db._read_ctx() as conn:
        rows = [_row(r) for r in conn.execute(
            "SELECT * FROM session_admissions WHERE status='unknown' ORDER BY seq").fetchall()]
    settled = 0
    for row in _unattended_unknown(rows):
        if correlated_bot_delivery(row):
            continue  # Bot Chat recovers it from the owner loop: its first drain (no authority yet)
        try:
            publish_owed_restart(db, row)
        except _STORAGE_ERRORS as exc:
            logger.warning('Lost Kanban admission %s left owed: owner restart not published (%r)',
                           row['admission_id'], exc)
            continue
        if not _readmitted(db, epoch, row):
            continue
        try:
            resolve_unknown_session_input(
                db, epoch=epoch, admission_id=row['admission_id'], generation=row['generation'],
                _terminal_write=lambda conn, lost, notice=_notice(row): close_discarded_turn(db, conn, lost, notice))
        except RuntimeStoreError as exc:
            logger.warning('Lost automation admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        except _STORAGE_ERRORS as exc:  # its copy is queued; the drain retries the resolution
            logger.warning('Lost automation admission %s left unknown: its terminal write failed (%r)',
                           row['admission_id'], exc)
            continue
        try:
            release_admission_media(db, row['admission_id'])
        except _STORAGE_ERRORS:  # after the settlement committed: the bytes are the sweep's now
            logger.warning('Media of settled automation admission %s not released; the sweep collects it',
                           row['admission_id'], exc_info=True)
        settled += 1
        _settled_log(row)
    return settled


async def _published_in_drain(authority, row) -> bool:
    """``publish_owed_restart`` from the owner's drain: while this owner serves, a storage failure is
    retried in place (the session's FIFO is held behind the row anyway); an ending owner leaves the
    durable cause to its successor's boot. False when the row must stay ``unknown``."""
    delay = _OWED_RETRY_MIN_S
    while True:
        try:
            return await asyncio.to_thread(publish_owed_restart, authority.db, row)
        except _STORAGE_ERRORS as exc:
            if owner_ending(authority):
                logger.warning('Lost Kanban admission %s left owed for the next owner: owner restart not '
                               'published (%r)', row['admission_id'], exc)
                return False
            logger.warning('Lost Kanban admission %s: owner restart not published (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _OWED_RETRY_MAX_S)


async def _readmitted_in_drain(authority, row) -> bool:
    """``readmit_lost_message`` from the owner's drain, retried in place on a storage failure like
    ``_published_in_drain`` (the FIFO waits behind the row either way, and settling it without its
    copy would drop the message); an ending owner leaves the row ``unknown`` to its successor's
    boot, which queues the copy then. False when the row must stay ``unknown``."""
    from hermes_state_runtime import RuntimeStoreError
    if not redelivers_message(row):
        return True
    delay = _OWED_RETRY_MIN_S
    while True:
        try:
            await asyncio.to_thread(readmit_lost_message, authority.db, authority.epoch, row)
            return True
        except RuntimeStoreError as exc:  # a fenced epoch or a vanished row: not this owner's to retry
            logger.warning('Lost automation message %s left unknown: its redelivery was not queued (%s)',
                           row['admission_id'], exc.reason)
            return False
        except _STORAGE_ERRORS as exc:
            if owner_ending(authority):
                logger.warning('Lost automation message %s left unknown for the next owner: its redelivery '
                               'was not queued (%r)', row['admission_id'], exc)
                return False
            logger.warning('Lost automation message %s: redelivery not queued (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _OWED_RETRY_MAX_S)


async def _resolved_in_drain(authority, ref, row, notice) -> bool:
    """``authority.resolve_unknown_as_owner`` from the owner's drain, once the row's copy (or Bot Chat's
    retry or answer) is committed. A storage failure of the resolution (its terminal transcript write,
    ``close_discarded_turn``, rolls it back) is retried in place while this owner serves, like
    ``_readmitted_in_drain``: the copy and every later input wait behind the ``unknown`` row, and nothing
    else wakes the drain once storage returns. Safe to repeat: the resolution keeps its epoch and
    generation fences and returns the same receipt for a row it already settled. Any other refusal is
    raised to the caller unchanged. An ending owner leaves the row ``unknown``, its copy kept, to its
    successor; False then.

    A failure after the resolution committed (G3A-POSTCOMMIT-01) is retried the same way, never read as
    "not committed": the repeat returns the committed row's receipt, and a captured answer that
    committed with it stays owed to its chat (``resolve_unknown_as_owner``) whichever attempt's
    follow-up sends it; the lost turn itself never runs again."""
    from hermes_state_runtime import RuntimeStoreError
    delay = _OWED_RETRY_MIN_S
    while True:
        try:
            await authority.resolve_unknown_as_owner(ref, row['admission_id'], row['generation'], notice=notice)
            return True
        except (RuntimeStoreError, *_STORAGE_ERRORS) as exc:
            if isinstance(exc, RuntimeStoreError) and exc.reason != 'storage_unavailable':
                raise
            if owner_ending(authority):
                logger.warning('Lost automation admission %s left unknown for the next owner: its settlement '
                               'was not written (%r)', row['admission_id'], exc)
                return False
            logger.warning('Lost automation admission %s: settlement not written (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _OWED_RETRY_MAX_S)


class BotRecovery(enum.Enum):
    """G34's reading of Bot Chat's recovery disposition for a lost ``bot:<key>`` delivery."""
    RETRY_ADMITTED = 'retry_admitted'  # the receipt follows the delivery's retry: settle, no copy
    ALREADY_ANSWERED = 'already_answered'  # the sender has the original's answer: settle, no rerun
    NOT_ELIGIBLE = 'not_eligible'  # no correlated route: the generic copy (its reply is unrouted)


def _bot_recovery_disposition(outcome) -> tuple[BotRecovery, str]:
    """Read ``recover_lost_delivery``'s ``RecoveryOutcome`` (RB's typed contract v1) at this boundary.
    Any other value is a broken contract, raised as TypeError, never guessed."""
    from gateway import session_bot
    if isinstance(outcome, session_bot.RetryAdmitted):
        repeat = '' if outcome.newly_admitted else ', already admitted'
        return BotRecovery.RETRY_ADMITTED, f'retry {outcome.retry_admission_id}{repeat}'
    if isinstance(outcome, session_bot.AlreadyAnswered):
        return BotRecovery.ALREADY_ANSWERED, f'answered as {outcome.original_admission_id}'
    if isinstance(outcome, session_bot.NotEligible) and isinstance(outcome.reason, session_bot.NotEligibleReason):
        return BotRecovery.NOT_ELIGIBLE, outcome.reason.value
    raise TypeError(f'recover_lost_delivery returned {outcome!r}')


class LostTurnClose(enum.Enum):
    """How a deferred lost Bot Chat turn's open transcript tail is closed (``close_lost_bot_turn``)."""
    CLOSED = 'closed'      # written now, in its own transaction: nothing else can write the transcript
    AT_CLAIM = 'at_claim'  # only prior-epoch workers hold the session: the claim that steps past the row
                           # fences them and closes the tail in that same transaction (``_close_stepped``)


def _session_worker_custody(conn, session_id, epoch, stepped: tuple[Mapping[str, Any], ...]) -> str:
    """``'none'``, ``'prior_epoch'`` or ``'current'``: the live workers of the session's lineage, by the
    runtime's own rule (``hermes_state_runtime_workers.worker_custody``), for a claim that would step
    past the lost admission rows ``stepped`` (mappings with ``generation`` and ``owner_epoch``: a worker is
    linked to a row by both). ``'prior_epoch'`` only when every live worker is a prior epoch's,
    ``unknown`` and linked to a row in ``stepped``, and every ``unknown`` admission is in ``stepped``.
    This answer is advisory: the claim evaluates the same rule again inside its own write. A build
    without that rule knows no fence for a prior epoch's workers, so any live worker counts as current."""
    from hermes_state_runtime_workers import worker_states
    try:
        from hermes_state_runtime_workers import worker_custody
    except ImportError:
        return 'current' if worker_states(conn, session_id) else 'none'
    return worker_custody(conn, session_id, epoch, stepped=stepped)


def close_lost_bot_turn(db, epoch, row) -> LostTurnClose:
    """Close the transcript turn of a lost Bot Chat delivery whose recovery is deferred while the row
    stays ``unknown``, so an input claimed past it is never merged into its open user tail: the same
    hedged boundary its settlement writes (``close_discarded_turn``, idempotent on a closed tail).
    Only the transcript changes: the admission stays ``unknown`` and retryable, no result is stored,
    and the boundary is no answer (Bot Chat reads ``admission_result``, never the transcript).

    Fenced in one write: this owner's epoch, the row still ``unknown`` at its generation, and no
    ``started`` row on the session. Workers decide where the boundary is written:
    * none: here (``CLOSED``);
    * only a PRIOR owner epoch's (``AT_CLAIM``): nothing is written here. Such a worker may still hold
      a writer, so a boundary written before it is fenced could be followed by its late text. The
      claim that steps past the row fences that generation and closes the tail in one transaction.
      The workers keep their status: their effects stay unknown, never replayed or faked terminal;
    * one of THIS epoch: refused (it may be running; open, not waived).
    Raises ``RuntimeStoreError`` when fenced or blocked, or a storage error."""
    from gateway.session_results import close_discarded_turn
    from hermes_state_runtime import RuntimeStoreError, _admission, _epoch

    def write(conn):
        _epoch(conn, epoch)
        current = _admission(conn, row['admission_id'])
        if current['status'] != 'unknown' or current['generation'] != row['generation']:
            raise RuntimeStoreError('stale_generation')
        session_id = row['target_session_id']
        if conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='started'",
                        (session_id,)).fetchone() is not None:
            raise RuntimeStoreError('unknown_execution')
        custody = _session_worker_custody(conn, session_id, epoch, (current,))
        if custody == 'current':
            raise RuntimeStoreError('unknown_execution')
        if custody == 'prior_epoch':
            return LostTurnClose.AT_CLAIM
        close_discarded_turn(db, conn, row, None)
        return LostTurnClose.CLOSED
    return db._execute_write(write)


async def _defer_bot_recovery(authority, ref, row, cause: str) -> None:
    """Hand a failed recovery to the authority's one deferral owner (``defer_lost_recovery``) once the
    lost turn's transcript is closed, or its close is left to the claim that fences a prior epoch's
    workers (``LostTurnClose.AT_CLAIM``); until then nothing is deferred and the row keeps the session
    paused (an open tail must never be stepped past)."""
    from hermes_state_runtime import RuntimeStoreError
    delay = _OWED_RETRY_MIN_S
    while True:
        try:
            closed = await asyncio.to_thread(close_lost_bot_turn, authority.db, authority.epoch, row)
            break
        except (RuntimeStoreError, *_STORAGE_ERRORS) as exc:
            storage = not isinstance(exc, RuntimeStoreError) or exc.reason == 'storage_unavailable'
            if not storage or owner_ending(authority):
                logger.warning('Lost Bot Chat delivery %s kept unknown and not deferred: its turn could not be '
                               'closed (%r); recovery failed: %s', row['admission_id'], exc, cause)
                return
            # A storage outage that failed the recovery may fail this write too: retried in place, as the
            # step_past=False drain retries the recovery, so the session is never paused with no wake.
            logger.warning('Lost Bot Chat delivery %s: its turn could not be closed (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _OWED_RETRY_MAX_S)
    if not authority.defer_lost_recovery(ref, row, cause):
        logger.warning('Lost Bot Chat delivery %s kept unknown; its deferral was declined: %s',
                       row['admission_id'], cause)
        return
    logger.warning('Lost Bot Chat delivery %s kept unknown and deferred%s: %s', row['admission_id'],
                   '' if closed is LostTurnClose.CLOSED else " (a prior epoch's workers hold it: its turn is "
                   'closed by the claim that fences them)', cause)


class _Deferred(str):
    """Why a recovery attempt failed, for a ``step_past`` caller to defer it (``_defer_bot_recovery``)."""


async def _bot_recovery_in_drain(authority, row, *, step_past: bool):
    """Bot Chat's recovery of the lost delivery ``row``, BEFORE the row settles (its receipt binds the
    retry first, so the waiter never settles the original ambiguous with a retry still to come).

    Only a typed outcome decides; a build without ``recover_lost_delivery`` is ``NOT_ELIGIBLE``.
    Anything else keeps the row ``unknown`` -- a storage fault, a refusal other than a storage fault,
    a broken contract (never guessed as answered, retried or ineligible: it may stand for a selected
    answer or an issued retry). With ``step_past`` one attempt is made and a failure is returned as
    ``_Deferred(cause)`` for deferral; without it a storage fault is retried in place while this
    owner serves, holding the session. None: an ending owner, or a failure without ``step_past``."""
    from gateway import session_bot
    from hermes_state_runtime import RuntimeStoreError
    recover = getattr(session_bot, 'recover_lost_delivery', None)
    if recover is None:
        return BotRecovery.NOT_ELIGIBLE, 'this build has no correlated Bot Chat recovery'
    delay = _OWED_RETRY_MIN_S
    while True:
        try:
            return _bot_recovery_disposition(await recover(authority, row))
        except (RuntimeStoreError, *_STORAGE_ERRORS) as exc:
            if owner_ending(authority):
                logger.warning('Lost Bot Chat delivery %s left unknown for the next owner: its recovery '
                               'failed (%r)', row['admission_id'], exc)
                return None
            storage = not isinstance(exc, RuntimeStoreError) or exc.reason == 'storage_unavailable'
            if step_past:
                return _Deferred(f'recovery {"failed" if storage else "refused"} ({exc!r})')
            if not storage:
                logger.warning('Lost Bot Chat delivery %s kept unknown: its recovery was refused (%r)',
                               row['admission_id'], exc)
                return None
            logger.warning('Lost Bot Chat delivery %s: recovery failed (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _OWED_RETRY_MAX_S)
        except (TypeError, AttributeError):
            logger.exception('Lost Bot Chat delivery %s kept unknown: broken recovery contract',
                             row['admission_id'])
            return _Deferred('broken recovery contract') if step_past else None


def release_settled_waiters(authority, admission_id: str, *, answered: bool) -> None:
    """After this owner settled ``admission_id`` (``resolve_unknown_as_owner``, which does not do it):
    release a process-local waiter still parked on it (a ``/v1/runs`` peer, Bot Chat's reply watcher, a
    messaging delivery), the way the owner's other resolutions do. With a committed answer it wakes to
    re-read that answer; without one it gets ``unknown_execution``, so it re-reads its receipt (and
    follows a bound retry) instead of waiting forever on a turn that will never finish."""
    from hermes_state_runtime import RuntimeStoreError
    native = getattr(authority, 'native_waiters', None)
    if native is not None:
        native.discard(admission_id)
    waiter = authority.waiters.pop(admission_id, None)
    if waiter is None or waiter.done():
        return
    if answered:
        waiter.set_result(None)
    else:
        waiter.set_exception(RuntimeStoreError('unknown_execution'))


async def _settle_lost_bot_delivery(authority, ref, row, *, step_past: bool) -> bool:
    """Settle a lost ``bot:<key>`` delivery by Bot Chat's disposition: the bound retry (no copy), the
    original's selected answer (no rerun, no copy), or the generic copy when it is not eligible."""
    from agent.turn_failure_copy import AUTOMATION_REDELIVERED_NOTICE
    from hermes_state_runtime import RuntimeStoreError
    decision = await _bot_recovery_in_drain(authority, row, step_past=step_past)
    if isinstance(decision, _Deferred):
        await _defer_bot_recovery(authority, ref, row, decision)
        return False
    if decision is None:
        return False
    disposition, detail = decision
    if disposition is BotRecovery.NOT_ELIGIBLE and not await _readmitted_in_drain(authority, row):
        return False
    notice = None if disposition is BotRecovery.ALREADY_ANSWERED else AUTOMATION_REDELIVERED_NOTICE
    try:
        # A storage fault is retried in place, either caller: the retry or copy is already committed.
        if not await _resolved_in_drain(authority, ref, row, notice):
            return False
        release_settled_waiters(authority, row['admission_id'], answered=False)
    except RuntimeStoreError as exc:
        # The recovery is idempotent (a repeat finds the bound retry): deferred like a failed attempt.
        if step_past:
            await _defer_bot_recovery(authority, ref, row, f'settlement refused ({exc.reason})')
        else:
            logger.warning('Lost Bot Chat delivery %s left unknown: %s', row['admission_id'], exc.reason)
        return False
    logger.warning('Lost Bot Chat delivery %s on session %s settled interrupted: %s%s', row['admission_id'],
                   row['target_session_id'], disposition.value, f' ({detail})' if detail else '')
    return True


async def settle_unattended_unknown(authority, ref, *, step_past: bool = False) -> bool:
    """The drain found an ``unknown`` head (fenced in this owner, e.g. a lost managed worker):
    settle the unattended ones through the owner's resolution. True when any settled, so the
    drain re-reads its FIFO instead of pausing; a person's ``unknown`` row still pauses it.

    ``step_past`` is for the authority's claim that steps past its own deferrals
    (``authority.defer_lost_recovery``): a lost Bot Chat delivery whose recovery fails stays
    ``unknown``, its turn closed and deferred, instead of holding the drain, and one whose deferral
    is not yet due (``authority.lost_recovery_due``) is not attempted."""
    from hermes_state_runtime import RuntimeStoreError, list_session_admissions
    rows = await asyncio.to_thread(list_session_admissions, authority.db, session_id=ref.session_id)
    settled = False
    for row in _unattended_unknown(rows):
        if not await _published_in_drain(authority, row):
            continue
        # A result this owner captured before its settlement write failed commits as the turn's own
        # answer (``resolve_unknown_as_owner``): the message was handled, nothing to redeliver.
        captured = getattr(authority, 'pending_results', {}).get(row['admission_id']) is not None
        if not captured and correlated_bot_delivery(row):
            if step_past and not authority.lost_recovery_due(ref, row):
                continue
            settled = await _settle_lost_bot_delivery(authority, ref, row, step_past=step_past) or settled
            continue
        if not captured and not await _readmitted_in_drain(authority, row):
            continue
        try:
            if not await _resolved_in_drain(authority, ref, row, _notice(row)):
                continue
        except RuntimeStoreError as exc:
            logger.warning('Lost automation admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        release_settled_waiters(authority, row['admission_id'], answered=captured)
        if not captured:
            _settled_log(row)
        settled = True
    return settled
