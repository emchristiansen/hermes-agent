"""Bot Chat ingress into the existing authority FIFO; viewers never own delivery.

The mailbox is a delivery receipt, not an execution queue. A committed canonical
admission is the only consumer; unknown execution is never retried as inference.
"""
import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
import logging
from pathlib import Path
import time

from agent.turn_author import parse_turn_author

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_route_retry import DifferentRouteOwner, RouteAdvanced, UnknownAdmissionOwner, read_owner_version, read_stable_route
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session_persistence import (authority_persistence, compression_owner, owner_rule, owner_snapshot,
                                         routing_lock, same_compression_owner, same_delivery_owner)
from persistence.authority.vocabulary import STEERING
from persistence.core.errors import AuthorityRefusal
from tools.bot_failure_reasons import HELD_NOT_SENT, UNKNOWN, UNKNOWN_ADMISSION_OWNER
from tools.bot_live_delivery import _TERMINAL, _delivery_id, _read
logger = logging.getLogger(__name__)
from gateway.session_bot_mailbox import (mailbox_lock, read_receipt, write_receipt,
    scan_receipts, remember_receipt, track_receipt_task, withdraw_pin, refuse_pin, requeue_pin)


_CANONICAL_RECEIPT_STATUSES = frozenset({
    'canonical', 'queued', 'claimed', 'ambiguous', 'settled', 'failed', 'cancelled',
})
_BOT_DM_MAX_CHARS = 16200
_PRODUCER_MAX_CHARS = 1024 * 1024


def _canonical_record_error(path, record, required_strings=('admission_id', 'profile_home', 'session_id', 'principal_id')):
    """Return why an admission-backed receipt is unsafe for bulk recovery."""
    delivery_id = record.get('delivery_id')
    if not isinstance(delivery_id, str) or delivery_id != path.stem:
        return 'delivery id does not match filename'
    try:
        _delivery_id(delivery_id)
    except ValueError:
        return 'delivery id is invalid'
    missing = [key for key in required_strings
               if not isinstance(record.get(key), str) or not record[key]]
    if missing:
        return 'missing canonical fields: ' + ', '.join(missing)
    if not isinstance(record.get('message'), str):
        return 'message is not a string'
    status = record.get('status')
    if not isinstance(status, str) or status not in _CANONICAL_RECEIPT_STATUSES:
        return f'unknown canonical status {status!r}'
    return None


def _record_shape_error(path, record):
    """Validate the known canonical, refused or legacy receipt shape for directory scans."""
    if record.get('refused') is True and 'admission_id' not in record:
        # ``refuse_pin``: the canonical pin fields, terminal ``failed``, never admitted.
        if record.get('status') != 'failed':
            return 'refused receipt is not failed'
        return _canonical_record_error(path, record, ('profile_home', 'session_id', 'principal_id'))
    if 'admission_id' in record or record.get('status') == 'canonical' or 'principal_id' in record:
        return _canonical_record_error(path, record)
    if 'owner' in record:
        from tools.bot_live_delivery import _ticket_shape_error
        return _ticket_shape_error(path, record)
    return 'unknown receipt schema'


def _is_pre_admission_pin(path, record):
    """The ``ambiguous`` pin ``_admit`` writes before it admits: no admission id, never refused."""
    return (record.get('status') == 'ambiguous' and 'admission_id' not in record and 'refused' not in record
            and _canonical_record_error(path, record, ('profile_home', 'session_id', 'principal_id')) is None)


def _warn_malformed(path, problem):
    logging.getLogger(__name__).warning("Skipping malformed Bot mailbox receipt %s (%s)", path, problem)


def _scan_records(root, pins=None):
    """Bulk mailbox scan: isolate unreadable/malformed records; exact-id reads still fail closed.
    An owner scan passes ``pins``: pre-admission pins land there with their mtime, unwarned, since
    only the owner can tell whether their admission committed (``_scan_owner_receipts``)."""
    for path in root.glob('*.json'):
        try:
            record = _read(path)
            problem = None if record is None else _record_shape_error(path, record)
            if problem is not None and pins is not None and _is_pre_admission_pin(path, record):
                pins.append((path, record, path.stat().st_mtime))
                continue
        except (OSError, ValueError) as exc:
            record, problem = None, str(exc)
        if problem is not None:
            _warn_malformed(path, problem)
            continue
        if record is not None:
            yield path, record


# An ``_admit`` pins, commits and withdraws under the mailbox lock in well under a second: a
# pre-admission pin older than this is no in-flight admission, and the owner scan may withdraw it.
_PIN_GRACE_SECONDS = 300


async def _scan_owner_receipts(authority, home):
    """The owner's bulk scan, under the mailbox lock ``_admit`` holds. A pre-admission pin past the
    grace window whose ``bot:<key>`` never committed (refused by an older build, a death before the
    commit, a transient refusal on the legacy migration path) is withdrawn as ``_admit`` withdraws
    one: the scan stops warning and a same-id resend admits once. A pin laid over a legacy ticket
    (``owner``) is that never-run message's only copy: it is requeued instead, for ``_migrate`` to
    admit once under the same id. A pin whose admission committed stays the explicit unknown record
    and keeps its warning.

    Also returns the FIFO barrier: the lowest ``_legacy_order`` of a legacy pin of this home that is
    still unresolved (inside the grace window, or its requeue lost to a concurrent change). No
    legacy ticket ordered after it may be admitted by this pass. It holds for one scan only: past
    the grace window the pin is requeued and released, and a failed requeue is re-read by the next
    scan (gone, admitted or a ticket again), so the barrier never outlives the pin."""
    pins, barrier, started = [], None, time.monotonic()
    root, records = await scan_receipts(home, pins)
    for path, record, mtime in pins:
        key, age, legacy = record['delivery_id'], time.time() - mtime, 'owner' in record
        if (record['profile_home'] != str(home)
                or await asyncio.to_thread(_pin_committed, authority, record, 'bot:' + key)):
            _warn_malformed(path, _record_shape_error(path, record))
            continue
        cleared = False
        if age >= _PIN_GRACE_SECONDS and legacy:
            ticket = await requeue_pin(home, key)
            cleared = ticket is not None and _record_shape_error(path, ticket) is None
            if cleared:
                records.append((path, ticket))
        elif age >= _PIN_GRACE_SECONDS:
            cleared = await withdraw_pin(home, key)
        if not cleared:
            if legacy:
                order = _legacy_order(path, record)
                barrier = order if barrier is None else min(barrier, order)
            _warn_malformed(path, _record_shape_error(path, record))
            continue
        logging.getLogger(__name__).info('%s Bot delivery %s pre-admission pin (age %ds): nothing was admitted',
                                         'Requeued' if legacy else 'Withdrew', key, age)
    _note_legacy_scan(authority, home, started, records, barrier)
    return root, records, barrier


# A full owner scan reads every receipt. ``_deliver`` of an id with no receipt skips ``_migrate``
# while this home's last scan, younger than this, found nothing for it to migrate: no queued or
# claimed legacy ticket and no unresolved legacy pin. No code here creates a legacy ticket (only
# ``_admit`` and ``requeue_pin`` rewrite one that already exists), so the bound only caps how
# long a ticket a foreign process might still drop in waits for the next delivery's scan.
_LEGACY_RESCAN_SECONDS = 60


def _note_legacy_scan(authority, home, started, records, barrier):
    pending = barrier is not None or any(
        record and 'owner' in record and not record.get('admission_id') and record.get('status') in {'queued', 'claimed'}
        for _, record in records)
    scans = getattr(authority, '_bot_legacy_scans', None)
    if scans is None:
        scans = authority._bot_legacy_scans = {}
    scans[str(home)] = (started, pending)


def _legacy_scan_due(authority, home):
    """Whether ``_deliver`` must run ``_migrate``'s scan: never scanned, legacy state seen, or stale."""
    last = getattr(authority, '_bot_legacy_scans', {}).get(str(home))
    return last is None or last[1] or time.monotonic() - last[0] >= _LEGACY_RESCAN_SECONDS


def _pin_committed(authority, record, request_id):
    """Whether the pin's admission may have committed: a live row, or a deleted target (its
    admissions moved to retired receipts keyed by the route principal the pin never recorded)."""
    if _admission_at(authority, record['session_id'], request_id) is not None:
        return True
    return authority_persistence(authority).runtime.retired_session(record['session_id'])


def _legacy_order(path, record):
    """``_migrate``'s FIFO key of a legacy ticket, or of the pin laid over one (it keeps the ticket's
    fields). A pin without an integer order holds every legacy ticket until it resolves."""
    order = record.get('sequence', record.get('created_at'))
    return (order, path.name) if isinstance(order, int) and not isinstance(order, bool) else (float('-inf'), '')


def _home(authority, actor, profile):
    from gateway.session_authorities import served_profile_name
    from tools.bot_mode_probe import _handle, _hermes_root, _roster
    home = authority_persistence(authority).scope.profile_dir
    name = served_profile_name(home)
    handle = _handle(name, [n for n, _d in _roster(_hermes_root(home))]) if name == 'default' else name
    if actor.profile_id != authority.profile_id or profile not in (name, handle):
        raise AuthorityRefusal('profile_mismatch')
    if 'session:submit' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    return home


class _TitleAdvanced(RouteAdvanced):
    """The canonical title changed during target resolution."""


@dataclass(frozen=True)
class _BotTitle:
    holder: str
    displaced: str | None = None

    def check(self, store):
        row = store.sessions.get_by_title('Bot Chat')
        if row is None or row.session_id != self.holder:
            raise _TitleAdvanced()


def _titled_bot_target(authority, subject):
    from gateway.session_route_recovery import handed_off_ref
    store = authority_persistence(authority)
    with owner_snapshot(store):
        row = store.sessions.get_by_title('Bot Chat')
        if row is None:
            return None, None, None
        displaced = displaceable_bot_chat(authority, row, subject)
        if displaced is not None:
            return row.session_id, None, None
        tip = store.sessions.get(store.lineage.tip(row.session_id))
        if tip is None:
            raise AuthorityRefusal('not_found')
        return row.session_id, tip.session_id, handed_off_ref(authority, tip.session_id)


async def _target(authority, actor):
    from gateway.session_local_migration import resolve_local_target_async

    store = authority_persistence(authority)
    routes = authority.runner.session_store

    async def resolve():
        holder, tip, lane = await read_owner_version(_titled_bot_target, authority, actor.subject)
        if tip is None:
            ref, displaced = await _create_bot_chat(authority, actor, displace=holder)
            if ref is None:
                raise _TitleAdvanced()
            title = _BotTitle(ref.session_id, displaced)
        else:
            title = _BotTitle(holder)
            await asyncio.to_thread(title.check, store)
            try:
                ref = lane or await resolve_local_target_async(authority, actor, tip)
            except AuthorityRefusal:
                await asyncio.to_thread(title.check, store)
                raise
        await authority.authorize_async(actor, ref, 'session:submit')
        live = authority.sessions[ref.session_id]
        route = live.route
        entry = await asyncio.to_thread(routes.lookup_by_session_key, route)
        await asyncio.to_thread(title.check, store)
        if authority.sessions.get(ref.session_id) is not live or live.route != route:
            raise AuthorityRefusal('admission_conflict')
        if (live.source.platform != Platform.LOCAL and lane is None) or entry is None:
            raise AuthorityRefusal('admission_conflict')
        return ref, live, entry, title

    # Binding restoration already owns its route retry budget.
    # Only title turnover restarts the title decision.
    return await read_stable_route(resolve, advanced=_TitleAdvanced)


def displaceable_bot_chat(authority, row, subject=None):
    """The id holding the canonical title when the Bot Chat is a conversation this delivery can
    never adopt, rename (the title is its identity) or rename over the API, so it would refuse
    every delivery for good: an ``api_`` row an older gateway or a plain ``POST /api/sessions``
    minted, a messaging row, or a lineage whose compression tip (the row a delivery adopts) is
    unbound local history ``_kept_local_history`` does not keep for the delivering *subject*.
    Else None: a bound local chat and kept history are never moved. *row* is a ``SessionRecord`` or a
    ``sessions`` row mapping."""
    row = _row_fields(row)
    if str(row.get('chat_id') or '').startswith('local-'):
        return None  # every delivery asks: a bound local chat answers from its own row, with no read
    store = authority_persistence(authority)
    with owner_snapshot(store):
        tip = store.sessions.get(store.lineage.tip(row['id']))
        tip = None if tip is None else _row_fields(tip)
        from gateway.session_route_recovery import handed_off_ref, superseded_hand_off
        if tip is not None and (lane := handed_off_ref(authority, tip['id'])) is not None:
            # Handed off (``/handoff``): still the bot's chat while its lane holds it; history once that
            # lane moved on (``/new``), so a fresh Bot Chat takes the title (#143286).
            return row['id'] if superseded_hand_off(authority, lane) else None
        for candidate in (row, tip):
            if candidate is None or str(candidate.get('chat_id') or '').startswith('local-'):
                return None
            chat_id = str(candidate.get('chat_id') or '')
            marks = store.bindings.binding_marks(chat_id or candidate['id'])
            if marks.policy or marks.legacy:
                return None
        # Only the tip is adopted (``_target``), so only the tip decides: a root the owner could adopt
        # above a tip nobody can would otherwise hold the title and refuse every delivery.
        return None if _kept_local_history(store.sessions.store_owner(), tip, owner_rule(), subject) else row['id']


def _row_fields(row):
    """The ``sessions`` row fields the Bot Chat checks read, as a mapping (a row mapping passes through)."""
    from gateway.session_local_migration import legacy_row
    return row if isinstance(row, Mapping) else {'id': row.session_id, **legacy_row(row)}


def release_superseded_bot_chat(persistence, store, route, session_id):
    """The lane on *route* moved off *session_id* (its ``/new``, a reset, another ``/resume`` or
    ``/handoff``). A Bot Chat handed off there (``/handoff``) is that lane's history now: free the
    canonical title at once (``_displace_bot_chat``), so the Bots roster and its registry lookup both
    stop naming it and the next click or delivery mints a fresh Bot Chat (#143286). Every route
    transition calls this, and so does boot (an older build's transition). *persistence* is the storage
    interface handle of the store holding *session_id*."""
    from gateway.session_route_recovery import _messaging_platform
    from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
    with routing_lock(store):
        with owner_snapshot(persistence):
            root = compression_owner(persistence, session_id) or session_id
            row = persistence.sessions.get(root)
            if (row is None or row.title != 'Bot Chat' or row.created_source not in LEGACY_LOCAL_SOURCES
                    or _messaging_platform(row.source) is None):
                return
            tip = persistence.sessions.get(persistence.lineage.tip(root))
            if tip is None or tip.session_key != route:
                return
            entry = store._entry_locked(route)
            if entry is None or same_compression_owner(persistence, entry.session_id, root):
                return
        if _displace_bot_chat(persistence, root):
            logger.info("Bot Chat %s was handed off to %s and that lane moved on: moved it aside", root, route)


def release_superseded_bot_chat_at_boot(persistence, store):
    with owner_snapshot(persistence):
        row = persistence.sessions.get_by_title('Bot Chat')
        if row is None:
            return
        tip = persistence.sessions.get(persistence.lineage.tip(row.session_id)) or row
    release_superseded_bot_chat(persistence, store, tip.session_key, row.session_id)


def _kept_local_history(own_profile, row, rule, subject=None):
    """Whether an unbound row is local history the Bot Chat door must leave in place: a CLI, TUI
    or Desktop row the delivering *subject* or the host owner adopts by the native open's own rule
    (``validate_legacy_row``: unstamped, or stamped with one of that adopter's identities), or a
    Desktop row a foreign login stamped with its label (#140183: kept even with a route column or
    another profile's name). Any other local-source row (a route column left by a crash or
    reconnect, another profile's stamp, a stamp neither adopter owns, or outside Desktop a foreign
    label) is not: kept, it held the title and refused every delivery for good (#141243, #143715).
    *subject* None: the row's own ``auth:v1`` or owner-label stamp is the adopter, as a peer DM's
    turn enters the chat."""
    from gateway.session_identity import parse_authenticated_subject
    from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
    from session_rules.legacy_local import legacy_account_label, same_owner, validate_legacy_row
    if row.get('source') not in LEGACY_LOCAL_SOURCES:
        return False
    user_id = row.get('user_id')
    owner = rule.host_subject
    if (user_id and not legacy_account_label(row) and not same_owner(user_id, owner, rule)
            and not (subject and same_owner(user_id, subject, rule))
            and parse_authenticated_subject(user_id) is None):
        # A label neither adopter owns: Desktop keeps it (#140183); elsewhere no open adopts it.
        return row.get('source') == 'desktop'
    # A forwarded login (control socket) adopts its own stamp; the owner's history is never moved
    # aside for a delivery that cannot adopt it.
    for adopter in dict.fromkeys((user_id if subject is None else subject, owner)):
        try:
            validate_legacy_row(own_profile, row, subject=adopter, rule=rule)
        except AuthorityRefusal:
            continue
        return True
    return False


def _displace_bot_chat(store, sid):
    """Free the canonical title from *sid*: it keeps its id and history under a visible name the
    user can find, rename or delete: ``Bot Chat (API <id>)`` for an API conversation, else named by
    its platform (``Bot Chat (telegram <id>)``). False when the title moved meanwhile."""
    from persistence.conversation.sessions import MAX_TITLE_LENGTH
    row = store.sessions.get(sid)
    source = str((row.source if row is not None else None) or '')
    label = 'API' if source in ('', 'api_server', 'bot_peer_dm') else source
    name = f'Bot Chat ({label} {sid})'
    if len(name) > MAX_TITLE_LENGTH:
        name = name[:MAX_TITLE_LENGTH - 2] + '…)'
    return store.sessions.retitle_canonical_bot_chat(sid, name)


async def _create_bot_chat(authority, actor, *, displace=None):
    """No Bot Chat yet (or *displace*, an API conversation holding its title, is moved aside first): mint it the way ``hermes chat --in ~ -c "Bot Chat" --create-if-missing``
    did on the CLI lane this door replaced, so a fresh profile's first delivery has somewhere
    to land instead of being recorded as failed. Same owner step as ``session.create`` with a
    title: lookup, creation and title run under the authority's titled-create lock, with the
    commits off the owner loop (N90). Creation is the actor's own capability; a submit-only
    principal (owner recovery) still gets ``not_found``."""
    if 'session:create' not in actor.capabilities:
        raise AuthorityRefusal('not_found')
    from gateway.session_local import commit_local_session, stage_local_session_async, staged_creation_follows
    from gateway.session_local_recovery import restore_local_session_async
    from gateway.session_local_title import title_new_session
    from gateway.session_runtime_workers import tracked_write
    store = authority_persistence(authority)
    lock = getattr(authority, '_titled_create_lock', None)
    if lock is None:
        lock = authority._titled_create_lock = asyncio.Lock()
    displaced_holder = None
    async with lock:
        def current_holder():
            with owner_snapshot(store):
                held = store.sessions.get_by_title('Bot Chat')
                return (held, displaceable_bot_chat(authority, held, actor.subject)
                        if held is not None and displace == held.session_id else None)

        held, eligible = await read_owner_version(current_holder)
        if held is not None:
            if displace is None or eligible != displace:
                return None, None
            logger.warning("Bot Chat title held by %s, a conversation no FIFO can own: moving it aside", displace)
            # False: the title moved since the check. A lane's ``/new`` frees a handed-off Bot Chat's
            # title from the store's worker thread, outside this lock (``release_superseded_bot_chat``):
            # nobody holds it then, so this delivery mints the replacement.
            if await tracked_write(authority, partial(_displace_bot_chat, store, displace)):
                displaced_holder = displace
            elif await asyncio.to_thread(store.sessions.get_by_title, 'Bot Chat') is not None:
                return None, None
        # The Bot Chat follows its profile whoever mints it (a Bot or cron delivery, a peer DM),
        # the same contract Desktop's create asks for. A later profile change reaches it.
        request_id = await read_owner_version(_bot_chat_creation_id, authority, actor)
        params = {'request_id': request_id, 'source': 'cli', 'cwd': str(Path.home()),
                  'follow_profile_config': True}
        # A creation staged by an older build, before this flag, resumes as it was staged.
        if not await asyncio.to_thread(staged_creation_follows, authority, actor, request_id):
            params.pop('follow_profile_config')
        ref = await stage_local_session_async(authority, actor, params)
        if isinstance(ref, dict):
            await tracked_write(authority, partial(commit_local_session, store, epoch=authority.epoch, receipt=ref))
            ref = await restore_local_session_async(authority, ref['session_id'])
        await tracked_write(authority, partial(title_new_session, authority, ref, 'Bot Chat'))
        return ref, displaced_holder


def _bot_chat_creation_id(authority, actor):
    """The first creation identity whose session is not spent. Generation 0 keeps the historical
    ``bot-chat:<profile>`` id; a generation is spent once its session was deleted (retired: a retry
    must never resurrect it), renamed (titled, but not "Bot Chat" — or the lookup had found it) or
    handed off to a messaging lane, and a replacement takes the next one. Derived from durable rows
    only, so a restart and two concurrent deliveries (serialized by the titled-create lock) pick the
    same identity. An existing UNtitled local session is the same creation interrupted before its
    title: it is reused, unless archived: a deliberate Archive retires the Bot Chat by clearing its
    title, and reusing that row would put the next delivery into the archived chat (#139779)."""
    from gateway.session_route_recovery import _messaging_platform
    from persistence.authority.bindings import generation_request_id
    from persistence.authority.runtime import LocalGenerations
    base = 'bot-chat:' + authority.profile_id
    store = authority_persistence(authority)
    chain = LocalGenerations(profile_id=authority.profile_id, principal_id=actor.subject, base_request_id=base)
    with owner_snapshot(store):
        pick = store.runtime.first_generation(chain)
        # Handed off (``/handoff``), it is a messaging lane's conversation: its receipt went with it,
        # and a reset's head carried its name there (``hermes_state_local.hand_off_conversations``).
        while pick.row is not None and (bool(pick.row.title) or pick.row.archived or _messaging_platform(pick.row.source) is not None):
            pick = store.runtime.first_generation(chain, start=pick.generation + 1)
        return generation_request_id(base, pick.generation)


def _admission_outcome(authority, admission_id, fallback=None):
    """``(status, reply)`` of one admission, read from its committed result, never transcript recency."""
    store = authority_persistence(authority)
    row = store.admissions.get(admission_id=admission_id)
    if row is None:
        return _expired_outcome(authority, fallback)
    from gateway.session_results import admission_result
    saved = admission_result(store, admission_id)
    if saved is not None and row.status != 'terminal':
        # The settlement committed (from its worker thread) between these two reads. Its result and
        # terminal outcome commit together, so re-read the row: the stale ``started`` row has no
        # outcome, and a completed turn would project as a terminal ``failed`` receipt.
        row = store.admissions.get(admission_id=admission_id)
    # A terminal row without a result blob is still definitive when the outcome says the
    # input never ran (cancelled) or was refused/failed; ambiguous is reserved for the
    # durable unknown state and for missing evidence (completed/interrupted without result).
    # A delivery steered into a running claim has no result of its own: ``steering`` is still
    # bound to that claim (pending: it settles with it, or returns to the queue); ``steered``
    # is committed proof its text reached the claim's agent and that claim completed, so it is
    # delivered with no reply of its own. ``interrupted`` (taken, claim did not complete) stays
    # ambiguous.
    status = {'queued': 'queued', 'started': 'claimed', 'unknown': 'ambiguous',
              'terminal': {'cancelled': 'cancelled', 'rejected': 'failed', 'failed': 'failed',
                           STEERING: 'claimed', 'steered': 'settled'}.get(row.outcome, 'ambiguous')}[row.status]
    reply = (fallback or {}).get('reply', '')
    if saved is not None:
        reply = saved['result'].get('final_response', '')
        # A turn stopped mid-run (the sender's message_agent cancel, or a Stop on the target) did
        # not fail: the sender hears ``cancelled``, never a failure to retry or report as broken.
        status = {'completed': 'settled', 'interrupted': 'cancelled'}.get(row.outcome, 'failed')
        from gateway.session_bot_outcome import owner_stopped
        if status == 'cancelled' and owner_stopped(saved['result']):
            status = 'failed'  # its gateway stopped mid-turn: never re-run, and nobody cancelled it
        # A successful bare silence marker is a delivery decision (same rule as the gateway and
        # the live Bot Chat completion): the turn stays in the target's transcript, the sender
        # never sees the marker as prose.
        from gateway.response_filters import is_intentional_silence_response, strip_trailing_silence_marker
        if status == 'settled':
            reply = '' if is_intentional_silence_response(reply) else strip_trailing_silence_marker(reply)
    elif fallback is not None and fallback.get('status') in {'settled', 'failed'}:
        status = fallback['status']
    return status, reply


def _expired_outcome(authority, record):
    """A receipt outlives its admission once a deleted target's tombstone passes the retry horizon
    (``prune_retired_tombstones``). A final receipt keeps the answer it already holds; a pending one
    whose session was deleted (retired, or its row gone) can never learn its outcome and becomes
    ``ambiguous``, never resent. A live session missing its admission is still a storage fault."""
    store = authority_persistence(authority)
    record = record or {}
    if record.get('status') in _TERMINAL:
        return record['status'], record.get('reply', '')
    session_id = record.get('session_id')
    if session_id and store.runtime.retired_session(session_id):
        return 'ambiguous', record.get('reply', '')
    if session_id and store.sessions.get(session_id) is None:
        # Never resent either way, but a row gone without its fence is not a plain delete: store damage,
        # or a marker an older release reclaimed. Logged once: the receipt is final from here on.
        logging.getLogger(__name__).warning(
            'Bot delivery %s: session %s is gone with no deletion marker; settled as ambiguous',
            record.get('delivery_id'), session_id)
        return 'ambiguous', record.get('reply', '')
    raise AuthorityRefusal('storage_unavailable')


def _retry_admission(authority, record):
    """The delivery's one retry admission id, read from the FIFO by its derived identity, so every
    reader (an in-memory record, the receipt file, an owner restart) follows the same retry."""
    return _admission_at(authority, record['session_id'], _retry_identity(record['delivery_id']))


def _admission_at(authority, session_id, request_id):
    rows = authority_persistence(authority).admissions.match(session_id=session_id, request_id=request_id)
    return rows[0].admission_id if rows else None


def _result(authority, record):
    """The delivery's receipt. Once the one transient-failure retry was admitted, the sender's
    outcome is the retry's: ``status``/``reply`` follow it (``retry_admission_id``).

    A ``failed`` receipt carries ``error`` + a typed ``reason`` (``tools.bot_failure_reasons``):
    the relay's Desktop forwards ``res.reason`` to the sender, which cannot re-derive it from a
    reply that lacks the provider text."""
    retry_id = _retry_admission(authority, record)
    current = retry_id or record['admission_id']
    if retry_id:
        status, reply = _admission_outcome(authority, retry_id)
    else:
        status, reply = _admission_outcome(authority, record['admission_id'], record)
        if status == 'failed' and (record.get('retry') or {}).get('refused') == 'cancelled':
            status = 'cancelled'  # its sender withdrew it (``session_bot_cancel``); its retry never ran
    if status == 'settled' and not reply:
        from gateway.session_bot_outcome import forgotten_reply
        reply = forgotten_reply(authority, current, record) or ''
    error = reason = None
    if status == 'failed' and not retry_id and (record.get('retry') or {}).get('refused') == UNKNOWN_ADMISSION_OWNER:
        reason = UNKNOWN_ADMISSION_OWNER
        error = 'The original admission owner is unknown. Send a fresh delivery.'
    elif status == 'failed':
        try:
            error, reason = _failure(authority, current)
        except AuthorityRefusal as exc:
            if exc.reason != 'not_found':
                raise
            # Its admission aged out after the chat was deleted: the receipt's own answer stands.
            from tools.bot_failure_reasons import UNKNOWN
            error, reason = record.get('error') or 'Bot Chat delivery failed', record.get('reason') or UNKNOWN
    return {k: v for k, v in dict(status=status, delivery_id=record['delivery_id'],
        profile_home=record['profile_home'], session_id=record['session_id'],
        admission_id=record['admission_id'], message=record['message'], reply=reply,
        retry_admission_id=retry_id, error=error, reason=reason).items() if v is not None}


def _failure(authority, admission_id):
    """``(error, reason)`` of a failed admission from its committed result: the raw provider error
    and the turn loop's typed verdict, classified like every other Bot lane. A refusal that never
    ran (no result) has no provider text: ``unknown``."""
    from gateway.session_results import admission_result
    from tools.bot_failure_reasons import classify_agent_error, turn_failure_text
    saved = (admission_result(authority_persistence(authority), admission_id) or {}).get('result') or {}
    from gateway.session_bot_outcome import OWNER_STOPPED_ERROR, owner_stopped
    if owner_stopped(saved):
        return OWNER_STOPPED_ERROR, UNKNOWN  # never a retryable class: its steps may already have run
    error = saved.get('error') or saved.get('final_response') or 'Bot Chat delivery failed'
    return error, classify_agent_error(turn_failure_text(saved.get('error'), saved.get('failure_reason')) or error)


def _delivery_result(authority, record):
    result = _result(authority, record)
    if result['status'] == 'failed' and _retry_eligible(authority, record):
        result['status'] = 'claimed'  # owner receipt writer still owes the one allowed retry
    return result


def peer_wait_admission(authority, record):
    """``(admission_id, interim)`` a live waiter must follow; ``(None, False)`` once the delivery
    settled for good. The retry, once admitted, is the only admission whose future fires again.
    An original that failed while its one retry is still eligible is ``interim``: pending, never
    the answer, while the owner's receipt task admits the retry (or records why it would not;
    the receipt file is re-read for that, the caller's in-memory record is stale)."""
    from tools.bot_live_delivery import read_delivery_result
    retry_id = _retry_admission(authority, record)
    if retry_id:
        return (retry_id, False) if _admission_outcome(authority, retry_id)[0] in {'queued', 'claimed'} else (None, False)
    status = _admission_outcome(authority, record['admission_id'], record)[0]
    if status in {'queued', 'claimed'}:
        return record['admission_id'], False
    if status == 'failed':
        saved = read_delivery_result(record['profile_home'], record['delivery_id']) or record
        if _retry_eligible(authority, {**record, 'retry': saved.get('retry')}):
            return record['admission_id'], True
    return None, False


def _retry_identity(key):
    return 'bot:' + key + ':retry'


def _retry_eligible(authority, record):
    """Exactly the main-lane gate (``tools.bot_failure_reasons.result_retry_action``): the original
    admission SETTLED ``failed`` with a committed result whose error classifies transient (429/5xx/
    context overflow). queued/started/unknown admissions never qualify — unknown execution is never
    replayed — and the retry itself is never retried."""
    # Older receipts recorded route-read exhaustion as a terminal refusal before any retry row.
    refused = (record.get('retry') or {}).get('refused')
    if refused not in (None, 'session_busy') or _retry_admission(authority, record):
        return False
    store = authority_persistence(authority)
    row = store.admissions.get(admission_id=record['admission_id'])
    if row is None or row.status != 'terminal' or row.outcome != 'failed':
        return False
    from gateway.session_results import admission_result
    saved = admission_result(store, record['admission_id'])
    if saved is None:
        return False
    from tools.bot_failure_reasons import RETRY_NONE, result_retry_action
    return result_retry_action(saved['result']) != RETRY_NONE


async def _maybe_retry(authority, home, path, record):
    """Admit the delivery's one retry under a DERIVED identity recorded on the same receipt, so a
    repeated deliver(), an owner restart or a second settle re-reads that admission instead of
    minting another. The identity is written before the admission: a death in that two-store window
    re-admits the SAME identity, which the FIFO answers with the existing row (never a second turn).

    No user-row adoption: a transient owner-side failure persists the DM row and then CLOSES it with the
    durable failed-turn boundary (``agent.conversation_loop._close_durable_failed_turn`` /
    ``_hmwa_close_failed_turn``, #107070), so ``agent.session_persistence.adopt_unanswered_turn`` would
    decline by contract (a plain assistant row follows the DM) and the retry is a fresh turn after that
    boundary. A failure that left the DM as an OPEN tail (the context-pressure classes skip the closer)
    is not retried: the owner execution has no adoption seam, and the retry's DM would merge into it."""
    if not await asyncio.to_thread(_retry_eligible, authority, record):
        return
    identity = _retry_identity(record['delivery_id'])
    # The retry keeps the access its delivery was admitted on: ``operator`` is recorded only when the
    # transport granted ``session:operator`` (a local delivery into api-peer's Bot Chat), and the
    # session check below still pins the retry to the admitted target.
    operator = {'session:operator'} if record.get('operator') is True else set()
    actor = SessionActor(record['principal_id'], authority.profile_id,
                      frozenset({'session:submit', 'session:read'} | operator), 'bot-delivery-retry')
    try:
        authority._require_admission_open()
        store = authority_persistence(authority)
        original = await asyncio.to_thread(store.admissions.get, admission_id=record['admission_id'])
        if original is None or original.request_id != 'bot:' + record['delivery_id']:
            raise AuthorityRefusal('storage_unavailable')
        descriptor = original.payload.get('local_automation_v1')
        if descriptor is None:
            descriptor = original.payload.get('native_text_v1', {}).get('automation', {})
            # Native Bot admissions record their immutable transcript pin in target.
            expected = descriptor.get('target')
        else:
            expected = descriptor.get('admitted_target')
        if not expected:
            raise UnknownAdmissionOwner()
        ref, live, entry, title = await _target(authority, actor)
        target = entry.session_id

        def retry_refusal():
            with owner_snapshot(store):
                title.check(store)
                if (original.target_session_id != record['session_id']
                        or descriptor.get('owner') != original.target_session_id
                        or not same_delivery_owner(store, ref.session_id, target, expected,
                                                   admitted_fifo=original.target_session_id)):
                    return DifferentRouteOwner()
                if store.messages.latest_conversation_role(target) == 'user':
                    return AuthorityRefusal('open_user_tail')
                return None

        refusal = await read_owner_version(retry_refusal)
        if authority.runner.session_store.cached_session_id(live.route) != target:
            raise RouteAdvanced()
        if refusal:
            raise refusal
    except AuthorityRefusal as exc:
        if isinstance(exc, RouteAdvanced) or exc.reason == 'runtime_draining':
            record.update(status='claimed', reply='', retry={'identity': identity})
        else:
            record['retry'] = {'identity': identity, 'refused': exc.reason}
        await write_receipt(home, record)
        return
    event = MessageEvent(text=record['message'], source=live.source, internal=True,
        message_id=identity, metadata={'gateway_session_key': live.route, 'gateway_session_id': expected,
                                      'gateway_fifo_id': ref.session_id})
    from gateway.session_automation import automation_notification_metadata
    event.metadata.update(automation_notification_metadata(record))
    if record.get('author') is not None:
        event.metadata['turn_author'] = dict(record['author'])
    record['retry'] = {'identity': identity}
    record.update(status='queued', reply='')
    await write_receipt(home, record)
    try:
        await authority.admit_automation(authority.runner._adapter_for_source(live.source), event, identity)
    except AuthorityRefusal as exc:
        if await asyncio.to_thread(_retry_admission, authority, record):
            raise  # The row owns the outcome of a write that committed before the refusal.
        if isinstance(exc, RouteAdvanced) or exc.reason in {'runtime_draining', 'queue_full'}:
            record.update(status='claimed', reply='', retry={'identity': identity})
        elif isinstance(exc, DifferentRouteOwner):
            record['status'] = 'failed'
            record['retry'] = {'identity': identity, 'refused': exc.reason}
        else:
            raise
        await write_receipt(home, record)
        return
    await _project_and_watch(authority, home, record)
    await write_receipt(home, record)
    remember_receipt(authority, home, record)


async def _record_reply(authority, home, key, future):
    paused = False
    try:
        await asyncio.shield(future)
    except AuthorityRefusal:
        # A paused FIFO is still queued/unknown. Project that durable state;
        # never turn a wakeup refusal into a failed delivery or a fresh retry.
        paused = True
    async with mailbox_lock(authority):
        root, record = await read_receipt(home, key)
        if record is None:
            return
        path = root / f'{key}.json'
        record.update(await asyncio.to_thread(_result, authority, record))
        if not paused:
            await _maybe_retry(authority, home, path, record)
        record.update(await asyncio.to_thread(_delivery_result, authority, record))
        await write_receipt(home, record)
        remember_receipt(authority, home, record)


async def refresh_receipt(authority, home, key):
    async with mailbox_lock(authority):
        root, record = await read_receipt(home, key)
        if record is None:
            return
        await _project_and_watch(authority, home, record)
        await _maybe_retry(authority, home, root / f'{key}.json', record)
        await write_receipt(home, record)
        remember_receipt(authority, home, record)


def relay_operation(connection, operation, params):
    authority, actor = connection.authority, connection.actor
    from gateway.session_authorities import require_serving, served_profile_name
    require_serving(authority)  # the outbox/roster/replies belong to the home's next owner
    home = authority_persistence(authority).scope.profile_dir
    name = served_profile_name(home)
    _home(authority, actor, name)
    if 'session:control' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    fields = {'roster': {'agents'}, 'outbox': set(), 'reply': {'id', 'reply', 'error', 'reason'}}
    if set(params) - fields[operation]:
        raise AuthorityRefusal('invalid_params')
    from tools.bot_relay import write_remote_roster, claim_pending_envelopes, write_reply
    if operation == 'roster':
        return {'count': write_remote_roster(home, params.get('agents'))}
    if operation == 'outbox':
        return {'envelopes': claim_pending_envelopes(home)}
    try:
        write_reply(home, params.get('id'), reply=params.get('reply', ''),
                    error=params.get('error', ''), reason=params.get('reason', ''))
    except ValueError as exc:
        raise AuthorityRefusal('admission_conflict') from exc
    return {'ok': True}


async def _migrate(authority, actor, home, root):
    # FIFO: a legacy ticket queued after an unresolved legacy pin waits for that pin's requeue. An
    # owner-state refusal below raises out of the pass, so nothing after the refused ticket runs.
    root, records, barrier = await _scan_owner_receipts(authority, home)
    await _migrate_records(authority, actor, home, root, records, barrier)


async def _migrate_records(authority, actor, home, root, records, barrier):
    legacy = [(path, record) for path, record in records
              if record and 'owner' in record and not record.get('admission_id')
              and record['status'] in {'queued', 'claimed'}
              and (barrier is None or _legacy_order(path, record) < barrier)]
    if not legacy:
        return
    ref, live, entry, title = await _target(authority, actor)
    target = entry.session_id
    def owns_ticket(pinned):
        store = authority_persistence(authority)
        with owner_snapshot(store):
            title.check(store)
            return same_delivery_owner(store, ref.session_id, target, pinned)

    for path, record in sorted(legacy, key=lambda item: _legacy_order(*item)):
        owner = record['owner']
        if owner['profile_home'] != str(home):
            continue
        if not await read_owner_version(owns_ticket, owner['session_id']):
            continue
        from hermes_cli.active_sessions import active_session_liveness_guard
        with active_session_liveness_guard(owner['session_id'], registry_home=home) as active:
            if active:
                raise AuthorityRefusal('runtime_coordination_required')
        if record['status'] == 'claimed':
            record.update(status='ambiguous', reason='unknown_execution')
            await write_receipt(home, record, expect='claimed')
            continue
        await _admit(authority, actor, home, root, _delivery_id(record['delivery_id']),
                     record['message'], ref, live, target, author=parse_turn_author(record.get('author')), legacy=record,
                     notification_category=record.get('notification_category', 'result'))


def _owned_recovery_target(store):
    with owner_snapshot(store):
        row = store.sessions.get_by_title('Bot Chat')
        if row is not None:
            target = store.sessions.get(store.lineage.tip(row.session_id))
            if target is not None and store.bindings.binding_marks(target.chat_id or target.session_id).policy:
                return target
        return None


async def recover_bot_deliveries(authority):
    """Rebuild derivative replies and queued legacy admissions at owner startup."""
    store = authority_persistence(authority)
    home = store.scope.profile_dir
    async with mailbox_lock(authority):
        root, records, barrier = await _scan_owner_receipts(authority, home)
        for path, record in records:
            if not record or record.get('profile_home') != str(home) or not record.get('admission_id'):
                continue
            if record.get('status') == 'settled':
                # Final: ``_result`` re-derives ``settled`` (a completed or steered admission, or its
                # completed retry; an aged-out admission keeps the receipt's own answer), it is never
                # retry-eligible and nothing watches it. Skipping it spares two whole-Bot-Chat
                # ``_admission_at`` scans per receipt that made startup quadratic in the mailbox.
                continue
            try:
                await _project_and_watch(authority, home, record)
                if record['status'] not in {'queued', 'claimed'}:
                    await _maybe_retry(authority, home, path, record)
            except AuthorityRefusal as exc:
                # One receipt the store cannot answer must not stop the owner (and, multiplexed, every
                # profile with it): log it and recover the rest. The next start reads it again (a
                # retry already pinned on it is then admitted once).
                logging.getLogger(__name__).error('Bot delivery %s not recovered: %s (%s)',
                                                  record.get('delivery_id'), exc.reason, path, exc_info=True)
                continue
            await write_receipt(home, record)
            remember_receipt(authority, home, record)
        target = await read_owner_version(_owned_recovery_target, store)
        if target is None:
            return  # Unowned history requires a native ticket, never the first remote sender.
        actor = SessionActor(target.user_id, authority.profile_id,
                          frozenset({'session:submit', 'session:read'}), 'bot-owner-recovery')
        # The lock still covers the scan, and projection above touched only admitted records.
        # Reuse the legacy tickets and their FIFO barrier from the same snapshot.
        await _migrate_records(authority, actor, home, root, records, barrier)


async def _project_and_watch(authority, home, record):
    """Register against the same pending state the worker observed."""
    sid = record['session_id']
    while True:
        live = authority.sessions.get(sid)
        sequence = live.event_stream.sequence if live is not None else None
        result = await asyncio.to_thread(_result, authority, record)
        if result['status'] not in {'queued', 'claimed'}:
            break
        # Settlement publishes before releasing waiters.
        # If it overtook the read, a new waiter could miss its only wakeup.
        if authority.sessions.get(sid) is not live or (live is not None and live.event_stream.sequence != sequence):
            continue
        _watch_reply(authority, home, record['delivery_id'], result.get('retry_admission_id') or result['admission_id'])
        break
    record.update(result)


def _watch_reply(authority, home, key, admission_id):
    watchers = getattr(authority, '_bot_reply_watchers', None)
    if watchers is None:
        watchers = authority._bot_reply_watchers = {}
    previous = watchers.get(key)
    if previous is not None and previous[0] == admission_id and not previous[2].done():
        return
    future = authority.waiters.setdefault(admission_id, asyncio.get_running_loop().create_future())
    task = asyncio.create_task(_record_reply(authority, home, key, future))
    watchers[key] = (admission_id, task, future)
    def done(finished):
        if watchers.get(key) == (admission_id, finished, future):
            watchers.pop(key, None)
    task.add_done_callback(done)
    track_receipt_task(authority, task)


async def deliver(connection, params):
    from gateway.session_runtime_workers import track_mutation
    from gateway.session_bot_state import bot_chat_state
    connection.authority._require_admission_open()
    answer = await asyncio.shield(track_mutation(connection.authority, _deliver(connection, params)))
    # Not part of the receipt (it is stale a second later): the sender's ack and its runner's replays.
    return {**answer, 'target_state': await bot_chat_state(connection.authority, answer['session_id'])}


def _require_same_delivery(record, actor, message, author, category):
    """A delivery id names one delivery: the same message, principal, author and category (the
    mailbox writer's identity), whether its receipt is admission-backed or refused."""
    from gateway.owner_identity import same_owner
    if (record['message'] != message or not same_owner(record['principal_id'], actor.subject)
            or record.get('author') != author
            or record.get('notification_category', 'result') != category):
        raise AuthorityRefusal('admission_conflict')


def _delivery_params(authority, actor, params):
    """``(home, key, message, author, category)`` of one ``deliver``/``settle`` request: the
    delivery's full identity, validated the same way for both verbs."""
    home = _home(authority, actor, params.get('profile'))
    if set(params) - {'id', 'profile', 'message', 'session_id', 'author', 'notification_category'}:
        raise AuthorityRefusal('invalid_params')
    from gateway.session_automation import automation_notification_metadata
    notification = automation_notification_metadata(params)
    category = notification.get('notification_category', 'result')
    try:
        key = _delivery_id(params.get('id'))
    except ValueError as exc:
        raise AuthorityRefusal('invalid_params') from exc
    message = params.get('message')
    # Main capped only a relayed bot DM (MESSAGE_MAX_CHARS + attribution headroom), at the relay
    # edge; a trusted producer's report (cron bot-chat, its deferred drain) carries no author and
    # was admitted whole, so it gets a resource bound only.
    limit = _BOT_DM_MAX_CHARS if params.get('author') is not None else _PRODUCER_MAX_CHARS
    if not isinstance(message, str) or not message.strip() or len(message) > limit:
        raise AuthorityRefusal('invalid_params')
    author = parse_turn_author(params.get('author'))
    if params.get('author') is not None and (not isinstance(params['author'], dict) or author is None):
        raise AuthorityRefusal('invalid_params')
    return home, key, message, author, category


def _refused_answer(record):
    return {k: record[k] for k in ('status', 'refused', 'delivery_id', 'profile_home', 'session_id',
                                   'message', 'reply', 'error', 'reason')}


async def _receipt_answer(authority, actor, home, record, identity, retry_path=None):
    """The answer an id's existing receipt gives, or None when it has none yet: an admitted id's
    published result (after its one retry when ``retry_path`` is given), or a terminal refusal
    (``refuse_pin``, ``settle``), which is the id's answer for good. Both check the identity."""
    if record is None or not (record.get('admission_id') or record.get('refused') is True):
        return None
    _require_same_delivery(record, actor, *identity)
    if not record.get('admission_id'):
        return _refused_answer(record)
    await authority.authorize_async(actor, SessionRef(authority.profile_id, record['session_id']), 'session:submit')
    if retry_path is not None:
        await _maybe_retry(authority, home, retry_path, record)
    return await _publish_result(authority, home, record)


async def _deliver(connection, params):
    authority, actor = connection.authority, connection.actor
    home, key, message, author, category = _delivery_params(authority, actor, params)
    identity = (message, author, category)
    authority._require_admission_open()
    async with mailbox_lock(authority):
        root, record = await read_receipt(home, key)
        path = root / f'{key}.json'
        answer = await _receipt_answer(authority, actor, home, record, identity, retry_path=path)
        if answer is not None:
            return answer
        try:
            # An existing unanswered receipt (a pre-admission pin) always takes the scan: it is
            # what withdraws a stale pin so this same-id resend admits.
            if record is not None or _legacy_scan_due(authority, home):
                await _migrate(authority, actor, home, root)
                _, record = await read_receipt(home, key)
                answer = await _receipt_answer(authority, actor, home, record, identity, retry_path=path)
                if answer is not None:
                    return answer
            if record is not None:
                raise AuthorityRefusal('unknown_execution')
            ref, live, entry, title = await _target(authority, actor)
            target = entry.session_id
            source = live.source
            pinned = params.get('session_id', target)

            def accepts_pin():
                store = authority_persistence(authority)
                with owner_snapshot(store):
                    title.check(store)
                    return same_delivery_owner(store, ref.session_id, target, pinned)

            accepted = await read_owner_version(accepts_pin)
            if authority.runner.session_store.cached_session_id(entry.session_key) != target:
                raise RouteAdvanced()
            if not accepted:
                raise AuthorityRefusal('admission_conflict')
            if authority.sessions.get(ref.session_id) is not live or live.source is not source or live.route != entry.session_key:
                raise AuthorityRefusal('not_found')
            return await _admit(authority, actor, home, root, key, message, ref, live, target, author=author,
                                notification_category=category)
        except AuthorityRefusal as exc:
            raise await _held_by_another_writer(home, key, exc) or exc


async def settle(connection, params):
    from gateway.session_authorities import require_serving
    from gateway.session_runtime_workers import track_mutation
    # Retirement joins tracked work but cannot fence a later write: receipts carry no epoch and
    # mailbox_lock is this authority's own, so a stale connection is refused before it schedules.
    require_serving(connection.authority)
    connection.authority._require_admission_open()
    return await asyncio.shield(track_mutation(connection.authority, _settle(connection, params)))


async def _settle(connection, params):
    """Finalize a delivery the sender was told may not have been admitted: under the mailbox lock
    every ``_admit`` holds, either settle the id as never sent or answer with what it already is.

    A ``deliver`` refusal marked ``admitted=False`` proves absence only while that request held
    the lock; a same-id attempt may admit right after. The sender calls this before it says "NOT
    sent": with no receipt and no admission row for ``bot:<id>``, a terminal ``refused`` receipt
    bound to the full identity is written, and every later ``deliver`` of the id answers with it
    instead of admitting. An admitted id gets its receipt; an in-flight pin stays unknown. Only the
    Bot DM tool calls this, so cron's same-id retries of a refusal are unchanged.

    The writer is not re-checked: it may release between the refusal and this call, and "nothing
    was admitted" is all that is serialized here. So the receipt claims only that, and any
    ``session:submit`` principal of the profile can settle an id it never delivered: the trust
    ``deliver`` already grants it over that id."""
    authority, actor = connection.authority, connection.actor
    home, key, message, author, category = _delivery_params(authority, actor, params)
    async with mailbox_lock(authority):
        _, record = await read_receipt(home, key)
        if record is None:
            record = await read_owner_version(_not_sent_record, authority, actor, home, key, message, author, category)
            await write_receipt(home, record)
            logging.getLogger(__name__).info('Bot Chat delivery %s settled as not sent (%s)', key, record['reason'])
        _require_same_delivery(record, actor, message, author, category)
        answer = await _receipt_answer(authority, actor, home, record, (message, author, category))
        if answer is None:
            raise AuthorityRefusal('unknown_execution')
        return answer


def _not_sent_record(authority, actor, home, key, message, author, category):
    """The never-admitted id's terminal receipt, in ``refuse_pin``'s shape. Refuses (unknown) when
    the FIFO holds a ``bot:<id>`` row anyway or there is no Bot Chat to name."""
    store = authority_persistence(authority)
    with owner_snapshot(store):
        admitted = store.admissions.match(request_id='bot:' + key)
        row = store.sessions.get_by_title('Bot Chat')
        if admitted or row is None:
            raise AuthorityRefusal('unknown_execution')
        from gateway.session_automation import automation_notification_metadata
        record = dict(delivery_id=key, profile_home=str(home), session_id=compression_owner(store, row.session_id) or row.session_id,
                      principal_id=actor.subject, message=message, status='failed', refused=True, reply='',
                      error='Settled as not sent after a session-writer refusal', reason=HELD_NOT_SENT)
    record.update(automation_notification_metadata({'notification_category': category}))
    if author is not None:
        record['author'] = dict(author)
    return record


async def _held_by_another_writer(home, key, exc):
    """The settleable form of a ``runtime_coordination_required`` refusal, or None.

    Another session writer holds the chat (a pre-authority Desktop backend's lease on a legacy Bot
    Chat, a live CLI). Nothing was admitted under this id when it still has no receipt: ``_admit``
    pins one before it admits and withdraws it only when nothing committed. That holds only while
    this request has the lock, so ``admitted=False`` is a hint, not the verdict: the sender asks
    ``settle`` before it reports a no-send. Any other refusal keeps its unknown outcome."""
    if exc.reason != HELD_NOT_SENT or (await read_receipt(home, key))[1] is not None:
        return None
    held = AuthorityRefusal(exc.reason, field='session_writer',
                            detail='another session writer holds the Bot Chat; nothing was admitted yet')
    held.admitted = False
    return held


async def _admit(authority, actor, home, root, key, message, ref, live, target, author=None, legacy=None,
                 notification_category='result'):
    from gateway.session_automation import automation_notification_metadata
    notification = automation_notification_metadata({'notification_category': notification_category})
    path = root / f'{key}.json'
    event = MessageEvent(text=message, source=live.source, internal=True,
        message_id='bot:' + key, metadata={'gateway_session_key': live.route,
                                         'gateway_session_id': target, 'gateway_fifo_id': ref.session_id})
    event.metadata.update(notification)
    if author is not None:
        event.metadata['turn_author'] = dict(author)
    # Pin the logical admission owner before committing. A process death in this
    # two-store window leaves an explicit unknown record, never a new target.
    record = dict(legacy or {}, delivery_id=key, profile_home=str(home), session_id=ref.session_id,
        principal_id=actor.subject, message=message, status='ambiguous')
    record.update(notification)
    if 'session:operator' in actor.capabilities:
        record['operator'] = True  # admitted on operator access: its one retry keeps it (``_maybe_retry``)
    if author is not None:
        record['author'] = dict(author)
    # Preserve a foreign cancellation or claim that won after our legacy scan.
    if not await write_receipt(home, record, expect=(legacy or {}).get('status')):
        if legacy is not None:
            return None
        raise AuthorityRefusal('admission_conflict')
    try:
        receipt = await authority.admit_automation(authority.runner._adapter_for_source(live.source), event, 'bot:' + key)
    except AuthorityRefusal as exc:
        if await asyncio.to_thread(_admission_at, authority, ref.session_id, 'bot:' + key) is not None:
            raise  # committed after all: the pin stays the explicit unknown record
        if isinstance(exc, DifferentRouteOwner):
            await refuse_pin(home, key)
        elif legacy is None:
            # No admission exists and no different owner was established: resolve again on resend.
            await withdraw_pin(home, key)
        raise
    record.update(status='canonical', admission_id=receipt.admission_id)
    await _project_and_watch(authority, home, record)
    if record['status'] not in {'queued', 'claimed'}:
        await _maybe_retry(authority, home, path, record)
    return await _publish_result(authority, home, record)


async def _publish_result(authority, home, record):
    """Publish the delivery's projection and answer with exactly that projection. The write is
    off-loop, so the admission may settle while it runs; re-deriving the answer afterwards would
    hand the sender a reply the receipt file does not hold yet (the reply watcher publishes it
    once this delivery releases the mailbox lock)."""
    result = await asyncio.to_thread(_delivery_result, authority, record)
    record.update(result)
    await write_receipt(home, record)
    remember_receipt(authority, home, record)
    return result
