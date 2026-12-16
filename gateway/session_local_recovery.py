"""Restore only private, profile-bound local policy into the existing authority."""
import asyncio
import contextlib
import json
import logging

from gateway.config import Platform
from gateway.session import SessionEntry, SessionSource
from gateway.session_contract import SessionRef
from gateway.session_route_retry import RouteAdvanced, read_stable_route
from gateway.session_persistence import routing_lock, authority_persistence, owner_snapshot, same_compression_owner
from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal


def local_adapter_map(authority):
    """The adapter map a LOCAL session of *authority* lives in: ``runner.adapters`` for the launch
    profile, ``runner._profile_adapters[name]`` for a served secondary (its routed home, so
    ``_adapter_for_source`` / ``_adapters_for_profile`` resolve the right transport)."""
    runner = authority.runner
    registry = getattr(runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is None:
        return runner.adapters
    profile_adapters = getattr(runner, '_profile_adapters', None)
    if profile_adapters is None:
        profile_adapters = runner._profile_adapters = {}
    return profile_adapters.setdefault(name, {})


def local_adapter(authority):
    """The LOCAL adapter *authority*'s local sessions, and the conversations its chats moved past
    (gateway/session_detached.py), deliver through: created on first use."""
    adapters = local_adapter_map(authority)
    if (adapter := adapters.get(Platform.LOCAL)) is None:
        from gateway.session_local import LocalSessionAdapter
        adapter = adapters[Platform.LOCAL] = LocalSessionAdapter(authority)
    return adapter


def local_source(authority, chat_id, user_id):
    """LOCAL SessionSource for a session owned by *authority*. A served secondary's local sessions
    carry its profile so ``build_session_key`` namespaces them (``agent:<name>:local:...``) and the
    SessionStore writes their rows to that profile's ``state.db``, not the launch store."""
    source = SessionSource(platform=Platform.LOCAL, chat_id=chat_id, user_id=user_id, chat_type='dm')
    registry = getattr(authority.runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is not None:
        source.profile = name
    return source


def _refused_check(exc):
    """``<reason[field: detail] at <function>:<line>``: where a receipt check raised, and why, followed
    through every chained ``__cause__`` (``restore_policy`` and ``local_receipt`` wrap the check
    that failed into a bare ``storage_unavailable``). A refusal that names its field shows it here,
    so the log identifies the check rather than only its line (#148540)."""
    import traceback
    frames = traceback.extract_tb(exc.__traceback__)
    cause = exc.reason if isinstance(exc, AuthorityRefusal) else f'{type(exc).__name__}: {exc}'
    if isinstance(exc, AuthorityRefusal) and exc.field:
        cause += f'[{exc.field}]' + (f': {exc.detail}' if exc.detail else '')
    where = f' at {frames[-1].name}:{frames[-1].lineno}' if frames else ''
    chained = f', caused by {_refused_check(exc.__cause__)}' if exc.__cause__ is not None else ''
    return f'{cause}{where}{chained}'


class _ReceiptRefused(AuthorityRefusal):
    """A refused receipt ``restore_local_session`` already logged with its failing check."""


class _CatchUpPending(AuthorityRefusal):
    """The receipt's compression catch-up is committing in a worker; this restore is refused."""


def _stored_receipt(authority, sid):
    """*sid*'s stored creation receipt as a dict (``legacy_session_id`` only on an adopted legacy row)."""
    binding = authority_persistence(authority).bindings.receipt(sid)
    receipt = {'profile_id': binding.profile_id, 'principal_id': binding.principal_id, 'request_id': binding.request_id,
               'session_id': binding.session_id, 'route': binding.route, 'entry': binding.entry,
               'policy': binding.policy, 'lineage': list(binding.lineage)}
    if binding.legacy_session_id is not None:
        receipt['legacy_session_id'] = binding.legacy_session_id
    return receipt


def _checked_entry(authority, receipt, source, route):
    """*receipt*'s entry, once its route, origin and stored identity are this authority's."""
    if receipt['route'] != route:
        raise ValueError('route mismatch')
    entry = SessionEntry.from_dict(receipt['entry'])
    # Older local receipts omitted the served profile from the origin. The receipt's
    # route already matched this authority; fill only that absent field,
    # never accept an explicitly different profile or change the durable route.
    if 'profile' not in receipt['entry']['origin']:
        entry.origin.profile = source.profile
    if (entry.session_key != route
            or entry.origin.to_dict() != source.to_dict()):
        raise ValueError('entry mismatch')
    row = authority_persistence(authority).sessions.get(entry.session_id)
    if row is None or (row.session_key, row.chat_id, row.user_id) != (route, source.chat_id, source.user_id):
        raise ValueError('stored identity mismatch')
    return entry


def owned_receipt(authority, sid):
    """*sid*'s stored receipt with its LOCAL source, route and entry, once all are this owner's.

    The receipt's ``profile_id`` is the home path that minted it, kept as stored: the session id
    hashes it (``local_session_id``; a legacy-adopted receipt is bound by its route alone), so a
    store that moved with its profile (another machine, a moved home) still owns its rows. Its
    owner is this store; the route namespace binds the profile."""
    receipt = _stored_receipt(authority, sid)
    chat_id = (receipt['legacy_session_id'] if 'legacy_session_id' in receipt else
               local_session_id(receipt['profile_id'], receipt['principal_id'], receipt['request_id']))
    if receipt['session_id'] != sid or sid != chat_id:
        raise ValueError('identity mismatch')
    source = local_source(authority, chat_id, receipt['principal_id'])
    route = authority.runner.session_store._generate_session_key(source)
    return receipt, source, route, _checked_entry(authority, receipt, source, route)


def restorable_receipt(authority, sid):
    """*sid*'s receipt and entry once ``restore_local_session``'s checks on the stored receipt pass,
    judged read-only: ``owned_receipt`` plus the stored policy and lineage. A compression catch-up
    still to adopt is judged as the restore would commit it (``bindings.restorable``)."""
    from gateway.session_local_adoption import _binding
    from gateway.session_policy import restore_policy
    with owner_snapshot(authority_persistence(authority)):
        receipt, source, route, entry = owned_receipt(authority, sid)
        restore_policy(receipt['policy'])
        judged = authority_persistence(authority).bindings.restorable(_binding(receipt))
        if judged.current_target == receipt['entry']['session_id']:
            return receipt, entry
        receipt = dict(receipt, entry=dict(judged.entry), lineage=list(judged.lineage))
        return receipt, _checked_entry(authority, receipt, source, route)


def _stray_route_target(authority, receipt, session_id):
    """*session_id* is a replacement the SessionStore's stale-route self-heal minted on this local
    route before #140642: outside the receipt's lineage, never admitted, no transcript. The receipt
    is the route's truth, so restoring it drops that entry instead of refusing the conversation
    forever (``admission_conflict`` on every resume). Anything with history or ledger rows still
    refuses: it is not provably a stray."""
    if not session_id or session_id in receipt.get('lineage', [receipt['session_id']]):
        return False
    if authority_persistence(authority).bindings.target_has_history(session_id):
        return False
    logging.getLogger(__name__).warning(
        'Local route for %s named an empty replacement %s outside its lineage; restoring the receipt target',
        receipt['session_id'], session_id)
    return True


def prepare_local_session(authority, sid, *, catch_up=True):
    """Blocking receipt validation, with no live-session publication.

    Startup uses ``catch_up=False``: any intervening compression is handed back to the
    coordinator, never adopted as an untracked write merely because this is a worker.
    """
    from gateway.session_policy import restore_policy
    try:
        from gateway.session_local_adoption import _adopt, _binding, on_owner_loop, schedule_adoption
        store = authority_persistence(authority)
        with owner_snapshot(store):
            receipt, source, route, entry = owned_receipt(authority, sid)
            policy = restore_policy(receipt['policy'])
            binding = _binding(receipt)
            if not store.bindings.compression_adoptable(binding):
                store.bindings.validate_lineage(binding)
                return receipt, source, route, entry, policy
        # Adoption is a conditional write; validate the committed binding in a fresh read.
        if not catch_up:
            raise _CatchUpPending('storage_unavailable')
        if on_owner_loop():
            schedule_adoption(authority, sid, receipt)
            raise _CatchUpPending('storage_unavailable')
        _adopt(authority, sid, receipt)
        return prepare_local_session(authority, sid, catch_up=False)
    except (RouteAdvanced, _CatchUpPending):
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # The client only sees the bounded code: gateway.log names the check that refused (#140099).
        logging.getLogger(__name__).warning('Local session %s receipt refused: %s', sid, _refused_check(exc))
        if isinstance(exc, AuthorityRefusal):
            raise _ReceiptRefused(exc.reason, field=exc.field, detail=exc.detail) from exc
        raise _ReceiptRefused('storage_unavailable') from exc


def restore_local_session(authority, sid):
    """Synchronous clients can initialize a cold store before publishing the receipt."""
    from gateway.session_persistence import require_routing_worker
    require_routing_worker(getattr(authority.runner, '_gateway_loop', None))
    store = authority.runner.session_store
    if not store._loaded:
        require_routing_worker(getattr(store, '_routing_owner_loop', None))
        store._ensure_loaded()
    return restore_loaded_local_session(authority, sid)


def restore_loaded_local_session(authority, sid):
    """Project a receipt against the index prepared during async owner initialization."""
    if not authority.runner.session_store._loaded:
        from gateway.session_persistence import GatewayLoopRoutingWrite
        raise GatewayLoopRoutingWrite("local session publication requires a loaded routing index")
    prepared = prepare_local_session(authority, sid)
    return publish_local_session(authority, sid, prepared)


async def restore_local_session_async(authority, sid):
    return await read_stable_route(restore_local_session_once, authority, sid, authority.sessions.get(sid))


@contextlib.contextmanager
def _route_write(store):
    with store._candidate_gate, routing_lock(store):
        yield


def prepare_local_route(authority, sid):
    """Prepare a binding and the route sample that publication must still match."""
    from gateway.session_local_startup import _route_snapshot
    store = authority.runner.session_store
    # A local DM's route is keyed by its chat ID, including for legacy-adopted receipts.
    route = store._generate_session_key(local_source(authority, sid, None))
    with store._candidate_gate, routing_lock(store):
        store._ensure_loaded_locked()
        snapshot = _route_snapshot(store, route)
    with owner_snapshot(authority_persistence(authority)):
        item = prepare_local_session(authority, sid, catch_up=False)
        receipt, _, validated_route, entry, _ = item
        if validated_route != route:
            raise RouteAdvanced()
        if (snapshot and snapshot[0] != entry.session_id and snapshot[0] not in receipt.get('lineage', [sid])
                and same_compression_owner(authority_persistence(authority), snapshot[0], entry.session_id)):
            raise RouteAdvanced()
        stray = bool(snapshot and snapshot[0] != entry.session_id
                     and _stray_route_target(authority, receipt, snapshot[0]))
    return item, (snapshot, stray)


async def restore_local_session_once(authority, sid, prior):
    """One binding/route read within the caller's retry budget."""
    from gateway.session_local_adoption import adopt_before_restore
    from gateway.session_local_startup import _route_snapshot

    store = authority.runner.session_store

    try:
        item, proof = await asyncio.to_thread(prepare_local_route, authority, sid)
    except _CatchUpPending:
        if not await adopt_before_restore(authority, sid):
            raise
        raise RouteAdvanced()
    if authority.retiring or authority.retired or (prior is not None and authority.sessions.get(sid) is not prior):
        raise AuthorityRefusal('runtime_draining')
    if not store._candidate_gate.acquire(blocking=False):
        raise RouteAdvanced()
    try:
        if store._lock.acquire(blocking=False):
            try:
                if _route_snapshot(store, item[2]) == proof[0]:
                    return publish_local_session(authority, sid, item, route_proof=proof)
            finally:
                store._lock.release()
    finally:
        store._candidate_gate.release()
    raise RouteAdvanced()


def publish_local_session(authority, sid, prepared, *, route_proof=None):
    """Publish on the owner loop. Startup supplies a locked, read-only route proof."""
    from gateway.session_authority import LiveSession
    from gateway.session_local import LocalSessionAdapter
    receipt, source, route, entry, policy = prepared
    chat_id, target, store = source.chat_id, entry.session_id, authority.runner.session_store
    adapter = local_adapter(authority)
    if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
        raise AuthorityRefusal('runtime_draining')
    live = authority.sessions.get(sid)
    from gateway.session_history_mount import is_history_mount
    if live is None or is_history_mount(live):
        source = adapter.kept_source(source)
        with _route_write(store) if route_proof is None else contextlib.nullcontext():
            if route_proof is None:
                store._refresh_loaded_routing_locked()
            current = store._entries.get(route)
            if current is not None and current.session_id != target and current.session_id not in receipt.get('lineage', [sid]):
                if not (_stray_route_target(authority, receipt, current.session_id)
                        if route_proof is None else route_proof[1]):
                    raise AuthorityRefusal('admission_conflict')
                current = None
            # The receipt captures creation, while the routed entry also contains later committed fields.
            if current is not None and current.session_id == target:
                entry = current
            elif current is not None:
                entry.yolo = current.yolo
            entry.origin = source
            store._entries[route] = entry
        adapter.policies[chat_id] = policy
        if live is None:
            authority.sessions[sid] = LiveSession(source, route)
            authority.retired_local.discard(sid)  # back in memory (session_retirement)
        else:
            # A read-only view opened before the adoption (a metadata read, another viewer) becomes the
            # adopted conversation in place, so its viewers keep their subscriptions (as restore_api_session).
            live.source, live.route = source, route
        adapter.register_source(source)
    elif (not adapter.authorize_source(live.source)
          or live.source.to_dict() != source.to_dict()
          or adapter.policies.get(chat_id) != policy):
        raise AuthorityRefusal('storage_unavailable')
    elif _route_already_restored(store, route, target, receipt.get('lineage', [sid])):
        pass  # every claim of a live session lands here: no write, so no wait on the store lock
    else:
        with _route_write(store) if route_proof is None else contextlib.nullcontext():
            current = store._entry_locked(route) if route_proof is None else store._entries.get(route)
            if current is None:
                # A route the loaded store cannot see (an older release's scope, a pruned row) is the
                # receipt's to rebuild, as on a cold restore: refusing wedges every claim until a restart.
                entry.origin = source
                store._entries[route] = entry
            elif (current.session_id not in receipt.get('lineage', [sid])
                    and not (_stray_route_target(authority, receipt, current.session_id)
                             if route_proof is None else route_proof[1])):
                raise AuthorityRefusal('admission_conflict')
            else:
                current.session_id = target
    return SessionRef(authority.profile_id, sid)


def _route_already_restored(store, route, target, lineage):
    """The loaded route already names *target*, a lineage member: the locked branch would only
    re-assign the same id. Read without ``store._lock`` (one dict lookup, atomic under the GIL),
    because worker threads hold that lock across state.db writes and the restore runs on the loop.
    Any other shape takes the lock and is re-checked there."""
    current = store._entries.get(route)
    return current is not None and current.session_id == target and target in lineage


def current_transcript_target(authority, ref):
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return authority.physical_target(ref)


def transcript_target(authority, ref):
    """The current physical transcript of logical *ref* (a local receipt's entry, else the tip)."""
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        restore_loaded_local_session(authority, ref.session_id)
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return authority.physical_target(ref)


async def validate_transcript_route(authority, ref):
    live = authority.sessions.get(ref.session_id)
    if live is not None and live.source is not None and live.source.platform == Platform.LOCAL:
        try:
            await restore_local_session_async(authority, ref.session_id)
        except AuthorityRefusal:
            if await asyncio.to_thread(authority_persistence(authority).sessions.get, ref.session_id) is None:
                raise AuthorityRefusal('not_found') from None
            raise


# A resume reply's rows reach Ink twice (``messages`` and ``display_messages``). Archived rows are display-only
# and fill only what the live rows leave of this budget, so they keep the reply well under the gateway clients'
# 8 MiB WebSocket frame cap (``hermes_cli/gateway_client.py``) and never push a reply main could send past it.
# Live rows are never dropped.
RESUME_HISTORY_BYTES = 3 * 1024 * 1024


def _live_rows(store, target):
    """The live transcript of physical *target* as replay dicts, each with its ``_row_id``."""
    from persistence.conversation.messages import ConversationRequest
    return [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(include_row_ids=True))]


def display_rows(store, target):
    """``(live row ids, display rows, truncated)`` of physical *target*, the live ids read first
    (``local_history``'s fence). The display rows are the compression lineage as main's resume and the
    REST transcript show it: every live row, and the newest compaction-archived rows that fit what the
    live rows leave of ``RESUME_HISTORY_BYTES`` (``truncated`` when older ones were left out). A lineage
    over the resume cap shows only the live rows."""
    from persistence.conversation.messages import ConversationRequest, ResumeTooLarge, TranscriptView
    from storage_limits import resolved_max_resume_messages
    live_rows = _live_rows(store, target)
    live = {row['_row_id'] for row in live_rows}
    try:
        store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
    except ResumeTooLarge:
        return live, [], False
    kept, truncated = _fit_archive(live_rows, [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True))])
    return live, kept, truncated


def _fit_archive(live_rows, display):
    """``(display rows kept, truncated)``: every live row of *display*, and its newest archived rows that fit
    what *live_rows* leave of ``RESUME_HISTORY_BYTES``."""
    live = {row['_row_id'] for row in live_rows}
    kept, used, truncated = [], sum(len(json.dumps(row, default=str)) for row in live_rows), False
    for row in reversed(display):
        if row['_row_id'] not in live:
            used += len(json.dumps(row, default=str))
            truncated = truncated or used > RESUME_HISTORY_BYTES
            if truncated:
                continue
        kept.append(row)
    return kept[::-1], truncated


async def transcript_target_async(authority, ref):
    sid = ref.session_id
    live = authority.sessions.get(sid)
    if live is None:
        raise AuthorityRefusal('not_found')
    store = authority_persistence(authority)
    try:
        if live.source is not None and live.source.platform == Platform.LOCAL:
            await restore_local_session_async(authority, sid)
            receipt = await asyncio.to_thread(store.bindings.receipt, sid)
            target = receipt.current_target
        else:
            target = await asyncio.to_thread(authority.physical_target, ref)
    except AuthorityRefusal:
        # A delete can commit before the owner loop retires the live entry.
        if await asyncio.to_thread(store.sessions.get, sid) is None:
            raise AuthorityRefusal('not_found') from None
        raise
    if authority.sessions.get(sid) is not live:
        raise AuthorityRefusal('not_found')
    return target


async def prepare_history(authority, ref):
    """``local_history``'s lineage read, off the owner loop; the locked part re-reads only the live tip."""
    target = await transcript_target_async(authority, ref)
    return target, await asyncio.to_thread(display_rows, authority_persistence(authority), target)


def omitted_history_state(store, target):
    """``(todo_state, message_count)`` of a resume that omits its transcript: the physical *target*'s stored
    count and its todo plan, read through the storage handle *store*. Skips the display-row lineage read; the
    todo lookup still walks the lineage's todo rows (removed ones included, so an undone plan stays gone)."""
    from tui_gateway.tool_progress import _todo_state_from_db
    row = store.sessions.get(target)
    if row is None:  # deleted since the attach resolved it
        raise AuthorityRefusal('not_found')
    return _todo_state_from_db(store, target), int(row.message_count or 0)


def _merge_live_in_stored_order(display, live):
    """The live rows in stored (``row_id``) order, each archived display row placed before the live
    row it preceded in display order.

    Display deduplication keeps a carried message at its FIRST copy's position, so after a rotated
    compression the copied tail sits before the new summary. Clients take the live rows of a resume
    as the transcript (the CLI's ``conversation_history``, ``/undo``'s prefix, rollback, ACP replay),
    so the live subsequence must be the stored one; archived rows only anchor between live rows."""
    current = {row['_row_id'] for row in live}
    groups, pending, shown = [], [], 0
    for row in display:
        if row['_row_id'] in current:
            groups.append(pending)
            pending, shown = [], shown + 1
        else:
            pending.append({**row, 'archived': True})
    shown_ids = {row['_row_id'] for row in display} & current
    rows, seen = [], 0
    for row in sorted(live, key=lambda r: r['_row_id']):
        if row['_row_id'] in shown_ids:
            rows.extend(groups[seen])
            seen += 1
        rows.append(row)
    return rows + pending


def local_history(authority, ref, prepared=None):
    """Display history of logical *ref*: every stored row the user saw, in display order.

    A row outside the current physical transcript's active set (summarized away by a compression)
    carries ``archived: true``: it is shown, never live, so no undo, retry or rewind may target it.
    The rows without it are exactly the live transcript's, so a client choosing among live rows sees
    what it saw before. That includes a micro-compaction merge (``display_metadata.model_only``): its
    originals are the archived rows renderers show, so renderers skip the merge itself.

    Each row carries its durable ``messages.id`` as ``row_id`` (the ``TranscriptMessage`` field
    Desktop hydration and the legacy ``session.history`` already use): a ``session.mutate`` rewind
    addresses its ``target_message_id`` by it, so a snapshot without it leaves no way to undo/retry.
    *prepared* (``prepare_history``) is kept while every row it read as live still is; a rewind or
    compaction since then re-reads the lineage here. When the byte budget left older archived rows out
    (``display_rows``), the first row carries ``archived_truncated: true``.
    """
    return history_at_target(authority_persistence(authority), transcript_target(authority, ref), prepared)


def history_at_target(store, target, prepared):
    read_live, display, truncated = (prepared[1] if prepared is not None and prepared[0] == target
                                     else display_rows(store, target))
    live = _live_rows(store, target)
    live_ids = {row['_row_id'] for row in live}
    if not read_live <= live_ids:
        read_live, display, truncated = display_rows(store, target)
        live = _live_rows(store, target)
    elif live_ids - read_live:
        # Rows appended since the prepare count against the archive budget too (no lineage re-read).
        display, cut = _fit_archive(live, display)
        truncated = truncated or cut
    rows = [{**{k: v for k, v in row.items() if k != '_row_id'}, 'row_id': row['_row_id']}
            for row in _merge_live_in_stored_order(display, live)]
    if truncated and rows:
        rows[0]['archived_truncated'] = True  # earlier archived history was left out (the byte budget)
    return rows


def reopen_local_session(authority, ref):
    """The first admitted turn makes a finalized local session live again (#85303).

    Mounting (``session.resume``) is a read and leaves ``ended_at``/``end_reason`` alone; the drain
    calls this after the turn's local preflight, before execution routes it. A TUI shutdown / WS
    disconnect / idle eviction stamps ``end_reason`` on the physical row. ``SessionStore`` reads any
    stamped row as a stale route (#54878) and, since those reasons are not recoverable, answers the
    turn with a FRESH session — the client keeps waiting on an id that never emits again. The classic
    surfaces clear the stamp on the first real turn (tui_gateway ``_reopen_if_finalized``); the
    authority must too. Only the lineage tip is reopened: a
    compression parent or reset predecessor is never the physical target.
    """
    live = authority.sessions.get(ref.session_id)
    if live is None or live.source is None or live.source.platform != Platform.LOCAL:
        return
    store = authority_persistence(authority)
    target = store.bindings.receipt(ref.session_id).current_target
    row = store.sessions.get(target)
    if row is not None and row.end_reason is not None:
        store.sessions.reopen(target)


def _new_reset_entry(old_entry, session_id, now, display_name):
    return SessionEntry(old_entry.session_key, session_id, now, now,
        origin=old_entry.origin, platform=old_entry.platform, chat_type=old_entry.chat_type,
        display_name=display_name if display_name is not None else old_entry.display_name,
        is_fresh_reset=True)


def reset_local_session(store, old_entry, session_id, now, display_name):
    # The caller holds the candidate gate through commit and publication.
    with store._lock:
        entry = _new_reset_entry(old_entry, session_id, now, display_name)
        generation = store._next_routing_generation_locked()
    handle = store._persistence_for_key(old_entry.session_key)
    epochs = getattr(store, '_local_authority_epochs', None) or {}
    epoch = (epochs.get(handle.scope.hermes_home_key, store._local_authority_epoch) if handle is not None
             else store._local_authority_epoch)
    data = entry.to_dict()
    encoded = json.dumps(data)
    with store._upsert_lock(generation):
        handle.bindings.reset_target(epoch=epoch, parent_session_id=old_entry.session_id, entry=data)
        # An older snapshot arriving after this receipt transaction must keep its new routing target.
        store._lazy("_fast_persisted_entries", dict)[entry.session_key] = (generation, encoded)
    with store._lock:
        store._entries[old_entry.session_key] = entry
    return entry


def reset_exhausted_local_session(authority, store, route, exhausted, owner):
    """Publish the replacement route only after its reset and queue transfer commit together."""
    from gateway.session_lifecycle import _new_session_id, _now
    handle = authority_persistence(authority)
    with store._candidate_gate, routing_lock(store):
        old = store._entry_locked(route)
        if old is None:
            return None, []
        lineage = tuple(handle.lineage.lineage(exhausted))
        if old.session_id not in lineage or old.origin is None or old.origin.chat_id != owner.session_id:
            raise AuthorityRefusal('admission_conflict')
        now = _now()
        entry = _new_reset_entry(old, _new_session_id(now), now, None)
        changed = handle.bindings.reset_exhausted_target(epoch=authority.epoch, parent_session_id=old.session_id,
                                                        entry=entry.to_dict(), transfer_from=lineage)
        store._entries[route] = entry
        return entry, changed


def _missing_completion_route(runner, session_key):
    """Background work that outlived its local session reports after a restart: boot left that ended
    session unrestored, so restore it first, as ``authorize`` does on a viewer's first touch, and its
    completion is noted on it as before. Anything else is left to the delivery's own checks."""
    from gateway.run import _parse_session_key
    from gateway.session_authorities import active_authority
    authority, parsed = active_authority(runner), _parse_session_key(session_key) or {}
    if authority is None or parsed.get('platform') != Platform.LOCAL.value or parsed['chat_id'] in authority.sessions:
        return
    return authority, parsed['chat_id']


def restore_completion_route(runner, session_key):
    missing = _missing_completion_route(runner, session_key)
    if missing:
        with contextlib.suppress(AuthorityRefusal):
            restore_local_session(*missing)


async def restore_completion_route_async(runner, session_key):
    missing = _missing_completion_route(runner, session_key)
    if missing:
        with contextlib.suppress(AuthorityRefusal):
            await restore_local_session_async(*missing)


def _messaging_lanes():
    """Every source label ``_messaging_platform`` names a messaging lane for: the platform values and the
    bundled (by directory and manifest name) and registered plugin platforms."""
    from gateway.platform_registry import platform_registry
    from gateway.session_route_recovery import _messaging_platform
    names, aliases = Platform._scan_bundled_plugin_platforms()
    labels = {platform.value for platform in Platform} | names | set(aliases) | platform_registry.registered_names()
    return frozenset(label for label in labels if _messaging_platform(label) is not None)


def release_handed_off_receipts(store, *, epoch):
    """Boot heal for #143286: an older build's ``/handoff`` (or a platform ``/resume``) moved a local
    session onto a messaging lane but kept its local receipt, so every open, pin or rename refused it
    (``stored identity mismatch``) and its title never resolved. Retire each such receipt, so the row
    restores from its route like any other platform session, and move the rest of its conversation
    there with it. Only receipts whose CURRENT target a messaging lane now holds: any other refused
    receipt stays as it is, logged when it is touched. *store* is the storage interface handle."""
    for owner, (target, source) in store.bindings.release_handed_off_receipts(epoch=epoch, lanes=_messaging_lanes()).items():
        logging.getLogger(__name__).info(
            'Local session %s was handed off to %s (row %s); released its local receipt', owner, source, target)


def local_receipt_ids(authority):
    """The receipts boot restores: an open row (or one compressed away, for its catch-up), unsettled input
    or a stored close. An ended session keeps its receipt and stays resumable; ``authorize`` restores it
    on first touch, so the live registry no longer grows with every session ever opened (#143547 LC-36)."""
    return authority_persistence(authority).bindings.boot_session_ids()


def recover_local_sessions(authority, *, schedule=False):
    orphans = []
    for sid in local_receipt_ids(authority):
        try:
            ref = restore_local_session(authority, sid)
            from gateway.session_authority import OWNER_RESTART
            pending = authority_persistence(authority).admissions.list(session_id=sid)
            # An owed owner-restart result (boot could not publish it) is no person's to resolve:
            # the drain settles it once published (``settle_unattended_unknown``). Any other unknown
            # row pauses the drain until its user's Discard.
            if any(row.status == 'unknown' and row.outcome != OWNER_RESTART for row in pending):
                continue
            if schedule and pending:
                authority._schedule(ref)
            if any(row.status == 'unknown' for row in pending):
                continue  # an owed owner-restart result: not an orphan to close before it is published
            orphans.append(sid)
        except (_ReceiptRefused, _CatchUpPending):
            continue  # logged: the check that refused it, or the catch-up handed to a worker
        except AuthorityRefusal as exc:
            logging.getLogger(__name__).warning('Local session %s paused: %s', sid, _refused_check(exc))
    if schedule:
        # A last-viewer close the previous owner stopped before completing (#134889 LC-6b).
        from gateway.session_viewer_close import rearm_persisted_closes, settle_viewer_close
        from gateway.session_runtime_workers import track_mutation
        for sid in rearm_persisted_closes(authority):
            authority._schedule(SessionRef(authority.profile_id, sid))
            if any(row.status == 'unknown' for row in authority_persistence(authority).admissions.list(session_id=sid)):
                # A hard-killed owner's turn: the drain pauses on it, so the close resolves it.
                track_mutation(authority, settle_viewer_close(authority, sid))
        from gateway.session_viewer_close import arm_startup_orphan_closes
        arm_startup_orphan_closes(authority, orphans)
