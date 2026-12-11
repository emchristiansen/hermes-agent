"""A held persistence read must leave the gateway loop free to service callbacks."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.platforms.webhook_ingress import recover_webhook_finalizations
from gateway.session_bot import deliver, recover_bot_deliveries
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from tests.gateway import test_session_bot_target_lifecycle as lifecycle
from tests.gateway.test_webhook_finalization_recovery import settled_before_finalizer


bot = lifecycle.bot


def hold_until_loop_callback(monkeypatch, reader, method, *, when=None):
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    original = getattr(type(reader), method)
    observed = threading.Event()

    def held(self, *args, **kwargs):
        if when is not None and not when(**kwargs):
            return original(self, *args, **kwargs)
        release = threading.Event()
        loop.call_soon_threadsafe(release.set)
        assert threading.get_ident() != owner, f"{method} blocked the owner loop"
        assert release.wait(60), f"owner loop never released {method}"
        observed.set()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(reader), method, held)
    return observed


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['deliver', 'recover', 'list'])
async def test_outer_title_reads_serve_loop_callbacks(bot, monkeypatch, operation):
    from gateway.session_bot import _target

    ref, _, _, _ = await _target(bot.authority, bot.owner)
    connection = SimpleNamespace(authority=bot.authority, actor=bot.owner)
    store = bot.authority.persistence
    sessions = store.sessions
    if operation == 'list':
        reads = [hold_until_loop_callback(monkeypatch, sessions, name) for name in ('get', 'resolve_by_title')]
        result = await AuthorityConnection.list_sessions(connection, None, {'title': 'Bot Chat'})
        assert [row['session_id'] for row in result['sessions']] == [ref.session_id]
    elif operation == 'recover':
        reads = [hold_until_loop_callback(monkeypatch, repo, method) for repo, method in (
            (sessions, 'get_by_title'), (store.lineage, 'tip'), (sessions, 'get'), (store.bindings, 'binding_marks'))]
        await recover_bot_deliveries(bot.authority)
    else:
        reads = [hold_until_loop_callback(monkeypatch, sessions, 'get_by_title')]
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await deliver(connection, {'profile': 'default', 'id': 'b' * 32,
                                      'message': 'hello', 'session_id': 'different-session'})
    assert all(read.is_set() for read in reads)


@pytest.mark.asyncio
async def test_cold_webhook_route_serves_loop_callback(monkeypatch):
    async with settled_before_finalizer() as (_, _, _, runner, authority, row):
        store = runner.session_store
        with store._lock:
            store._loaded = False
            store._entries.clear()
        read = hold_until_loop_callback(monkeypatch, store._routing_persistence.routing, 'load_routing_entries')
        admission = hold_until_loop_callback(monkeypatch, authority.persistence.admissions, 'get')
        assert await recover_webhook_finalizations(authority) == {row['target_session_id']: 'finalized'}
        assert read.is_set() and admission.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['deliver', 'recover'])
async def test_unsettled_receipt_reads_serve_callbacks(bot, monkeypatch, operation):
    from gateway.session_bot import _target

    ref, _, _, _ = await _target(bot.authority, bot.owner)
    monkeypatch.setattr(bot.authority, '_schedule', lambda ref: None)
    connection = SimpleNamespace(authority=bot.authority, actor=bot.owner)
    params = {'profile': 'default', 'id': 'b' * 32, 'message': 'hello'}
    admissions = bot.authority.persistence.admissions
    try:
        first = await deliver(connection, params)
        assert first['status'] == 'queued'
        match = hold_until_loop_callback(monkeypatch, admissions, 'match')
        if operation == 'deliver':
            pending = hold_until_loop_callback(monkeypatch, admissions, 'list')
            replay = await deliver(connection, params)
            assert replay['session_id'] == ref.session_id and replay['target_state'] == 'idle'
            assert pending.is_set()
        else:
            await recover_bot_deliveries(bot.authority)
        assert match.is_set()
    finally:
        tasks = list(getattr(bot.authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_new_route_wins_while_previous_lineage_read_is_held(monkeypatch):
    from gateway.session_detached import watch_routes
    from tests.fixtures.storage_seed import seed_session

    async with settled_before_finalizer() as (_, _, _, runner, authority, row):
        old = row['target_session_id']
        new = old + '-new'
        store = runner.session_store
        entry = store.lookup_by_session_id(old)
        route = entry.session_key
        seed_session(authority.persistence, new, 'webhook')
        authority.sessions.pop(old, None)
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        lineage = authority.persistence.lineage
        lookup = type(lineage).lineage
        published = []
        owner_thread = threading.get_ident()

        def held(repo, sid):
            if sid == old and not entered.is_set():
                loop.call_soon_threadsafe(entered.set)
                assert threading.get_ident() != owner_thread
                assert release.wait(60)
            return lookup(repo, sid)

        def publish(key, owner, origin):
            assert threading.get_ident() == owner_thread
            published.append((key, owner))

        monkeypatch.setattr(type(lineage), 'lineage', held)
        monkeypatch.setattr(authority, 'name_lane', publish)
        watch_routes(runner, store)
        previous = set(authority._mutation_tasks)
        store.route_named(route, old, entry.origin)
        resolving = authority._mutation_tasks - previous
        try:
            await asyncio.wait_for(entered.wait(), 60)
            assert await asyncio.to_thread(store.switch_session, route, new)
            assert published == [(route, new)]
        finally:
            release.set()
            await asyncio.gather(*resolving)
        assert published == [(route, new)]


@pytest.mark.asyncio
async def test_first_bot_delivery_serves_callbacks_during_local_binding_read(bot, monkeypatch):
    from gateway.session_bot import _target

    ref, _, _, _ = await _target(bot.authority, bot.owner)
    monkeypatch.setattr(bot.authority, '_schedule', lambda ref: None)
    held = hold_until_loop_callback(monkeypatch, bot.authority.persistence.bindings, 'validate_lineage')
    connection = SimpleNamespace(authority=bot.authority, actor=bot.owner)
    try:
        answer = await deliver(connection, {'profile': 'default', 'id': 'c' * 32, 'message': 'hello'})
        assert (answer['session_id'], answer['status']) == (ref.session_id, 'queued')
        assert held.is_set()
    finally:
        tasks = list(getattr(bot.authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('reader', ['automation', 'turn'])
async def test_reattach_during_detached_tip_lookup_keeps_old_route_forgotten(monkeypatch, reader):
    from gateway.session_detached import route_entry_async
    from tests.gateway.test_detached_conversation_lifecycle import _moved_on

    runner, _, authority, source, _, _, _, lane, ref = await _moved_on(monkeypatch)
    key = authority.sessions[ref.session_id].route
    entry = await route_entry_async(authority, key)
    assert entry.session_id == ref.session_id
    store = runner.session_store
    assert store._session_owner_hints[ref.session_id] == key
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    repo = type(authority.persistence.lineage)
    tip = repo.tip

    def held(self, sid):
        if sid == ref.session_id:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(60)
        return tip(self, sid)

    monkeypatch.setattr(repo, 'tip', held)
    source_at_detach = authority.sessions[ref.session_id].source
    lookup = asyncio.create_task(route_entry_async(authority, key) if reader == 'automation'
                                 else asyncio.to_thread(store.get_or_create_session, source_at_detach))
    try:
        await asyncio.wait_for(entered.wait(), 60)
        authority.name_lane(lane, ref.session_id, source)
        assert key not in store._session_owner_hints.values()
    finally:
        release.set()
        result = await lookup
    if reader == 'automation':
        assert result is None
    assert key not in store._session_owner_hints.values()


@pytest.mark.asyncio
@pytest.mark.parametrize('move', ['compression', 'new_owner'])
async def test_handed_off_bot_delivery_resolves_owner_after_envelope_read(tmp_path, monkeypatch, move):
    from gateway import session_automation
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_messages
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from tests.gateway.test_automation_compression_media import _admit_human, _discord_owner
    from tests.gateway.test_handoff_local_receipt import _handoff

    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    actor = SessionActor('owner', authority.profile_id, frozenset({'session:create', 'session:read',
                                                                 'session:control', 'session:submit'}), 'socket')
    ref = create_local_session(authority, actor, {'request_id': 'bot-chat', 'source': 'gui',
                                                'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
    authority.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
    route = await _handoff(runner, authority, ref.session_id, source)
    await _admit_human(runner, authority, MessageEvent(text='human', source=source, message_id='human'))
    root = ref.session_id
    child = root + '-child'
    db = authority.persistence
    seed_messages(db, root, {'role': 'user', 'content': 'human'})
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    original = session_automation.wake_route_envelope
    targets = []

    def held(authority, entry, requester):
        targets.append(entry.session_id)
        envelope = original(authority, entry, requester)
        if len(targets) == 1:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(60)
        return envelope

    monkeypatch.setattr(session_automation, 'wake_route_envelope', held)
    connection = SimpleNamespace(authority=authority, actor=actor)
    params = {'profile': 'default', 'id': 'd' * 32, 'message': 'hello'}
    delivery = asyncio.create_task(deliver(connection, params))
    try:
        await asyncio.wait_for(entered.wait(), 60)
        if move == 'new_owner':
            replacement = await asyncio.to_thread(runner.session_store.reset_session, route)
            assert replacement.session_id != root
            release.set()
            from gateway.session_route_retry import DifferentRouteOwner
            with pytest.raises(DifferentRouteOwner):
                await delivery
            refused = await deliver(connection, params)
            assert refused['status'] == 'failed' and refused['refused'] is True
            for owner in (root, replacement.session_id):
                assert not any(row.request_id == 'bot:' + params['id']
                               for row in db.admissions.list(session_id=owner, pending_only=False))
            return
        db.lineage.publish_compression_child(root, CompressionChild(session_id=child, source='discord'),
                                             [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                             require_compression_lease=False)
        assert runner.session_store.advance_compression_session(route, root, child) is not None
        release.set()
        answer = await delivery
        assert targets == [root, child]
        assert (answer['session_id'], answer['status']) == (root, 'queued')
        assert (await deliver(connection, params))['admission_id'] == answer['admission_id']
        rows = db.admissions.list(session_id=root, pending_only=False)
        assert [row.admission_id for row in rows if row.request_id == 'bot:' + params['id']] == [answer['admission_id']]
        assert db.admissions.list(session_id=child, pending_only=False) == []
    finally:
        release.set()
        await asyncio.gather(delivery, return_exceptions=True)
        tasks = list(getattr(authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('prepared_before_advance', [False, True])
async def test_local_bot_delivery_retries_binding_read_after_compression(bot, monkeypatch, prepared_before_advance):
    from gateway import session_automation, session_local_recovery
    from gateway.session_bot import _target
    from tests.gateway.test_local_resume_compression_child import _compress

    authority = bot.authority
    ref, live, _, _ = await _target(authority, bot.owner)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    snapshot = session_automation.snapshot_local_automation
    prepare = session_local_recovery.prepare_local_session
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def held(*args, **kwargs):
        prepared = prepare(*args, **kwargs) if prepared_before_advance else None
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(60)
        return prepared if prepared_before_advance else prepare(*args, **kwargs)

    async def snapshot_with_hold(*args, **kwargs):
        monkeypatch.setattr(session_local_recovery, 'prepare_local_session', held)
        return await snapshot(*args, **kwargs)

    monkeypatch.setattr(session_automation, 'snapshot_local_automation', snapshot_with_hold)
    connection = SimpleNamespace(authority=authority, actor=bot.owner)
    params = dict(profile='default', id='f' * 32, message='hello')
    first = asyncio.create_task(deliver(connection, params))
    try:
        await asyncio.wait_for(entered.wait(), 60)
        _compress(authority.persistence, ref.session_id, 'review-child', authority.persistence.sessions.get(ref.session_id).source)
        assert authority.runner.session_store.advance_compression_session(live.route, ref.session_id, 'review-child')
        release.set()
        answer = await first
        again = await deliver(connection, params)
        assert answer['status'] == again['status'] == 'queued'
        assert answer['session_id'] == ref.session_id
        assert again['admission_id'] == answer['admission_id']
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert [(row.admission_id, row.payload['local_automation_v1']['target']) for row in rows] == [
            (answer['admission_id'], 'review-child')]
        assert authority.persistence.admissions.list(session_id='review-child', pending_only=False) == []
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        tasks = list(getattr(authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('read', ['lineage', 'owner'])
async def test_queued_wake_rechecks_its_route_after_compression(tmp_path, monkeypatch, read):
    from gateway import session_automation
    from gateway.session_envelope import check_native_route
    from tests.gateway.test_automation_wake_route import _compress, _resumed_delegate_route

    runner, authority, source, key, root = await _resumed_delegate_route(tmp_path, monkeypatch)
    target = _compress(runner, authority, key, root)
    event = {'type': 'completion', 'session_id': 'proc', 'started_at': 1, 'session_key': key, 'parent_session_id': target}
    assert await runner._inject_watch_notification('done', event)
    row = authority.persistence.admissions.list(session_id=root)[-1]
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    obj, method = (session_automation, '_owned_by') if read == 'lineage' else (authority, 'logical_owner')
    original = getattr(obj, method)

    def held(*args):
        if not release.is_set() and threading.get_ident() != loop_thread:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(60)
        return original(*args)

    loop_thread = threading.get_ident()
    monkeypatch.setattr(obj, method, held)
    adapter = runner._adapter_for_source(source)
    check = asyncio.create_task(check_native_route(runner, row.payload, target, source, adapter))
    try:
        await asyncio.wait_for(entered.wait(), 60)
        _compress(runner, authority, key, target)
        release.set()
        _, route = await check
        assert route == key
        assert authority.persistence.admissions.get(admission_id=row.admission_id).status == 'queued'
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await check_native_route(runner, row.payload, 'unrelated-session', source, adapter)
    finally:
        release.set()
        await asyncio.gather(check, return_exceptions=True)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_exhausted_route_reads_leave_a_zero_row_delivery_retryable(bot, monkeypatch):
    from gateway import session_automation
    from gateway.session_bot import _target
    from gateway.session_route_retry import RouteAdvanced

    authority = bot.authority
    ref, _, _, _ = await _target(authority, bot.owner)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    connection = SimpleNamespace(authority=authority, actor=bot.owner)
    params = dict(profile='default', id='e' * 32, message='hello')
    attempts = 0

    async def refuse_snapshot(*args):
        nonlocal attempts
        attempts += 1
        raise RouteAdvanced()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(session_automation, '_snapshot_route', refuse_snapshot)
            with pytest.raises(AuthorityRefusal) as first:
                await deliver(connection, params)
        assert first.value.reason == 'session_busy'
        assert attempts == 3
        admissions = authority.persistence.admissions
        assert admissions.list(session_id=ref.session_id, pending_only=False) == []
        second = await deliver(connection, params)
        again = await deliver(connection, params)
        assert second['status'] == again['status'] == 'queued'
        assert second['admission_id'] == again['admission_id']
        rows = admissions.list(session_id=ref.session_id, pending_only=False)
        assert [row.admission_id for row in rows] == [second['admission_id']]
    finally:
        tasks = list(getattr(authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_same_pinned_delivery_after_compression_retry_exhaustion(bot, monkeypatch):
    from gateway import session_automation, session_local_recovery
    from gateway.session_bot import _target
    from tests.gateway.test_local_resume_compression_child import _compress

    authority = bot.authority
    ref, live, entry, _ = await _target(authority, bot.owner)
    params = dict(profile="default", id="f" * 32, message="hello", session_id=entry.session_id)
    conn = SimpleNamespace(authority=authority, actor=bot.owner)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    loop = asyncio.get_running_loop()
    barriers = asyncio.Queue()
    prepare = session_local_recovery.prepare_local_session
    snapshot = session_automation.snapshot_local_automation
    releases = []

    def hold_after_prepare(*args, **kwargs):
        result = prepare(*args, **kwargs)
        release = threading.Event()
        releases.append(release)
        loop.call_soon_threadsafe(barriers.put_nowait, (result[3].session_id, release))
        assert release.wait(60)
        return result

    async def hold_snapshot(*args, **kwargs):
        monkeypatch.setattr(session_local_recovery, "prepare_local_session", hold_after_prepare)
        return await snapshot(*args, **kwargs)

    monkeypatch.setattr(session_automation, "snapshot_local_automation", hold_snapshot)
    first = asyncio.create_task(deliver(conn, params))
    try:
        for index in range(3):
            barrier = asyncio.create_task(barriers.get())
            done, _ = await asyncio.wait((first, barrier), timeout=60, return_when=asyncio.FIRST_COMPLETED)
            if first in done:
                barrier.cancel()
                await asyncio.gather(barrier, return_exceptions=True)
                break
            assert barrier in done
            parent, release = barrier.result()
            child = f"reader-child-{index}"
            _compress(authority.persistence, parent, child, authority.persistence.sessions.get(parent).source)
            assert authority.runner.session_store.advance_compression_session(live.route, parent, child)
            release.set()
        with pytest.raises(AuthorityRefusal) as exhausted:
            await first
        assert exhausted.value.reason == "session_busy"
        assert not authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        monkeypatch.setattr(session_local_recovery, "prepare_local_session", prepare)
        monkeypatch.setattr(session_automation, "snapshot_local_automation", snapshot)
        accepted = await deliver(conn, params)
        replay = await deliver(conn, params)
        assert accepted["admission_id"] == replay["admission_id"]
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert [row.admission_id for row in rows] == [accepted["admission_id"]]
        assert rows[0].payload["local_automation_v1"]["target"] == child
    finally:
        for release in releases:
            release.set()
        await asyncio.gather(first, return_exceptions=True)
        tasks = list(getattr(authority, "_bot_receipt_tasks", ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_bot_pin_can_name_a_child_before_the_route_publishes_it(bot, monkeypatch):
    from gateway import session_bot
    from tests.gateway.test_local_resume_compression_child import _compress

    authority = bot.authority
    ref, live, _, _ = await session_bot._target(authority, bot.owner)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    target = session_bot._target
    child = 'pin-before-route'

    async def publish_child(*args):
        resolved = await target(*args)
        db = authority.persistence
        _compress(db, ref.session_id, child, db.sessions.get(ref.session_id).source)
        assert authority.runner.session_store.cached_session_id(live.route) == ref.session_id
        return resolved

    conn = SimpleNamespace(authority=authority, actor=bot.owner)
    params = dict(profile='default', id='c' * 32, message='hello', session_id=child)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(session_bot, '_target', publish_child)
            answer = await deliver(conn, params)
        assert (await deliver(conn, params))['admission_id'] == answer['admission_id']
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert [row.admission_id for row in rows] == [answer['admission_id']]
    finally:
        tasks = list(getattr(authority, '_bot_receipt_tasks', ()))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
