"""Bot producer discovery and authority admission must agree after a local reset."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session


def list_session_admissions(store, *, session_id, pending_only=True):
    """*session_id*'s admission rows as the dicts the authority reads (``admission_row`` of each record)."""
    from gateway.session_authority import admission_row
    return [admission_row(record) for record in store.admissions.list(session_id=session_id, pending_only=pending_only)]

pytest_plugins = ['tests.gateway.test_session_bot_retry', 'tests.gateway.test_peer_dm_bot_chat_headless']


@pytest.mark.parametrize('compress_after_reset', [False, True])
@pytest.mark.asyncio
async def test_discovered_bot_delivery_reaches_reset_transcript_once(bot, monkeypatch, compress_after_reset):
    from gateway.session_bot import deliver
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools import bot_live_delivery as mailbox

    authority = bot.authority
    actor = replace(bot.connection.actor,
                    capabilities=bot.connection.actor.capabilities | {'session:control'})
    row = session_row(authority.persistence, bot.chat)
    reset = await mutate_session(authority, actor, SessionRef(authority.profile_id, bot.chat), dict(
        session_id=bot.chat, request_id='reset-for-delivery', expected_revision=row['runtime_revision'],
        expected_generation=row['runtime_generation'], operation='reset', payload={}))
    physical = reset['target_session_id']
    assert physical != bot.chat
    if compress_after_reset:
        from tests.gateway.test_local_resume_compression_child import _compress
        _compress(authority.persistence, physical, 'compressed-reset', 'gui')
        physical = 'compressed-reset'
    loop = asyncio.get_running_loop()
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint',
                        lambda *args, **kwargs: SimpleNamespace(
                            state='ready', endpoint=SimpleNamespace(instance_id='fixture')))
    monkeypatch.setattr(mailbox, 'authority_delivery', lambda home, params:
                        asyncio.run_coroutine_threadsafe(deliver(bot.connection, params), loop).result())
    key = 'a' * 32

    def send():
        owner = mailbox.find_canonical_live_owner(bot.home)
        return mailbox.deliver_to_live_owner(bot.home, owner, 'after reset', delivery_id=key)

    first = await asyncio.to_thread(send)
    await _settle_quietly(bot)
    again = await asyncio.to_thread(send)
    await _settle_quietly(bot)
    assert first['admission_id'] == again['admission_id']
    assert again['status'] == 'settled'
    rows = list_session_admissions(authority.persistence, session_id=bot.chat, pending_only=False)
    assert [r['request_id'] for r in rows] == ['bot:' + key]
    live = authority.sessions[bot.chat]
    assert authority.runner.session_store.lookup_by_session_key(live.route).session_id == physical


@pytest.mark.asyncio
async def test_discovery_pin_cannot_cross_a_later_reset_or_wrong_chat(bot, monkeypatch):
    from gateway.session_bot import deliver
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    from persistence.core.errors import AuthorityRefusal
    from tools import bot_live_delivery as mailbox

    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint',
                        lambda *args, **kwargs: SimpleNamespace(
                            state='ready', endpoint=SimpleNamespace(instance_id='fixture')))
    stale = mailbox.find_canonical_live_owner(bot.home)
    row = session_row(bot.authority.persistence, bot.chat)
    actor = replace(bot.connection.actor,
                    capabilities=bot.connection.actor.capabilities | {'session:control'})
    await mutate_session(bot.authority, actor, SessionRef('default', bot.chat), dict(
        session_id=bot.chat, request_id='later-reset', expected_revision=row['runtime_revision'],
        expected_generation=row['runtime_generation'], operation='reset', payload={}))
    for pin in (stale['session_id'], 'unrelated-chat'):
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await deliver(bot.connection, dict(id='b' * 32, profile='default',
                                              message='must not move', session_id=pin))
    assert list_session_admissions(bot.authority.persistence, session_id=bot.chat, pending_only=False) == []
    assert mailbox.read_delivery_result(bot.home, 'b' * 32) is None


@pytest.mark.parametrize('reset_first', [False, True])
@pytest.mark.asyncio
async def test_discovery_leaves_classic_compression_adoption_to_authority(bot, reset_first):
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    from tools.bot_live_delivery import _bot_chat_tip

    physical = bot.chat
    if reset_first:
        actor = replace(bot.connection.actor,
                        capabilities=bot.connection.actor.capabilities | {'session:control'})
        row = session_row(bot.authority.persistence, bot.chat)
        reset = await mutate_session(bot.authority, actor, SessionRef('default', bot.chat), dict(
            session_id=bot.chat, request_id='reset-before-classic', expected_revision=row['runtime_revision'],
            expected_generation=row['runtime_generation'], operation='reset', payload={}))
        physical = reset['target_session_id']
    _compact_like_0_22_2(bot.authority.persistence, physical, 'classic-child')
    assert _bot_chat_tip(bot.home) == 'classic-child'


@pytest.mark.parametrize('compress_after_reset', [False, True])
@pytest.mark.asyncio
async def test_legacy_titled_ancestor_reaches_adopted_reset_once(headless, monkeypatch, compress_after_reset):
    from pathlib import Path
    from gateway.session_bot import deliver, _target
    from gateway.session_mutations import mutate_session
    from tests.gateway.test_peer_dm_bot_chat_headless import _local_owner
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    from tests.gateway.test_local_resume_compression_child import _compress
    from tools import bot_live_delivery as mailbox

    authority = headless.authority
    store = authority.persistence
    home = Path(store.scope.profile_dir)
    seed_session(store, 'legacy-ancestor', 'tui', model='fixture', title='Bot Chat')
    _compact_like_0_22_2(store, 'legacy-ancestor', 'legacy-adopted')
    connection = _local_owner(authority)
    try:
        ref, _, _, _ = await _target(authority, connection.actor)
        assert ref.session_id == 'legacy-adopted'
        assert store.sessions.get_by_title('Bot Chat').session_id == 'legacy-ancestor'
        row = session_row(store, ref.session_id)
        reset = await mutate_session(authority, connection.actor, ref, dict(
            session_id=ref.session_id, request_id='legacy-reset', expected_revision=row['runtime_revision'],
            expected_generation=row['runtime_generation'], operation='reset', payload={}))
        physical = reset['target_session_id']
        if compress_after_reset:
            _compress(store, physical, 'legacy-reset-compressed', 'gui')
            physical = 'legacy-reset-compressed'
        loop = asyncio.get_running_loop()
        monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint',
                            lambda *args, **kwargs: SimpleNamespace(
                                state='ready', endpoint=SimpleNamespace(instance_id='fixture')))
        monkeypatch.setattr(mailbox, 'authority_delivery', lambda home, params:
                            asyncio.run_coroutine_threadsafe(deliver(connection, params), loop).result())
        key = 'f' * 32

        def send():
            owner = mailbox.find_canonical_live_owner(home)
            return mailbox.deliver_to_live_owner(home, owner, 'legacy reset delivery', delivery_id=key)

        first = await asyncio.to_thread(send)
        await _settle_quietly(headless)
        again = await asyncio.to_thread(send)
        await _settle_quietly(headless)
        assert mailbox.find_canonical_live_owner(home)['session_id'] == physical
        assert first['admission_id'] == again['admission_id'] and again['status'] == 'settled'
        rows = list_session_admissions(store, session_id=ref.session_id, pending_only=False)
        assert [r['request_id'] for r in rows] == ['bot:' + key]
        assert [text for _, _, text in headless.executed] == ['legacy reset delivery']
        live = authority.sessions[ref.session_id]
        assert authority.runner.session_store.lookup_by_session_key(live.route).session_id == physical
    finally:
        await connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['none', 'compression', 'classic', 'invalid-classic', 'reset'])
async def test_retry_keeps_original_admission_epoch(bot, monkeypatch, change):
    from gateway import session_bot
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    from tests.fixtures.storage_seed import seed_messages
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    from tests.gateway.test_local_resume_compression_child import _compress
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools.bot_live_delivery import read_delivery_result

    authority = bot.authority
    store = authority.persistence
    actor = replace(bot.connection.actor, capabilities=bot.connection.actor.capabilities | {'session:control'})

    async def reset(request):
        row = session_row(store, bot.chat)
        result = await mutate_session(authority, actor, SessionRef('default', bot.chat), dict(
            session_id=bot.chat, request_id=request, expected_revision=row['runtime_revision'],
            expected_generation=row['runtime_generation'], operation='reset', payload={}))
        return result['target_session_id']

    original = bot.chat if change in ('classic', 'invalid-classic') else await reset('before-admission')
    params = dict(id='d' * 32, profile='default', message='ping', session_id=original)
    bot.errors.append('HTTP 503 Service Unavailable')

    async def defer(*args):
        pass

    with monkeypatch.context() as patch:
        patch.setattr(session_bot, '_maybe_retry', defer)
        await session_bot.deliver(bot.connection, params)
        await _settle_quietly(bot)
    target = original
    if change == 'reset':
        await reset('after-admission')
    elif change in ('compression', 'classic', 'invalid-classic'):
        target = 'retry-child'
        if change in ('classic', 'invalid-classic'):
            _compact_like_0_22_2(store, original, target)
            if change == 'invalid-classic':
                from tests.fixtures.storage_holder import raw_holder
                raw_holder(store)._execute_write(lambda conn: conn.execute(
                    "UPDATE sessions SET session_key='wrong-route' WHERE id=?", (target,)))
            seed_messages(store, target, {'role': 'assistant', 'content': 'closed'})
        else:
            _compress(store, original, target, store.sessions.get(original).source)

    if change in ('classic', 'reset'):
        await session_bot.recover_bot_deliveries(authority)
    await session_bot.deliver(bot.connection, params)
    await session_bot.recover_bot_deliveries(authority)
    await _settle_quietly(bot)
    rows = store.admissions.list(session_id=bot.chat, pending_only=False)
    receipt = read_delivery_result(bot.home, params['id'])
    assert rows[0].payload['local_automation_v1']['admitted_target'] == original
    assert rows[0].payload['local_automation_v1']['target'] == original
    if change in ('reset', 'invalid-classic'):
        assert len(rows) == 1
        assert receipt['retry']['refused'] == ('admission_conflict' if change == 'reset' else 'storage_unavailable')
    else:
        assert len(rows) == 2
        assert rows[1].payload['local_automation_v1']['target'] == target
        assert receipt['retry_admission_id'] == rows[1].admission_id


@pytest.mark.asyncio
async def test_restore_refuses_an_unrelated_transcript_with_copied_chat_id(bot):
    from gateway.session_local_migration import resolve_local_target_async
    from persistence.core.errors import AuthorityRefusal

    seed_session(bot.authority.persistence, 'copied-chat', 'gui', chat_id=bot.chat)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        await resolve_local_target_async(bot.authority, bot.connection.actor, 'copied-chat')


@pytest.mark.asyncio
async def test_exhaustion_transfers_original_but_never_its_derived_retry(bot, monkeypatch):
    from gateway.session_automation import _reset_and_retarget_local
    from gateway.session_bot import deliver, recover_bot_deliveries
    from gateway.session_contract import SessionRef
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools.bot_live_delivery import read_delivery_result

    authority = bot.authority
    ref = SessionRef('default', bot.chat)
    live = authority.sessions[bot.chat]
    params = dict(id='a' * 32, profile='default', message='survive exhaustion')
    retry_params = dict(id='b' * 32, profile='default', message='retry before exhaustion')
    schedule = authority._schedule

    # Let one original fail, then hold its derived retry and the other original in the FIFO.
    admit = authority.admit_automation
    async def hold_retry(adapter, event, identity):
        if identity.endswith(':retry'):
            monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        return await admit(adapter, event, identity)

    monkeypatch.setattr(authority, 'admit_automation', hold_retry)
    bot.errors.append('HTTP 503 Service Unavailable')
    await deliver(bot.connection, retry_params)
    from tests.waiting import async_wait_until
    store = authority.persistence
    await async_wait_until(lambda: store.admissions.match(request_id='bot:' + retry_params['id'] + ':retry'),
                           timeout=60, what='derived retry queued')
    await deliver(bot.connection, params)
    from persistence.sqlite.authority import _admission_store
    transfer = _admission_store.retarget_local_automation_on
    before = store.admissions.list(session_id=bot.chat, pending_only=False)
    binding = store.bindings.receipt(bot.chat)

    def interrupt(conn, **kwargs):
        changed = transfer(conn, **kwargs)
        assert len(changed) == 2
        raise RuntimeError('interrupted before commit')

    with monkeypatch.context() as patch:
        patch.setattr(_admission_store, 'retarget_local_automation_on', interrupt)
        with pytest.raises(RuntimeError, match='interrupted before commit'):
            await _reset_and_retarget_local(authority, authority.runner, live.route, bot.chat, ref)
    assert store.bindings.receipt(bot.chat) == binding
    assert authority.runner.session_store.cached_session_id(live.route) == bot.chat
    assert store.admissions.list(session_id=bot.chat, pending_only=False) == before
    entry = await _reset_and_retarget_local(authority, authority.runner, live.route, bot.chat, ref)
    queued, = store.admissions.list(session_id=bot.chat)
    descriptor = queued.payload['local_automation_v1']
    assert descriptor['target'] == entry.session_id != bot.chat
    assert descriptor['admitted_target'] == bot.chat
    retry, = store.admissions.match(request_id='bot:' + retry_params['id'] + ':retry')
    assert (retry.status, retry.outcome) == ('terminal', 'cancelled')
    assert retry.payload['local_automation_v1']['target'] == bot.chat

    bot.errors.append('HTTP 503 Service Unavailable')
    monkeypatch.setattr(authority, '_schedule', schedule)
    schedule(ref)
    await _settle_quietly(bot)
    await recover_bot_deliveries(authority)
    assert read_delivery_result(bot.home, params['id'])['retry']['refused'] == 'admission_conflict'
    assert not store.admissions.match(request_id='bot:' + params['id'] + ':retry')


@pytest.mark.asyncio
async def test_transferred_original_without_a_recorded_epoch_requires_a_fresh_delivery(bot, monkeypatch):
    from gateway import session_automation, session_bot
    from gateway.session_contract import SessionRef
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools.bot_failure_reasons import UNKNOWN_ADMISSION_OWNER

    authority = bot.authority
    params = dict(id='e' * 32, profile='default', message='historical original')
    ref = SessionRef(authority.profile_id, bot.chat)
    snapshot = session_automation.snapshot_local_automation

    async def historical_descriptor(*args):
        payload, entry = await snapshot(*args)
        del payload['local_automation_v1']['admitted_target']
        return payload, entry

    with monkeypatch.context() as patch:
        patch.setattr(authority, '_schedule', lambda ref: None)
        patch.setattr(session_automation, 'snapshot_local_automation', historical_descriptor)
        await session_bot.deliver(bot.connection, params)
        live = authority.sessions[bot.chat]
        fresh = await session_automation._reset_and_retarget_local(authority, authority.runner, live.route, bot.chat, ref)
    original, = authority.persistence.admissions.list(session_id=bot.chat)
    descriptor = original.payload['local_automation_v1']
    assert descriptor['target'] == fresh.session_id != bot.chat
    assert 'admitted_target' not in descriptor
    bot.errors.append('HTTP 503 Service Unavailable')
    authority._schedule(ref)
    await _settle_quietly(bot)
    await session_bot.recover_bot_deliveries(authority)
    answer = await session_bot.deliver(bot.connection, params)
    assert (answer['status'], answer['reason']) == ('failed', UNKNOWN_ADMISSION_OWNER)
    assert len(authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)) == 1


@pytest.mark.parametrize('reset_first', [True, False], ids=['reset-first', 'admission-first'])
@pytest.mark.asyncio
async def test_exhaustion_orders_original_admission_and_drains_next_delivery(bot, monkeypatch, reset_first):
    from gateway import session_automation
    from gateway.session_bot import deliver
    from gateway.session_contract import SessionRef
    from gateway.session_route_retry import DifferentRouteOwner
    from tests.gateway.test_session_bot_retry import _settle_quietly

    authority = bot.authority
    ref = SessionRef(authority.profile_id, bot.chat)
    route = authority.sessions[bot.chat].route
    first = dict(id='4' * 32, profile='default', message='original', session_id=bot.chat)
    next_delivery = dict(id='5' * 32, profile='default', message='next')
    reset = session_automation._reset_and_retarget_local
    snapshot = session_automation.snapshot_automation

    async def reset_after_snapshot(*args):
        candidate = await snapshot(*args)
        await reset(authority, authority.runner, route, bot.chat, ref)
        return candidate

    with monkeypatch.context() as patch:
        patch.setattr(authority, '_schedule', lambda ref: None)
        if reset_first:
            patch.setattr(session_automation, 'snapshot_automation', reset_after_snapshot)
            with pytest.raises(DifferentRouteOwner):
                await deliver(bot.connection, first)
            assert not authority.persistence.admissions.match(request_id='bot:' + first['id'])
        else:
            await deliver(bot.connection, first)
            fresh = await reset(authority, authority.runner, route, bot.chat, ref)
            original, = authority.persistence.admissions.list(session_id=bot.chat)
            descriptor = original.payload['local_automation_v1']
            assert descriptor['admitted_target'] == bot.chat
            assert descriptor['target'] == fresh.session_id != bot.chat

    await deliver(bot.connection, next_delivery)
    await _settle_quietly(bot)
    rows = authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)
    expected = [next_delivery] if reset_first else [first, next_delivery]
    assert [(row.request_id, row.outcome) for row in rows] == [('bot:' + item['id'], 'completed') for item in expected]
