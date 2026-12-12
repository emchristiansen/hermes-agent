"""A verified change of owner leaves a terminal Bot Chat receipt.
Other pre-admission refusals leave the delivery ID retryable.
"""
import logging

import pytest

from gateway.session_route_retry import DifferentRouteOwner
from persistence.core.errors import AuthorityRefusal

pytest_plugins = ['tests.gateway.test_session_bot_retry']

KEY = 'e' * 32


def _refuse(monkeypatch, reason):
    """Refuse at the snapshot check, before any FIFO write, until the returned switch is cleared."""
    from gateway import session_automation
    real, refusing = session_automation.snapshot_automation, [True]
    def snapshot(*args, **kwargs):
        if refusing:
            raise reason if isinstance(reason, AuthorityRefusal) else AuthorityRefusal(reason)
        return real(*args, **kwargs)
    monkeypatch.setattr(session_automation, 'snapshot_automation', snapshot)
    return refusing


def _scan_warnings(caplog, key):
    return [r for r in caplog.records if r.levelno >= logging.WARNING and key in r.getMessage()]


@pytest.mark.asyncio
async def test_refused_delivery_leaves_a_terminal_receipt_the_scan_accepts(bot, monkeypatch, caplog):
    from gateway.session_bot import deliver, recover_bot_deliveries
    from gateway.session_bot_mailbox import scan_receipts
    from tools.bot_live_delivery import read_delivery_result
    params = dict(id=KEY, profile='default', message='ping')
    refusing = _refuse(monkeypatch, DifferentRouteOwner())
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await deliver(bot.connection, params)
    receipt = read_delivery_result(bot.home, KEY)
    assert (receipt['status'], receipt['reason']) == ('failed', 'agent_blocked'), receipt
    assert 'admission_id' not in receipt and 'permission' not in receipt['error']
    with caplog.at_level(logging.DEBUG, logger='gateway.session_bot'):
        _, records = await scan_receipts(bot.home)
        await recover_bot_deliveries(bot.authority)
    assert [record['delivery_id'] for _, record in records] == [KEY]
    assert not _scan_warnings(caplog, KEY)
    # The same id answers its refusal receipt; it is never re-sent, not even once the refusal is gone.
    refusing.clear()
    again = await deliver(bot.connection, params)
    assert (again['status'], again['reason']) == ('failed', 'agent_blocked'), again
    assert bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False) == []


@pytest.mark.parametrize('reason', ['runtime_draining', 'storage_unavailable', 'stale_epoch',
                                    'invalid_params', 'admission_conflict', 'permission_denied'])
@pytest.mark.asyncio
async def test_a_transient_refusal_leaves_the_same_id_resendable(bot, monkeypatch, reason):
    """An owner-state refusal (a drain for restart/update, storage, a fenced epoch) says nothing
    about the delivery: no receipt is kept, and the same-id resend once it clears admits once."""
    from gateway.session_bot import deliver
    from tools.bot_live_delivery import read_delivery_result
    params = dict(id=KEY, profile='default', message='ping')
    refusing = _refuse(monkeypatch, reason)
    with pytest.raises(AuthorityRefusal, match=reason):
        await deliver(bot.connection, params)
    assert read_delivery_result(bot.home, KEY) is None
    refusing.clear()
    again = await deliver(bot.connection, params)
    assert not again.get('refused') and again['admission_id'], again
    assert (await deliver(bot.connection, params))['admission_id'] == again['admission_id']
    rows = bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)
    assert [row.request_id for row in rows] == ['bot:' + KEY]


@pytest.mark.asyncio
async def test_a_cron_report_parked_across_a_drain_is_delivered_on_the_next_tick(bot, monkeypatch):
    """``cron/bot_chat_legacy`` keeps a record queued when the door raises and replays the same id
    next tick: a drain during a gateway restart must not turn into a transferred refusal."""
    import asyncio
    import json
    from cron.bot_chat_legacy import drain_legacy_pending
    from gateway.session_bot import deliver
    from tools import bot_live_delivery as mailbox
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(mailbox, 'authority_delivery', lambda home, params: asyncio.run_coroutine_threadsafe(
        deliver(bot.connection, params), loop).result())
    monkeypatch.setattr(mailbox, 'find_canonical_live_owner', lambda home: dict(
        profile_home=str(bot.home.resolve()), session_id='', lease_id='fixture', live_session_id=''))
    root = bot.home / 'cron' / 'bot_chat_pending'
    root.mkdir(parents=True)
    path = root / f'{KEY}.json'
    path.write_text(json.dumps(dict(id=KEY, status='queued', job={'id': 'digest', 'name': 'Digest'},
                                    content='the report', home=str(bot.home), for_failure=False, sequence=1)))
    refusing = _refuse(monkeypatch, 'runtime_draining')
    await asyncio.to_thread(drain_legacy_pending)
    assert json.loads(path.read_text())['status'] == 'queued'
    refusing.clear()
    await asyncio.to_thread(drain_legacy_pending)
    record = json.loads(path.read_text())
    assert record['status'] == 'transferred' and record['receipt_status'] != 'failed', record
    rows = bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)
    assert [row.request_id for row in rows] == ['bot:' + KEY]


def _rpc_connection(bot):
    """The relay Desktop's own connection: ``bot_relay.deliver`` crosses the contract-checked dispatch."""
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(bot.authority, object(), {
        'user_id': 'uid:1000', 'provider': 'local', 'profile_id': bot.authority.profile_id,
        'instance_id': bot.authority.instance_id,
        'capabilities': ['session:read', 'session:submit', 'session:control', 'session:create']})


@pytest.mark.asyncio
async def test_a_refused_delivery_answers_through_the_deliver_contract(bot, monkeypatch):
    """The first refusal is a JSON-RPC refusal; the same-id resend is the declared refused result
    (terminal ``failed``, ``refused``, no admission), never a ``ContractViolation``."""
    connection = _rpc_connection(bot)
    # The fixture's profile_id is no home path: route ``profile`` to this authority, as for a real home.
    monkeypatch.setattr(connection, '_sibling_for', lambda profile: None)
    request = {'id': 1, 'method': 'bot_relay.deliver', 'params': dict(id=KEY, profile='default', message='ping')}
    refusing = _refuse(monkeypatch, DifferentRouteOwner())
    first = await connection.dispatch(request)
    assert first['error']['data']['reason'] == 'admission_conflict', first
    refusing.clear()
    again = await connection.dispatch(request)
    assert 'result' in again, again
    result = again['result']
    assert (result['status'], result['refused'], result['reason']) == ('failed', True, 'agent_blocked'), result
    assert result['delivery_id'] == KEY and 'admission_id' not in result
    assert bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False) == []


AUTHOR = {'id': 'bot:cto', 'name': 'cto', 'is_bot': True}


@pytest.mark.parametrize('changed', [
    {'author': {'id': 'bot:cfo', 'name': 'cfo', 'is_bot': True}},
    {'notification_category': 'diagnostic'},
    {'message': 'pong'},
])
@pytest.mark.asyncio
async def test_a_refused_receipt_keeps_the_whole_delivery_identity(bot, monkeypatch, changed):
    """The refused receipt answers only the delivery it refused: the same id with another sender,
    category or message conflicts, exactly as an admission-backed receipt does."""
    from gateway.session_bot import deliver
    params = dict(id=KEY, profile='default', message='ping', author=AUTHOR)
    refusing = _refuse(monkeypatch, DifferentRouteOwner())
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await deliver(bot.connection, params)
    refusing.clear()
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await deliver(bot.connection, {**params, **changed})
    again = await deliver(bot.connection, params)
    assert (again['status'], again['reason']) == ('failed', 'agent_blocked'), again
    assert bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False) == []


@pytest.mark.asyncio
async def test_a_pin_without_refusal_proof_still_warns(bot, monkeypatch, caplog):
    """A refusal raised after the admission row committed is not a refusal: the pin stays the
    explicit unknown record, and the bulk scan keeps warning about it."""
    from gateway.session_bot import deliver
    from gateway.session_bot_mailbox import scan_receipts
    from tools.bot_live_delivery import read_delivery_result
    real = type(bot.authority).admit_automation
    async def committed_then_refused(self, *args):
        await real(self, *args)
        raise AuthorityRefusal('stale_epoch')
    monkeypatch.setattr(type(bot.authority), 'admit_automation', committed_then_refused)
    bot.authority._schedule = lambda ref: None
    with pytest.raises(AuthorityRefusal, match='stale_epoch'):
        await deliver(bot.connection, dict(id=KEY, profile='default', message='ping'))
    receipt = read_delivery_result(bot.home, KEY)
    assert receipt['status'] == 'ambiguous' and 'admission_id' not in receipt, receipt
    with caplog.at_level(logging.DEBUG, logger='gateway.session_bot'):
        await scan_receipts(bot.home)
    assert _scan_warnings(caplog, KEY)


@pytest.mark.asyncio
async def test_automatic_retry_survives_three_compressions_after_preparation(bot, monkeypatch):
    import asyncio
    from gateway import session_bot, session_local_recovery
    from tests.gateway.test_local_resume_compression_child import _compress
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools.bot_live_delivery import read_delivery_result

    authority = bot.authority
    target = session_bot._target
    prepare = session_local_recovery.prepare_local_session
    children = []

    def advance_after_prepare(*args, **kwargs):
        result = prepare(*args, **kwargs)
        _, _, route, entry, _ = result
        parent = entry.session_id
        child = f'retry-child-{len(children)}'
        db = authority.persistence
        _compress(db, parent, child, db.sessions.get(parent).source)
        assert authority.runner.session_store.advance_compression_session(route, parent, child)
        children.append(child)
        return result

    async def racing_target(authority, actor):
        if actor.transport_id == 'bot-delivery-retry' and not children:
            with monkeypatch.context() as patch:
                patch.setattr(session_local_recovery, 'prepare_local_session', advance_after_prepare)
                return await target(authority, actor)
        return await target(authority, actor)

    monkeypatch.setattr(session_bot, '_target', racing_target)
    bot.errors.append('HTTP 503 Service Unavailable')
    params = dict(id=KEY, profile='default', message='ping')
    # Isolate the completion watcher so an independent publication wake cannot admit the
    # retry between route exhaustion and inspecting its receipt.
    with monkeypatch.context() as patch:
        patch.setattr('gateway.session_bot_mailbox._start_refresh', lambda *args: None)
        await session_bot.deliver(bot.connection, params)
        await _settle_quietly(bot)
    assert len(children) == 3
    rows = authority.persistence.admissions
    assert [r.request_id for r in rows.list(session_id=bot.chat, pending_only=False)] == ['bot:' + KEY]
    assert read_delivery_result(bot.home, KEY)['status'] == 'claimed'
    admit = authority.admit_automation

    async def admit_pinned(adapter, event, identity):
        assert event.metadata['gateway_session_id'] == bot.chat
        return await admit(adapter, event, identity)

    monkeypatch.setattr(authority, 'admit_automation', admit_pinned)
    await asyncio.gather(session_bot.deliver(bot.connection, params), session_bot.recover_bot_deliveries(authority))
    await _settle_quietly(bot)
    original, retry = rows.list(session_id=bot.chat, pending_only=False)
    assert [original.request_id, retry.request_id] == ['bot:' + KEY, 'bot:' + KEY + ':retry']
    assert retry.payload['local_automation_v1']['target'] == children[-1]
    assert read_delivery_result(bot.home, KEY)['retry_admission_id'] == retry.admission_id


@pytest.mark.asyncio
@pytest.mark.parametrize('switch_at', ['target', 'admission'])
async def test_automatic_retry_refuses_a_target_owned_by_another_conversation(bot, monkeypatch, switch_at):
    import asyncio
    from gateway import session_bot
    from tests.gateway.test_session_bot_retry import _settle_quietly
    from tools.bot_live_delivery import read_delivery_result

    authority = bot.authority
    target = session_bot._target
    admit = authority.admit_automation
    store = authority.runner.session_store
    replacements = []

    async def switch(route):
        entry = await asyncio.to_thread(store.reset_session, route)
        replacements.append(entry.session_id)
        return entry

    async def changed_target(authority, actor):
        ref, live, entry, displaced = await target(authority, actor)
        if actor.transport_id == 'bot-delivery-retry' and switch_at == 'target':
            entry = await switch(live.route)
        return ref, live, entry, displaced

    async def changed_admission(adapter, event, identity):
        if identity.endswith(':retry'):
            assert switch_at == 'admission', 'the target check should have refused the retry'
            await switch(event.metadata['gateway_session_key'])
        return await admit(adapter, event, identity)

    monkeypatch.setattr(session_bot, '_target', changed_target)
    monkeypatch.setattr(authority, 'admit_automation', changed_admission)
    bot.errors.append('HTTP 503 Service Unavailable')
    params = dict(id=KEY, profile='default', message='ping')
    await session_bot.deliver(bot.connection, params)
    await _settle_quietly(bot)
    assert read_delivery_result(bot.home, KEY)['retry']['refused'] == 'admission_conflict'
    assert (await session_bot.deliver(bot.connection, params))['status'] == 'failed'
    await session_bot.recover_bot_deliveries(authority)
    assert len(replacements) == 1
    for sid in (bot.chat, replacements[0]):
        assert not authority.persistence.admissions.match(session_id=sid, request_id='bot:' + KEY + ':retry')


@pytest.mark.asyncio
@pytest.mark.parametrize('pooled', [True, False])
async def test_retry_validates_the_binding_at_one_generation(bot, monkeypatch, pooled):
    from concurrent.futures import ThreadPoolExecutor
    from gateway import session_bot
    from tests.gateway.test_local_resume_compression_child import _compress
    from tests.gateway.test_session_bot_retry import _settle_quietly

    db = bot.authority.persistence
    probe = db.bindings.compression_adoptable
    target = session_bot._target
    child = 'binding-validation-child'
    advanced = []

    def advance(binding):
        result = probe(binding)
        if not advanced:
            advanced.append(binding.current_target)
            def publish():
                _compress(db, binding.current_target, child, db.sessions.get(binding.current_target).source)
                assert bot.authority.runner.session_store.advance_compression_session(
                    binding.route, binding.current_target, child)
            with ThreadPoolExecutor(max_workers=1) as writer:
                writer.submit(publish).result(timeout=60)
        return result

    async def retry_target(authority, actor):
        if actor.transport_id == 'bot-delivery-retry':
            with monkeypatch.context() as patch:
                if not pooled:
                    from tests.fixtures.storage_holder import raw_holder
                    patch.setattr(raw_holder(db), '_checkout_read_conn', lambda **kwargs: None)
                patch.setattr(db.bindings, 'compression_adoptable', advance)
                return await target(authority, actor)
        return await target(authority, actor)

    monkeypatch.setattr(session_bot, '_target', retry_target)
    bot.errors.append('HTTP 503 Service Unavailable')
    params = dict(id=KEY, profile='default', message='ping')
    await session_bot.deliver(bot.connection, params)
    await _settle_quietly(bot)
    await session_bot.deliver(bot.connection, params)
    await _settle_quietly(bot)
    assert advanced == [bot.chat]
    original, retry = db.admissions.list(session_id=bot.chat, pending_only=False)
    assert [original.request_id, retry.request_id] == ['bot:' + KEY, 'bot:' + KEY + ':retry']
    assert retry.payload['local_automation_v1']['target'] == child


@pytest.mark.asyncio
async def test_a_released_title_requires_a_fresh_delivery(bot, monkeypatch):
    from gateway import session_bot
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.test_session_bot_retry import _settle_quietly

    db = bot.authority.persistence
    monkeypatch.setattr('gateway.run._load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    db.sessions.set_title(bot.chat, 'Earlier conversation')
    former = 'retired-api-chat'
    seed_session(db, former, 'api_server', title='Bot Chat')
    retitle = db.sessions.retitle_canonical_bot_chat

    def already_released(sid, title):
        # The route reset owns the first successful conditional rename.
        assert retitle(sid, title)
        return retitle(sid, title)

    params = dict(id=KEY, profile='default', message='ping', session_id=former)
    with monkeypatch.context() as patch:
        patch.setattr(db.sessions, 'retitle_canonical_bot_chat', already_released)
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await session_bot.deliver(bot.connection, params)

    replacement = db.sessions.get_by_title('Bot Chat').session_id
    assert replacement != former
    assert not db.admissions.match(request_id='bot:' + KEY)
    answer = await session_bot.deliver(bot.connection, dict(params, session_id=replacement))
    await _settle_quietly(bot)
    assert [row.admission_id for row in db.admissions.match(request_id='bot:' + KEY)] == [answer['admission_id']]
