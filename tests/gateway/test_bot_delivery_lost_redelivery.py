"""A Bot Chat delivery whose turn is LOST (a managed worker dies under the live owner: unknown) is
delivered again at least once (Eric's instruction for t_034a540c). The composed path, real producer
and real consumer: ``gateway.session_bot.deliver`` -> the authority FIFO -> the drain's lost-turn exit
(``settle_unattended_unknown``) -> Bot Chat's correlated recovery when the build has it
(``recover_lost_delivery``: the receipt follows the delivery's retry to its reply), else the generic
copy -> the receipt the sender reads.

Without Bot Chat's recovery (this base build) the message still reaches the target at least once,
but the copy's reply has no receipt route and the sender's receipt settles ``ambiguous``: the
documented residual, asserted here so it cannot pass silently for a correlated delivery.
"""
import asyncio
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.session_contract import Principal
from hermes_state_runtime import list_session_admissions

KEY = 'd' * 32


@pytest_asyncio.fixture
async def bot(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement
    from hermes_state import SessionDB

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    # ``run._hermes_home`` is bound when ``gateway.run`` is first imported, possibly by an earlier test.
    monkeypatch.setattr(run, '_hermes_home', tmp_path)
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    store._db = SessionDB(db_path=tmp_path / 'state.db')
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    owner = Principal('uid:1000', 'default', frozenset({'session:create', 'session:read', 'session:submit'}), 'native')
    chat = create_local_session(authority, owner, {'request_id': 'bot', 'source': 'gui', 'cwd': str(tmp_path),
                                                    'model': 'fixture', 'toolsets': []})
    title_new_session(authority, chat, 'Bot Chat')
    ran, lose = [], []

    async def execute(authority, ref, row):
        ran.append((row['request_id'], row['payload']['text']))
        if lose and lose.pop(0):
            await recover_failed_settlement(authority, row)
            raise ManagedExecutionUnknown('managed_worker_unknown')
        return 'pong'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    try:
        yield SimpleNamespace(authority=authority, chat=chat.session_id, home=tmp_path, ran=ran, lose=lose,
                              connection=SimpleNamespace(authority=authority, actor=owner))
    finally:
        store._db.close()


def _admissions(bot):
    return list_session_admissions(bot.authority.db, session_id=bot.chat, pending_only=False)


async def _receipt(bot, done):
    from gateway.session_bot import _result
    from tools.bot_live_delivery import read_delivery_result
    for _ in range(400):
        await asyncio.sleep(0.02)
        record = await asyncio.to_thread(read_delivery_result, bot.home, KEY)
        if record and done(record):
            return record, _result(bot.authority, record)
    raise AssertionError(f'receipt never finished: {record!r} {_admissions(bot)}')


@pytest.mark.asyncio
async def test_a_lost_bot_chat_delivery_is_delivered_again_and_its_receipt_is_truthful(bot):
    from gateway import session_bot
    from gateway.session_bot import deliver
    correlated = hasattr(session_bot, 'recover_lost_delivery')
    bot.lose[:] = [True]
    first = await deliver(bot.connection, dict(id=KEY, profile='default', message='ping'))
    final = {'settled', 'failed'} if correlated else {'ambiguous'}
    record, live = await _receipt(bot, lambda r: r.get('status') in final)
    await _settled_quietly(bot)
    rows = {r['request_id']: r for r in _admissions(bot)}
    assert (rows['bot:' + KEY]['status'], rows['bot:' + KEY]['outcome']) == ('terminal', 'interrupted')
    if correlated:
        # The receipt follows the delivery's retry to the sender's answer.
        assert bot.ran == [('bot:' + KEY, 'ping'), ('bot:' + KEY + ':retry', 'ping')]
        assert record['reply'] == live['reply'] == 'pong', (record, live)
        assert live['retry_admission_id'] == rows['bot:' + KEY + ':retry']['admission_id']
    else:
        copy_id = 'bot:' + KEY + '|recovered:' + first['admission_id']
        assert bot.ran == [('bot:' + KEY, 'ping'), (copy_id, 'ping')]  # delivered again: a duplicate
        assert rows[copy_id]['status'] == 'terminal'
        assert record['status'] == live['status'] == 'ambiguous'  # the reply has no receipt route
        assert not live.get('retry_admission_id')


async def _settled_quietly(bot):
    from tests.waiting import async_wait_until
    await async_wait_until(lambda: all(r['status'] == 'terminal' for r in _admissions(bot)) and len(_admissions(bot)) >= 2,
                           timeout=10, what='the lost delivery and its redelivery settled')
