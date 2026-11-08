"""G3A-01/G3A-02: a recovered copy keeps an unambiguous link to its producer identity on every path.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

A lost unattended message is queued again under ``<root>|recovered:<lost admission>`` while its
descriptor keeps the producer identity unchanged. Every consumer must bind that request id back to the
identity: the local pre-claim check (a long identity whose root is a digest, an identity that itself
contains the separator text) and the route-wake mover of /new, /reset and the compression-exhaustion
reset (a native wake's identity is a JSON array; its copy's request id is not JSON). Forged
principals, owners, routes, targets and identities stay refused.

Real authority, SQLite store and drain; only the model turn is a stand-in (no network, no sends).
"""
import hashlib
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef, Submission
from hermes_state_runtime import RuntimeStoreError, get_session_admission, list_session_admissions
from tests.gateway import test_bot_delivery_lost_redelivery as lost_redelivery
from tests.waiting import async_wait_until

bot = lost_redelivery.bot  # the disposable Bot Chat fixture: real authority, store and drain

SEPARATOR = '|recovered:'
HEX = [f'{n:032x}' for n in range(1, 5)]
DIGEST_LITERAL = 'sha256:' + hashlib.sha256(('r' * 1024).encode()).hexdigest()  # a short identity
IDENTITIES = {
    '981-verbatim': 'r' * 981,
    '982-digest-root': 'r' * 982,
    '1024-digest-root': 'r' * 1024,
    'separator-literal': 'original|recovered:literal',
    'copy-shaped-literal': 'x|recovered:' + HEX[0],
    'digest-shaped-literal': DIGEST_LITERAL,
    'json-wake': '["kanban-wake","agent:main:discord:dm:42","' + HEX[1] + '"]',
}


def _descriptor(identity, **changes):
    return {'identity': identity, 'owner': 's', 'route': 'route-1', 'target': 's', **changes}


def _local_row(identity, request_id, admission_id=HEX[3], principal='automation:route-1', **changes):
    return {'payload': {'text': 'x', 'local_automation_v1': _descriptor(identity, **changes)},
            'principal_id': principal, 'request_id': request_id, 'admission_id': admission_id}


def _guard_authority(target='s'):
    entry = SimpleNamespace(suspended=False, session_id=target)
    return SimpleNamespace(
        sessions={'s': SimpleNamespace(route='route-1')},
        runner=SimpleNamespace(session_store=SimpleNamespace(lookup_by_session_key=lambda key: entry)),
        db=SimpleNamespace(get_compression_tip=lambda sid: None))


def _copies(identity):
    """The original row and two successive recovered copies, each from the real producer."""
    from gateway.session_unattended_unknown import recovered_request_id
    original = _local_row(identity, identity, HEX[2])
    first = recovered_request_id(original)
    second = recovered_request_id(_local_row(identity, first, HEX[3]))
    return original, first, second


# --- G3A-01: the local pre-claim check, against the real producer ------------------------------


@pytest.mark.parametrize('identity', list(IDENTITIES.values()), ids=list(IDENTITIES))
def test_local_check_accepts_the_original_and_every_recovered_copy(identity):
    from gateway.session_automation import check_local_automation
    _original, first, second = _copies(identity)
    assert len(first) <= 1024 and len(second) <= 1024
    assert first.endswith(SEPARATOR + HEX[2]) and second.endswith(SEPARATOR + HEX[3])
    # Repeated recovery keeps one root: never a growing chain, never a different identity.
    assert first[:-32] == second[:-32]
    for request_id in (identity, first, second):
        check_local_automation(_guard_authority(), SessionRef('p', 's'), _local_row(identity, request_id))


@pytest.mark.parametrize('identity', list(IDENTITIES.values()), ids=list(IDENTITIES))
def test_local_check_still_refuses_forged_principal_owner_route_target_and_identity(identity):
    from gateway.session_automation import check_local_automation
    _original, first, _second = _copies(identity)
    ref = SessionRef('p', 's')
    for request_id in (identity, first):
        for forged in (dict(principal='automation:other'), dict(owner='other'), dict(route='other')):
            with pytest.raises(RuntimeStoreError, match='permission_denied'):
                check_local_automation(_guard_authority(), ref, _local_row(identity, request_id, **forged))
        with pytest.raises(RuntimeStoreError, match='admission_conflict'):  # a target the route left
            check_local_automation(_guard_authority(target='elsewhere'), ref, _local_row(identity, request_id))
    other = identity + 'x' if len(identity) < 1024 else 'q' + identity[1:]
    _o, other_first, _s = _copies(other)
    for request_id in (other, other_first):  # another producer identity, original or copy
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            check_local_automation(_guard_authority(), ref, _local_row(identity, request_id))
    with pytest.raises(RuntimeStoreError, match='permission_denied'):  # a malformed descriptor
        check_local_automation(_guard_authority(), ref, _local_row(None, first))


@pytest.mark.parametrize('identity', list(IDENTITIES.values()), ids=list(IDENTITIES))
def test_local_check_refuses_a_recovery_suffix_its_producer_never_builds(identity):
    from gateway.session_automation import check_local_automation
    _original, first, _second = _copies(identity)
    for request_id in (first + 'x', first.replace(SEPARATOR, '|recovered:|'), identity + SEPARATOR,
                       identity + SEPARATOR + 'a|b'):
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            check_local_automation(_guard_authority(), SessionRef('p', 's'), _local_row(identity, request_id))


def test_a_digest_root_names_only_the_identity_it_was_computed_from():
    """A short identity that looks like a digest is not the long identity whose digest it spells, in
    either direction: neither copy passes for the other's descriptor."""
    from gateway.session_automation import check_local_automation
    _o, long_copy, _s = _copies('r' * 1024)
    _o, literal_copy, _s = _copies(DIGEST_LITERAL)
    ref = SessionRef('p', 's')
    for identity, request_id in ((DIGEST_LITERAL, long_copy), ('r' * 1024, literal_copy)):
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            check_local_automation(_guard_authority(), ref, _local_row(identity, request_id))


async def _admit_owed(bot, identity):
    authority = bot.authority
    live = authority.sessions[bot.chat]
    from gateway.platforms.event import MessageEvent
    entry = authority.runner.session_store.lookup_by_session_key(live.route)
    event = MessageEvent(text='OWED MESSAGE', source=live.source, internal=True, message_id=identity,
                         metadata={'gateway_session_key': live.route, 'gateway_session_id': entry.session_id})
    return await authority.admit_automation(authority.runner._adapter_for_source(live.source), event, identity)


async def _later(bot):
    return await bot.authority.submit(bot.connection.actor, Submission(
        'later-message', SessionRef(bot.authority.profile_id, bot.chat), {'text': 'LATER MESSAGE'}, 'queue'))


async def _drain_until_settled(bot, count):
    authority, live = bot.authority, bot.authority.sessions[bot.chat]
    del authority._schedule
    authority._schedule(SessionRef(authority.profile_id, bot.chat))

    def settled():
        rows = list_session_admissions(authority.db, session_id=bot.chat, pending_only=False)
        return (len(rows) == count and all(r['status'] == 'terminal' for r in rows)
                and live.task is not None and live.task.done())
    await async_wait_until(settled, timeout=10, what='every owed and later message executed and settled')
    return list_session_admissions(authority.db, session_id=bot.chat, pending_only=False)


@pytest.mark.asyncio
@pytest.mark.parametrize('identity', [IDENTITIES[k] for k in (
    '981-verbatim', '982-digest-root', '1024-digest-root', 'separator-literal', 'copy-shaped-literal')],
    ids=['981-verbatim', '982-digest-root', '1024-digest-root', 'separator-literal', 'copy-shaped-literal'])
async def test_recovered_owed_message_and_later_input_both_execute_through_the_real_fifo(bot, identity):
    """The owed message's copy is ahead of a later input (it was recovered first). The real drain
    runs the copy, which is lost AGAIN (a duplicate execution, accepted); the later input still runs,
    and the second copy runs too. Nothing stays queued."""
    from gateway.session_settlement_recovery import recover_failed_settlement
    from gateway.session_unattended_unknown import settle_unattended_unknown
    from hermes_state_runtime import claim_session_input
    authority = bot.authority
    ref = SessionRef(authority.profile_id, bot.chat)
    authority._schedule = lambda ref: None
    receipt = await _admit_owed(bot, identity)
    claimed = claim_session_input(authority.db, epoch=authority.epoch, session_id=bot.chat)
    assert claimed['admission_id'] == receipt.admission_id
    await recover_failed_settlement(authority, claimed)  # lost before any drain ran it
    assert await settle_unattended_unknown(authority, ref)
    follower = await _later(bot)
    bot.lose[:] = [True, False, False]  # the first copy is lost again
    rows = await _drain_until_settled(bot, 4)
    original = get_session_admission(authority.db, admission_id=receipt.admission_id)
    copies = [r for r in rows if r['admission_id'] not in (receipt.admission_id, follower.admission_id)]
    assert len(copies) == 2 and all(c['payload'] == original['payload'] for c in copies)
    first, second = sorted(copies, key=lambda r: r['seq'])
    assert bot.ran == [(first['request_id'], 'OWED MESSAGE'), ('later-message', 'LATER MESSAGE'),
                       (second['request_id'], 'OWED MESSAGE')], rows
    assert first['request_id'].endswith(SEPARATOR + receipt.admission_id)
    assert second['request_id'].endswith(SEPARATOR + first['admission_id'])
    assert first['request_id'][:-32] == second['request_id'][:-32]
    outcomes = {r['admission_id']: r['outcome'] for r in rows}
    assert outcomes[follower.admission_id] == outcomes[second['admission_id']] == 'completed'
    assert outcomes[first['admission_id']] == outcomes[receipt.admission_id] == 'interrupted'


@pytest.mark.asyncio
@pytest.mark.parametrize('identity', [IDENTITIES[k] for k in (
    'separator-literal', 'copy-shaped-literal', 'digest-shaped-literal', '1024-digest-root')],
    ids=['separator-literal', 'copy-shaped-literal', 'digest-shaped-literal', '1024-digest-root'])
async def test_a_never_recovered_original_with_separator_text_executes_then_its_copy(bot, identity):
    """An accepted original whose identity contains recovery-looking text passes the real pre-claim
    check; lost, its copy runs after the input queued behind it."""
    authority = bot.authority
    authority._schedule = lambda ref: None
    receipt = await _admit_owed(bot, identity)
    follower = await _later(bot)
    bot.lose[:] = [True, False, False]
    rows = await _drain_until_settled(bot, 3)
    (copy,) = [r for r in rows if r['admission_id'] not in (receipt.admission_id, follower.admission_id)]
    assert bot.ran == [(identity, 'OWED MESSAGE'), ('later-message', 'LATER MESSAGE'),
                       (copy['request_id'], 'OWED MESSAGE')], rows
    assert copy['request_id'].endswith(SEPARATOR + receipt.admission_id) and len(copy['request_id']) <= 1024
    assert {r['admission_id']: r['outcome'] for r in rows}[copy['admission_id']] == 'completed'


# --- G3A-02: the route-wake mover's real callers ----------------------------------------------


@pytest.fixture
def discord(monkeypatch):
    # The suite's isolated HERMES_HOME serves the profile, as in test_new_moves_automation_wake.
    from gateway import run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = run.GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    executed = []

    async def turn(event, source, quick_key, run_generation):
        executed.append((event.text, runner.session_store.peek_session_id(quick_key)))
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'reply', 'messages': []}
        return 'reply'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    try:
        yield SimpleNamespace(runner=runner, adapter=adapter, executed=executed)
    finally:
        runner.session_store.close_all_db_handles()


async def _route_with_queued_wake(discord, *, recover, person_lost=False):
    """A served Discord route (one human turn done), then a queued Kanban wake; with ``recover`` the
    wake's turn was lost and settled, leaving only its copy queued. Scheduling stays parked."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_automation import admit_route_wake
    from gateway.session_settlement_recovery import recover_failed_settlement
    from gateway.session_unattended_unknown import settle_unattended_unknown
    from hermes_state_runtime import claim_session_input
    runner = discord.runner
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(discord.adapter)
    # Built once the authority serves the profile, as the connector builds it.
    discord.source = discord.adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    discord.key = runner.session_store._generate_session_key(discord.source)
    await discord.adapter.handle_message(MessageEvent(text='A', source=discord.source, message_id='A'))
    await async_wait_until(lambda: bool(discord.executed) and all(
        l.task is None or l.task.done() for l in authority.sessions.values()), what='the human turn settled')
    old = runner.session_store.peek_session_id(discord.key)
    authority._schedule = lambda ref: None
    assert await admit_route_wake(runner, discord.adapter, discord.source, 'WAKE', 'kanban-wake')
    if person_lost:  # the connector admits in the background: wait for P's committed row
        await discord.adapter.handle_message(MessageEvent(text='P', source=discord.source, message_id='P'))
        await async_wait_until(lambda: any(r['request_id'] == 'P' for r in list_session_admissions(
            authority.db, session_id=old)), what="the person's message committed behind the wake")
    if recover:
        row = claim_session_input(authority.db, epoch=authority.epoch, session_id=old)
        await recover_failed_settlement(authority, row)
        assert await settle_unattended_unknown(authority, SessionRef('default', old))
    if person_lost:  # a person's turn is lost too: it stays unknown, the operator's to resume
        row = claim_session_input(authority.db, epoch=authority.epoch, session_id=old)
        assert row['request_id'] == 'P'
        await recover_failed_settlement(authority, row)
        assert not await settle_unattended_unknown(authority, SessionRef('default', old))
    (wake,) = [r for r in list_session_admissions(authority.db, session_id=old)
               if r['status'] == 'queued' and r['principal_id'].startswith('automation:')]
    return authority, old, wake


async def _rotate(discord, caller):
    from gateway.platforms.event import MessageEvent
    runner = discord.runner
    if caller in ('/new', '/reset'):
        await runner._handle_reset_command(MessageEvent(text=caller, source=discord.source, message_id='cmd'))
    else:  # the compression-exhaustion auto-reset, outside any admission (not deferred)
        entry = runner.session_store.lookup_by_session_key(discord.key)
        await runner._hmwa_compression_exhaustion_reset(
            {'failed': True, 'compression_exhausted': True, 'messages': []}, 'context exhausted',
            entry, discord.key, discord.source)
    return runner.session_store.peek_session_id(discord.key)


@pytest.mark.asyncio
@pytest.mark.parametrize('recover', [False, True], ids=['ordinary-wake', 'recovered-wake'])
@pytest.mark.parametrize('caller', ['/new', '/reset', 'compression-exhausted'])
async def test_the_queued_wake_moves_and_executes_in_the_new_conversation(discord, caller, recover):
    authority, old, wake = await _route_with_queued_wake(discord, recover=recover)
    assert (SEPARATOR in wake['request_id']) is recover
    new = await _rotate(discord, caller)
    assert new != old
    assert not [r for r in list_session_admissions(authority.db, session_id=old) if r['status'] == 'queued']
    (moved,) = [r for r in list_session_admissions(authority.db, session_id=new) if r['status'] == 'queued']
    assert (moved['request_id'], moved['payload']['text']) == (wake['request_id'], 'WAKE')
    del authority._schedule
    await authority._drain(SessionRef('default', new))
    assert [sid for text, sid in discord.executed if text == 'WAKE'] == [new], discord.executed
    final = get_session_admission(authority.db, admission_id=moved['admission_id'])
    assert (final['status'], final['outcome']) == ('terminal', 'completed')


@pytest.mark.asyncio
async def test_a_recovered_wake_behind_a_persons_unknown_turn_stays_for_the_operator(discord):
    """The mover's existing exclusion holds for a copy: nothing moves past an ``unknown`` row, and
    the copy is left queued (not dropped) on the old owner for the operator's resume."""
    authority, old, wake = await _route_with_queued_wake(discord, recover=True, person_lost=True)
    new = await _rotate(discord, '/new')
    assert new != old
    rows = {r['admission_id']: r for r in list_session_admissions(authority.db, session_id=old, pending_only=False)}
    assert rows[wake['admission_id']]['status'] == 'queued'
    assert not list_session_admissions(authority.db, session_id=new, pending_only=False)
    del authority._schedule


@pytest.mark.asyncio
async def test_a_recovered_completion_pinned_to_the_closed_conversation_is_not_moved(discord):
    """A completion stays with the conversation that started its process (#55578), recovered or not;
    only route wakes follow /new. The copy shape never makes the mover parse a request id."""
    from copy import deepcopy
    from gateway.session_unattended_unknown import recovered_request_id
    from hermes_state_runtime import admit_session_input
    authority, old, wake = await _route_with_queued_wake(discord, recover=False)
    payload = deepcopy(wake['payload'])
    completion = '["completion","proc-1","2026-11-08T00:00:00"]'
    payload['native_text_v1']['automation']['identity'] = completion
    payload['native_text_v1']['event']['message_id'] = completion
    copy_id = recovered_request_id({'request_id': completion, 'admission_id': HEX[0], 'payload': payload})
    pinned = admit_session_input(authority.db, epoch=authority.epoch, principal_id=wake['principal_id'],
                                 session_id=old, request_id=copy_id, payload=payload)
    new = await _rotate(discord, '/new')
    assert new != old
    assert get_session_admission(authority.db, admission_id=pinned['admission_id'])['status'] == 'queued'
    assert [r['request_id'] for r in list_session_admissions(authority.db, session_id=new)] == [wake['request_id']]
    del authority._schedule
