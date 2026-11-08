"""A settled reply whose delivery raises before the delivery ledger takes it stays owed (at least once).

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

G3A-POSTCOMMIT-01 boundary (owner 9232, DS-REPAIR9232): a Kanban wake's captured answer commits with its
resolution and is handed to ``session_ingress.deliver_settled``. When anything before the ledgered send
raises or is cancelled (content extraction, the profile scope), the reply had no ledger row, no registry
entry and no crash marker left: it was gone. Now it is written as owed through the adapter's own owed-reply
path, the existing retry timer is armed, and the retry delivers it to its exact chat (a duplicate of anything
the failed attempt handed over is accepted). A raise AFTER the ledger took the reply adds nothing: the
ledger's own row (and any refusal deadline) governs. The wake never runs again; the person's B behind it runs
without waiting for A's recovery.
"""
import asyncio
import sqlite3

import pytest

from gateway.session_contract import SessionRef
from hermes_state_runtime import get_session_admission, list_session_admissions
from tests.gateway.test_recovered_identity_paths import _route_with_queued_wake
from tests.waiting import async_wait_until

pytest_plugins = ('tests.gateway.test_recovered_identity_paths',)  # its ``discord`` fixture


def _ledger():
    from gateway import delivery_ledger as dl
    with dl._connect() as conn:
        return [dict(zip(('id', 'state', 'chat', 'content', 'error'), row)) for row in conn.execute(
            'SELECT obligation_id, state, chat_id, content, last_error FROM delivery_obligations ORDER BY rowid')]


async def _captured_unknown_wake(discord, monkeypatch):
    """A Kanban wake ran and answered, its settlement write failed: ``unknown`` with the answer captured."""
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    owner, sid, wake = await _route_with_queued_wake(discord, recover=False)
    # The route's human turn answered 'reply' too, sent by its adapter lifecycle after its session task
    # ended: wait for that delivery, so a late send of it is never read as the wake's (r16 DSLANE).
    await async_wait_until(lambda: [row for row in _ledger() if row['chat'] == '42' and row['content'] == 'reply'
                                    and row['state'] == 'delivered'], what="the human turn's own reply delivered")
    aid = wake['admission_id']
    finish = session_results.finish_result

    def unwritten(*args, **kwargs):
        if kwargs['row']['admission_id'] == aid:
            raise sqlite3.OperationalError('injected settlement write failure')
        return finish(*args, **kwargs)
    monkeypatch.setattr(session_results, 'finish_result', unwritten)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', ())
    monkeypatch.setattr('gateway.session_unattended_unknown._OWED_RETRY_MIN_S', .01)
    await owner._drain(SessionRef('default', sid))
    assert get_session_admission(owner.db, admission_id=aid)['status'] == 'unknown'
    monkeypatch.setattr(session_results, 'finish_result', finish)
    return owner, sid


def _fault_once(monkeypatch, target, name, fault, mine=lambda *args, **kwargs: True):
    """Raise ``fault`` on the first call ``mine`` selects; any other call (another turn's) runs unchanged."""
    original = getattr(target, name)
    calls = []

    async def faulted(*args, **kwargs):
        if mine(*args, **kwargs):
            calls.append(name)
            if len(calls) == 1:
                raise fault
        return await original(*args, **kwargs)
    monkeypatch.setattr(target, name, faulted)
    return calls


def _wakes(response, event, *args, **kwargs):
    return event.internal  # the Kanban wake's own extraction, never a person's reply (A, B)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['none', 'extract-raises', 'extract-cancelled', 'scope-raises',
                                   'raise-after-ledger-handoff', 'platform-refusal'])
async def test_a_committed_reply_whose_delivery_raises_stays_owed_and_is_delivered(discord, monkeypatch, fault):
    from gateway import delivery_ledger as dl
    from gateway import session_ingress
    from gateway.platforms.event import MessageEvent
    owner, sid = await _captured_unknown_wake(discord, monkeypatch)
    ref = SessionRef('default', sid)
    adapter = discord.adapter
    sends, armed = [], []
    send = adapter.send

    async def recording_send(chat_id, content, reply_to=None, metadata=None):
        sends.append((chat_id, content))
        if fault == 'platform-refusal' and content == 'reply':  # a genuine refusal with its own deadline
            from gateway.platforms.base import SendResult
            return SendResult(success=False, error='flood_control:900', retry_after=900)
        return await send(chat_id, content, reply_to=reply_to, metadata=metadata)
    monkeypatch.setattr(adapter, 'send', recording_send)
    monkeypatch.setattr(discord.runner, '_schedule_flood_redelivery',
                        lambda platform, profile=None: armed.append((platform, profile)), raising=False)
    turn = discord.runner._handle_message_with_agent

    async def answers_b_apart(event, *args, **kwargs):  # B's own reply is told apart from the wake's
        from gateway.session_results import execution_result
        response = await turn(event, *args, **kwargs)
        if event.text != 'B':
            return response
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'B reply', 'messages': []}
        return 'B reply'
    monkeypatch.setattr(discord.runner, '_handle_message_with_agent', answers_b_apart)
    # A person's message waits behind the unknown wake.
    await adapter.handle_message(MessageEvent(text='B', source=discord.source, message_id='B'))
    await async_wait_until(lambda: any(r['request_id'] == 'B' for r in list_session_admissions(
        owner.db, session_id=sid)), what="the person's message committed behind the wake")
    calls = None
    if fault in ('extract-raises', 'extract-cancelled'):
        calls = _fault_once(monkeypatch, adapter, '_extract_response_content', RuntimeError('injected extraction')
                            if fault == 'extract-raises' else asyncio.CancelledError(), mine=_wakes)
    elif fault == 'scope-raises':
        calls = _fault_once(monkeypatch, session_ingress, '_execution_scope', OSError('injected profile scope'))
    elif fault == 'raise-after-ledger-handoff':  # the ledger owns the reply, then the attachments step raises
        calls = _fault_once(monkeypatch, adapter, '_deliver_attachments', RuntimeError('injected attachments'))
    rows_before = len(_ledger())
    try:
        await owner._drain(ref)
    except asyncio.CancelledError:
        assert fault == 'extract-cancelled'
    if calls is not None:
        assert calls, 'the injected fault site was never reached'
    executed = [text for text, _sid in discord.executed]
    assert executed.count('WAKE') == 1  # the lost turn never runs again
    if fault != 'extract-cancelled':  # a cancelled drain is rescheduled by its owner; B is checked below
        assert executed[-1] == 'B'  # B ran without waiting for A's delivery
    new = _ledger()[rows_before:]
    if fault in ('none', 'raise-after-ledger-handoff', 'platform-refusal'):
        # The ledgered send took the reply: no extra owed row is invented (its own row governs any retry).
        assert all(row['error'] != 'settled delivery raised' for row in new), new
        assert ('42', 'reply') in sends
        if fault == 'platform-refusal':  # the refusal and its deadline stay the ledger row's own
            (row,) = [row for row in new if row['chat'] == '42' and row['content'] == 'reply']
            assert row['state'] == 'failed' and 'flood_control' in (row['error'] or ''), row
            assert dl.sweep_failed_for_runtime('discord', now=dl.time.time() + 60) == []  # not before 900 s
        return
    await async_wait_until(lambda: armed and [row for row in _ledger()[rows_before:] if row['chat'] == '42' and row[
        'content'] == 'reply' and row['state'] == 'failed'], what="the wake's reply written as owed, its retry armed")
    (owed,) = [row for row in _ledger()[rows_before:] if row['chat'] == '42' and row['content'] == 'reply'
               and row['state'] == 'failed']
    assert owed['error'] == 'settled delivery raised' and armed, (new, armed)
    assert ('42', 'reply') not in sends  # not delivered yet: the failed attempt never reached the platform
    # The existing retry timer's sweep delivers it to its exact chat.
    claimed = dl.sweep_failed_for_runtime('discord', now=dl.time.time() + 3600)
    await discord.runner._redeliver_claimed_obligations(claimed)
    assert [chat for chat, content in sends if content.endswith('reply')].count('42') >= 1
    assert all(row['state'] == 'delivered' for row in _ledger() if row['id'] == owed['id'])
    if fault == 'extract-cancelled':
        await owner._drain(ref)
        assert [text for text, _sid in discord.executed][-1] == 'B'
    del owner._schedule


@pytest.mark.asyncio
async def test_an_owed_settled_reply_reaches_its_chat_through_a_later_owner_after_this_one_dies(discord, monkeypatch):
    """The owed row this owner wrote is recovered by the existing boot path once the owner is dead."""
    from gateway import delivery_ledger as dl
    owner, sid = await _captured_unknown_wake(discord, monkeypatch)
    adapter = discord.adapter
    sends = []
    send = adapter.send

    async def recording_send(chat_id, content, reply_to=None, metadata=None):
        sends.append((chat_id, content))
        return await send(chat_id, content, reply_to=reply_to, metadata=metadata)
    monkeypatch.setattr(adapter, 'send', recording_send)
    monkeypatch.setattr(discord.runner, '_schedule_flood_redelivery', lambda platform, profile=None: None,
                        raising=False)
    _fault_once(monkeypatch, adapter, '_extract_response_content', RuntimeError('injected extraction'), mine=_wakes)
    await owner._drain(SessionRef('default', sid))
    await async_wait_until(lambda: [row for row in _ledger() if row['error'] == 'settled delivery raised'],
                           what="the wake's reply written as owed")
    with dl._connect() as conn:  # this owner died before its retry ran
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1 "
                     "WHERE last_error='settled delivery raised'")
    assert ('42', 'reply') not in sends
    claimed = await discord.runner._claim_pending_obligations()  # the next owner's boot recovery claims it
    assert [row['obligation_id'] for row in claimed if row['chat_id'] == '42'], claimed
    await discord.runner._redeliver_claimed_obligations(claimed)  # and its boot sends deliver it
    await async_wait_until(lambda: any(chat == '42' and content.endswith('reply') for chat, content in sends),
                           what='the owed reply delivered by the next owner')
    del owner._schedule
