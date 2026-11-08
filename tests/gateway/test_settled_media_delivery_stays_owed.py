"""A committed reply's attachments stay owed until the file itself is delivered (at least once).

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

DS-MEDIA-01 (r14 assessment t_b4cb2d8a, REPAIRS9482 item 5): a ``caption + MEDIA:<file>`` answer whose
delivery failed before extraction was owed as its raw text, and the retry sent the literal ``MEDIA:`` path,
not the file; when the caption was delivered but the file's send raised or returned a failed result, the
caption's ledger row stood for the whole reply and nothing kept the file owed. Now the whole committed
response is owed with its attachments to its exact chat (``base_delivery_ledger.owed_media_content``), and
the existing retry worker and boot recovery send it through the adapter's own extraction and attachment
delivery (``send_owed_row``): the file's exact bytes, with no model turn, job, manual drain or new input. A
refusal keeps its deadline; a failure notice is not a delivery; a resent caption is an accepted duplicate.

Real authority, store, drain, settlement, extraction, attachment routing, ledger and retry worker; only the
model turn and the Discord transport are stand-ins, and the retry backoff is shortened for the test.
"""
import asyncio
import time
from pathlib import Path

import pytest

from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.session_contract import SessionRef
from hermes_state_runtime import list_session_admissions
from tests.gateway.test_settled_delivery_failure_stays_owed import _captured_unknown_wake, _ledger
from tests.waiting import async_wait_until

pytest_plugins = ('tests.gateway.test_recovered_identity_paths',)  # its ``discord`` fixture

FILE_BYTES = b'exact attachment bytes\n'


def _transport(discord, monkeypatch, document_faults=()):
    """Record every text and document the Discord transport accepts; ``document_faults`` fail the first
    document sends in turn (an exception is raised, a SendResult is returned)."""
    sends, docs, attempts = [], [], []
    faults = list(document_faults)

    async def send(chat_id, content, reply_to=None, metadata=None):
        sends.append((chat_id, content))
        return SendResult(success=True, message_id='accepted')

    async def send_document(chat_id, file_path, caption=None, reply_to=None, metadata=None, **kwargs):
        attempts.append(chat_id)
        if faults:
            fault = faults.pop(0)
            if isinstance(fault, BaseException):
                raise fault
            return fault
        docs.append((chat_id, Path(file_path).read_bytes()))
        return SendResult(success=True, message_id='accepted-file')
    monkeypatch.setattr(discord.adapter, 'send', send)
    monkeypatch.setattr(discord.adapter, 'send_document', send_document)
    return sends, docs, attempts


def _answers(discord, monkeypatch, answers):
    """The model turn answers each input text from ``answers`` (the fixture's own turn still runs)."""
    from gateway.session_results import execution_result
    turn = discord.runner._handle_message_with_agent

    async def answer(event, *args, **kwargs):
        response = await turn(event, *args, **kwargs)
        text = answers.get(event.text, response)
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': text, 'messages': []}
        return text
    monkeypatch.setattr(discord.runner, '_handle_message_with_agent', answer)


def _fast_retry(discord, monkeypatch):
    from gateway import delivery_ledger as dl
    discord.runner._running = True  # the retry worker runs only while the gateway does
    monkeypatch.setattr(dl, '_RETRY_BACKOFF_SECONDS', (.05,))  # test-only backoff, the same worker
    monkeypatch.setattr(dl, 'FLOOD_RETRY_SLACK_SECONDS', .01)


async def _media_wake(discord, monkeypatch, tmp_path, *, document_faults=(), retry=True):
    """A Kanban wake answered ``caption + MEDIA:<file>`` and was fenced unknown with the answer captured; a
    person's B waits behind it. Normal scheduling is restored before the disputed delivery runs."""
    media = tmp_path / 'payload.txt'
    media.write_bytes(FILE_BYTES)
    _answers(discord, monkeypatch, {'WAKE': f'A exact caption\nMEDIA:{media}', 'B': 'B reply'})
    owner, sid = await _captured_unknown_wake(discord, monkeypatch)
    sends, docs, attempts = _transport(discord, monkeypatch, document_faults)
    if retry:
        _fast_retry(discord, monkeypatch)
    else:  # no live retry: only a later owner recovers the row
        monkeypatch.setattr(discord.runner, '_schedule_flood_redelivery', lambda platform, profile=None: None,
                            raising=False)
    await discord.adapter.handle_message(MessageEvent(text='B', source=discord.source, message_id='B'))
    await async_wait_until(lambda: any(r['request_id'] == 'B' for r in list_session_admissions(
        owner.db, session_id=sid)), what="the person's message committed behind the wake")
    return owner, sid, sends, docs, attempts


def _start(owner, sid):
    del owner._schedule  # the actual SessionAuthority._schedule, as a serving owner runs it
    owner._schedule(SessionRef('default', sid))


async def _stop(discord, owner=None):
    discord.runner._running = False
    tasks = set(discord.adapter._background_tasks) | set(getattr(discord.runner, '_background_tasks', ()))
    tasks |= set(getattr(discord.runner, '_flood_redelivery_tasks', {}).values())
    if owner is not None:
        tasks |= {live.task for live in owner.sessions.values() if live.task is not None}
        tasks |= set(getattr(owner, '_mutation_tasks', ()))
    tasks = {task for task in tasks if task is not asyncio.current_task() and not task.done()}
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _owed_media_rows():
    """Ledger rows owing the committed response itself, its ``MEDIA:`` attachment with it."""
    return [row for row in _ledger() if 'MEDIA:' in row['content']]


def _fault_once(monkeypatch, target, name, carries_the_file):
    """``target.name`` raising once, on its first call for the wake's reply (``carries_the_file``): the
    person's B, delivered meanwhile through the same adapter, may reach it first in either order."""
    original, calls = getattr(target, name), []

    async def faulted(*args, **kwargs):
        if carries_the_file(*args):
            calls.append(name)
            if len(calls) == 1:
                raise OSError(f'injected {name} failure')
        return await original(*args, **kwargs)
    monkeypatch.setattr(target, name, faulted)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['extract-raises', 'document-raises', 'document-failed-result',
                                   'attachments-step-raises'])
async def test_the_committed_file_reaches_its_chat_through_the_retry_worker(discord, monkeypatch, tmp_path, fault):
    """Before extraction, or after the caption was delivered: the existing worker sends the file's bytes."""
    document_faults = {'document-raises': [OSError('document transport disconnect')],
                       'document-failed-result': [SendResult(success=False, error='document upload failed')]}
    owner, sid, sends, docs, attempts = await _media_wake(
        discord, monkeypatch, tmp_path, document_faults=document_faults.get(fault, ()))
    calls = None
    if fault == 'extract-raises':
        calls = _fault_once(monkeypatch, discord.adapter, '_extract_response_content',
                            lambda response, *_: 'MEDIA:' in str(response))
    elif fault == 'attachments-step-raises':
        calls = _fault_once(monkeypatch, discord.adapter, '_deliver_attachments',
                            lambda _event, extracted, *_: bool(extracted.images or extracted.media_files or extracted.local_files))
    try:
        _start(owner, sid)
        await async_wait_until(lambda: ('42', 'B reply') in sends, what="the person's B delivered meanwhile")
        await async_wait_until(lambda: docs, what='the committed file delivered by the retry worker')
        await async_wait_until(lambda: all(row['state'] == 'delivered' for row in _owed_media_rows()),
                               what='the owed attachments recorded delivered')
    finally:
        await _stop(discord, owner)
    if calls is not None:
        assert calls, 'the injected fault site was never reached'
    assert docs == [('42', FILE_BYTES)]  # the exact bytes, to the exact chat
    assert [text for text, _sid in discord.executed].count('WAKE') == 1  # no model turn ran again
    assert any(chat == '42' and content.endswith('A exact caption') for chat, content in sends)
    assert not [content for _chat, content in sends if 'MEDIA:' in content], sends  # never the path as text
    assert all(chat == '42' for chat, _content in sends) and set(attempts) == {'42'}
    (owed,) = _owed_media_rows()
    assert owed['chat'] == '42'


@pytest.mark.asyncio
async def test_a_refused_file_keeps_the_refusal_deadline(discord, monkeypatch, tmp_path):
    """The platform refused the file for 900 s: no resend before that, then the bytes are delivered."""
    from gateway import delivery_ledger as dl
    refusal = SendResult(success=False, error='flood_control:900', retry_after=900)
    owner, sid, sends, docs, attempts = await _media_wake(discord, monkeypatch, tmp_path, document_faults=[refusal])
    try:
        _start(owner, sid)
        await async_wait_until(lambda: ('42', 'B reply') in sends, what="the person's B delivered meanwhile")
        await async_wait_until(lambda: _owed_media_rows(), what='the refused file owed')
        (owed,) = _owed_media_rows()
        assert (owed['state'], owed['error']) == ('failed', 'flood_control:900'), owed
        assert dl.sweep_failed_for_runtime('discord', now=time.time() + 60) == []  # not inside the wait
        assert attempts == ['42'] and docs == []
        claimed = dl.sweep_failed_for_runtime('discord', now=time.time() + 901)
        assert [row['obligation_id'] for row in claimed] == [owed['id']]
        await discord.runner._redeliver_claimed_obligations(claimed)
    finally:
        await _stop(discord, owner)
    assert docs == [('42', FILE_BYTES)]
    assert [row['state'] for row in _owed_media_rows()] == ['delivered']


@pytest.mark.asyncio
async def test_the_owed_file_reaches_its_chat_through_a_later_owner_after_this_one_dies(
        discord, monkeypatch, tmp_path):
    """The owed row outlives its owner: the next owner's boot recovery sends the file's bytes."""
    from gateway import delivery_ledger as dl
    owner, sid, sends, docs, _attempts = await _media_wake(
        discord, monkeypatch, tmp_path, document_faults=[OSError('document transport disconnect')], retry=False)
    try:
        _start(owner, sid)
        await async_wait_until(lambda: ('42', 'B reply') in sends, what="the person's B delivered meanwhile")
        await async_wait_until(lambda: _owed_media_rows(), what='the file owed')
        (owed,) = _owed_media_rows()
        with dl._connect() as conn:  # this owner died before its retry ran
            conn.execute('UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1 '
                         'WHERE obligation_id=?', (owed['id'],))
        assert docs == []
        claimed = await discord.runner._claim_pending_obligations()  # the next owner's boot recovery
        assert [row for row in claimed if row['obligation_id'] == owed['id']], claimed
        await discord.runner._redeliver_claimed_obligations(claimed)
    finally:
        await _stop(discord, owner)
    assert docs == [('42', FILE_BYTES)]
    assert [text for text, _sid in discord.executed].count('WAKE') == 1


@pytest.mark.asyncio
async def test_a_live_answer_whose_file_failed_stays_owed(discord, monkeypatch, tmp_path):
    """The ordinary live path (a person's message answered through its waiting adapter lifecycle): a
    failed file result is no delivery and its notice no substitute; the worker delivers the bytes."""
    from gateway.session_authority import initialize_session_authority
    media = tmp_path / 'chart.txt'
    media.write_bytes(FILE_BYTES)
    _answers(discord, monkeypatch, {'A': f'Here is the chart\nMEDIA:{media}'})
    runner = discord.runner
    owner = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(discord.adapter)
    source = discord.adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    sends, docs, attempts = _transport(discord, monkeypatch, [SendResult(success=False, error='upload failed')])
    _fast_retry(discord, monkeypatch)
    try:
        await discord.adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
        await async_wait_until(lambda: docs, what='the failed file delivered by the retry worker')
        await async_wait_until(lambda: all(row['state'] == 'delivered' for row in _owed_media_rows()),
                               what='the owed attachments recorded delivered')
    finally:
        await _stop(discord, owner)
    assert attempts == ['42', '42'] and docs == [('42', FILE_BYTES)]
    assert [text for text, _sid in discord.executed] == ['A']  # answered once, never re-run
    assert not [content for _chat, content in sends if 'MEDIA:' in content], sends
