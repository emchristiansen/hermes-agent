"""A captured answer that commits with an unattended resolution reaches its chat whatever fails around it.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

G3A-POSTCOMMIT-01: a Kanban wake finished in this owner, but its settlement write failed, so it is
``unknown`` with its exact answer captured (``pending_results``) and its reply retained
(``unsettled_deliveries``). The owner's drain resolves it as its own (``resolve_unknown_as_owner``), and
the captured answer commits with the resolution. The resolution's follow-up dropped the captured answer
before its media cleanup and sent the reply only after it, so a cleanup failure left the reply behind; the
drain's retry then found the row terminal, no longer knew the answer was owed, and dropped the reply.

Each fault below runs through the real Discord ingress, store and drain. In every case the reply goes once
to the exact chat it was owed to, the wake never runs again, and the person's message queued behind it runs.
"""
import sqlite3
import sys

import pytest

from gateway.session_contract import SessionRef
from hermes_state_runtime import get_session_admission, list_session_admissions
from tests.waiting import async_wait_until
from tests.gateway.test_recovered_identity_paths import _route_with_queued_wake

pytest_plugins = ('tests.gateway.test_recovered_identity_paths',)  # its ``discord`` fixture


def _once(monkeypatch, module, name, fault, match, *, after=False):
    """``module.name`` raising ``fault`` on its first call ``match`` accepts (``after``: once the real
    call returned). Returns the matching calls."""
    original = getattr(module, name)
    calls = []

    def faulted(*args, **kwargs):
        if not match(*args, **kwargs):
            return original(*args, **kwargs)
        calls.append(name)
        if not after and len(calls) == 1:
            raise fault
        result = original(*args, **kwargs)
        if after and len(calls) == 1:
            raise fault
        return result
    monkeypatch.setattr(module, name, faulted)
    return calls


def _cleanup(monkeypatch, owner, aid):
    from gateway import session_ingress_media
    return _once(monkeypatch, session_ingress_media, 'release_admission_media',
                 sqlite3.OperationalError('injected media cleanup failure'),
                 lambda db, admission_id: admission_id == aid)


def _commit_uncertain(monkeypatch, owner, aid):
    from gateway import session_authority
    return _once(monkeypatch, session_authority, 'resolve_unknown_session_input',
                 sqlite3.OperationalError('injected failure after the resolution committed'),
                 lambda db, **kw: kw['admission_id'] == aid, after=True)


def _follow_up(monkeypatch, owner, aid):
    """The resolution's own follow-up fails after its cleanup: its FIFO publication."""
    calls = []
    original = owner._publish_pending

    def faulted(ref):
        if sys._getframe(1).f_code.co_name == '_resolved_unknown':
            calls.append(ref)
            if len(calls) == 1:
                raise OSError('injected follow-up failure')
        return original(ref)
    monkeypatch.setattr(owner, '_publish_pending', faulted)
    return calls


def _precommit(monkeypatch, owner, aid):
    from gateway import session_results
    return _once(monkeypatch, session_results, 'close_discarded_turn',
                 sqlite3.OperationalError('injected resolution write failure'),
                 lambda db, conn, row, *a, **kw: row['admission_id'] == aid)


FAULTS = {'none': None, 'cleanup': _cleanup, 'commit-uncertain': _commit_uncertain,
          'follow-up': _follow_up, 'precommit': _precommit}


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', FAULTS)
async def test_a_committed_captured_answer_reaches_its_chat_past_every_fault(discord, monkeypatch, fault):
    from gateway import session_ingress, session_results
    from gateway import session_settlement_recovery as recovery
    from gateway.platforms.event import MessageEvent
    owner, sid, wake = await _route_with_queued_wake(discord, recover=False)
    aid = wake['admission_id']
    ref = SessionRef('default', sid)
    sent = []

    async def transport(adapter, event, route, response):
        sent.append((event.source.chat_id, route, response))
    monkeypatch.setattr(session_ingress, 'deliver_response', transport)
    finish = session_results.finish_result

    def unwritten(*args, **kwargs):
        if kwargs['row']['admission_id'] == aid:
            raise sqlite3.OperationalError('injected settlement write failure')
        return finish(*args, **kwargs)
    monkeypatch.setattr(session_results, 'finish_result', unwritten)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', ())
    monkeypatch.setattr('gateway.session_unattended_unknown._OWED_RETRY_MIN_S', .01)
    try:
        await owner._drain(ref)
        assert get_session_admission(owner.db, admission_id=aid)['status'] == 'unknown'
        assert aid in owner.pending_results and aid in session_ingress._registry(owner, 'unsettled_deliveries')
        assert sent == []
        monkeypatch.setattr(session_results, 'finish_result', finish)
        # A person's message waits behind the unknown wake.
        await discord.adapter.handle_message(MessageEvent(text='B', source=discord.source, message_id='B'))
        await async_wait_until(lambda: any(r['request_id'] == 'B' for r in list_session_admissions(
            owner.db, session_id=sid)), what="the person's message committed behind the wake")
        calls = FAULTS[fault](monkeypatch, owner, aid) if FAULTS[fault] else None
        await owner._drain(ref)
        if calls is not None:
            assert calls, 'the injected fault site was never reached'
        assert session_results.admission_result(owner.db, aid)['result']['final_response'] == 'reply'
        assert [text for text, _sid in discord.executed] == ['A', 'WAKE', 'B']  # the wake ran once; B ran
        # The wake's answer reached its own chat (at least once: a duplicate would be acceptable).
        assert sent and set(sent) == {('42', discord.key, 'reply')}, sent
        assert aid not in session_ingress._registry(owner, 'unsettled_deliveries')
        assert aid not in owner.pending_results and aid not in owner.pending_deliveries
    finally:
        del owner._schedule
