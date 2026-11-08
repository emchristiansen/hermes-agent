"""A restarted owner drains every session whose lost turn is no person's to resolve, with no new input.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

G3A-BOOT-01: an owner died while running an unattended message A, with a person's message B queued behind
it. Boot fences A ``unknown`` and settles it with a queued copy (``settle_recovered_unattended``), except
where it cannot: a correlated Bot Chat delivery is Bot Chat's to recover from the owner loop, and a copy,
settlement or cleanup write can fail. The boot schedule (``recover_local_sessions(schedule=True)``) then
skipped the session, so neither A nor B ran until someone sent a new message. Here the real store, Bot
Chat ingress and drain run from boot alone: A is delivered (again: a duplicate is acceptable) and B runs.
A person's own lost turn still holds its session for that person (GW-10).
"""
import asyncio
import sqlite3

import pytest

from gateway.session_contract import SessionRef, Submission
from tests.gateway.test_bot_delivery_lost_redelivery import KEY

pytest_plugins = ('tests.gateway.test_bot_delivery_lost_redelivery',)  # its ``bot`` fixture


def _once(monkeypatch, target, aid, admission_id_of):
    """``target`` (``module.name``) raising a storage error on its first call for ``aid``."""
    module, name = target.rsplit('.', 1)
    import importlib
    module = importlib.import_module(module)
    original = getattr(module, name)
    calls = []

    def faulted(*args, **kwargs):
        if admission_id_of(*args, **kwargs) == aid:
            calls.append(name)
            if len(calls) == 1:
                raise sqlite3.OperationalError(f'injected boot {name} failure')
        return original(*args, **kwargs)
    monkeypatch.setattr(module, name, faulted)
    return calls


FAULTS = {
    'copy-write': ('gateway.session_unattended_unknown.readmit_lost_message', lambda db, epoch, row: row['admission_id']),
    'resolution-write': ('hermes_state_runtime.resolve_unknown_session_input', lambda db, **kw: kw['admission_id']),
    'media-cleanup': ('gateway.session_ingress_media.release_admission_media', lambda db, admission_id: admission_id),
}
CASES = [('automation', None), *(('automation', fault) for fault in FAULTS), ('correlated-bot', None),
         ('person', None)]


async def _lost_head(bot, kind):
    """The dead owner's claimed head A, with B queued behind it."""
    from gateway import session_bot
    from hermes_state_runtime import admit_session_input, claim_session_input
    old = bot.authority
    old._schedule = lambda ref: None
    if kind == 'correlated-bot':
        aid = (await session_bot.deliver(bot.connection, dict(id=KEY, profile='default', message='A OWED')))[
            'admission_id']
    elif kind == 'person':
        aid = (await old.submit(bot.connection.actor, Submission(
            'a-person', SessionRef('default', bot.chat), {'text': 'A OWED'}, 'queue'))).admission_id
    else:
        live = old.sessions[bot.chat]
        entry = old.runner.session_store.lookup_by_session_key(live.route)
        payload = {'text': 'A OWED', 'local_automation_v1': {
            'identity': 'completion-1', 'owner': bot.chat, 'route': live.route, 'target': entry.session_id}}
        aid = admit_session_input(old.db, epoch=old.epoch, principal_id='automation:' + live.route,
                                  session_id=bot.chat, request_id='completion-1', payload=payload)['admission_id']
    await old.submit(bot.connection.actor, Submission(
        'b-before-restart', SessionRef('default', bot.chat), {'text': 'B LATER'}, 'queue'))
    assert claim_session_input(old.db, epoch=old.epoch, session_id=bot.chat)['admission_id'] == aid
    old.db.append_message(bot.chat, 'user', 'A OWED')
    return aid


async def _stop_watchers(authority):
    tasks = [t for _aid, t, _future in list(getattr(authority, '_bot_reply_watchers', {}).values()) if not t.done()]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,fault', CASES, ids=[f'{k}-{f or "clean"}' for k, f in CASES])
async def test_boot_alone_runs_the_lost_message_and_the_one_behind_it(bot, monkeypatch, kind, fault):
    from gateway import session_bot
    from gateway.config import Platform
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local_recovery import local_adapter_map, recover_local_sessions
    from hermes_state_runtime import list_session_admissions
    aid = await _lost_head(bot, kind)
    old = bot.authority
    # The old process has stopped; no live producer is touched.
    old.retiring = old.retired = True
    await _stop_watchers(old)
    adapters = local_adapter_map(old)
    if getattr(adapters.get(Platform.LOCAL), 'authority', None) is old:
        adapters.pop(Platform.LOCAL)
    calls = _once(monkeypatch, FAULTS[fault][0], aid, FAULTS[fault][1]) if fault else None
    new = await initialize_session_authority(old.runner, profile_id='default', instance_id='boot-successor')
    bot.authority = bot.connection.authority = new
    schedules = []
    real = new._schedule

    def schedule(ref):
        schedules.append(ref.session_id)
        return real(ref)
    monkeypatch.setattr(new, '_schedule', schedule)
    try:
        await session_bot.recover_bot_deliveries(new)
        recover_local_sessions(new, schedule=True)
        for live in list(new.sessions.values()):
            if live.task is not None:
                await live.task
        rows = {r['request_id']: r for r in list_session_admissions(new.db, session_id=bot.chat, pending_only=False)}
        texts = [text for _request, text in bot.ran]
        if calls is not None:
            assert calls, 'the injected boot fault site was never reached'
        if kind == 'person':
            # Only the person may say whether to send it again; B waits behind it, the pause notice told them.
            assert schedules == [] and texts == []
            assert rows['a-person']['status'] == 'unknown' and rows['b-before-restart']['status'] == 'queued'
            return
        assert schedules, 'boot registered no drain for messages accepted before the restart'
        assert 'A OWED' in texts and 'B LATER' in texts, (texts, rows)
        assert rows['b-before-restart']['status'] == 'terminal'
        assert all(row['status'] == 'terminal' for row in rows.values()), rows
    finally:
        await _stop_watchers(new)
