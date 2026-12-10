"""A messaging user whose lost turn left an ``unknown`` head is never left waiting.

Upstream pauses the session FIFO behind an ``unknown`` head and tells the user once. The fork keeps
two contracts instead (persistence/sqlite/authority/_admission_store.claim_session_input and
_redelivery; port-portB 1c, 3.2): a follower is claimed past an unknown head (the lost turn itself,
which ran a tool, is never run again and stays ``unknown`` for its Discard), and a lost turn that
reached no tool step is queued again at the next owner ("msg-retry": every message is delivered at
least once). So the next messages run and are answered, and no pause notice is owed.
"""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import queue
import sqlite3
import threading
import time

import importlib.machinery

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon
from tests.gateway.test_native_telegram_startup_recovery import BotAPI, wait_for

PAUSE_MARKER = 'This conversation is paused'


@pytest.mark.asyncio
async def test_messages_behind_an_unknown_head_run_past_it_without_a_pause_notice(tmp_path, monkeypatch):
    """No daemon: the authority alone. Behind a lost head that ran a tool (``unknown``), every
    messaging waiter returns its answer (never hangs, no pause notice): the saved follower and the
    new messages are claimed past the head in FIFO order, and the head is never replayed."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import SessionAuthority
    from gateway.session_contract import SessionActor, Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_ingress import admit_message
    from tests.gateway.test_authority_unknown_resolution import Peer, _restarted_owner_with_unknown_head

    executed = []
    store, authority, ref, unknown, _follower = await _restarted_owner_with_unknown_head(tmp_path, monkeypatch, executed)
    try:
        actor = SessionActor('human', 'p', frozenset({'session:submit'}), 'fixture')

        async def admit_native(event):
            return await authority.submit(actor, Submission(event.text, ref, {'text': event.text}, 'queue'))
        monkeypatch.setattr(authority, 'admit_native', admit_native)
        authority._schedule = lambda ref: SessionAuthority._schedule(authority, ref)
        source = authority.sessions['s'].source
        first = asyncio.create_task(admit_message(authority, MessageEvent(text='one', source=source)))
        second = asyncio.create_task(admit_message(authority, MessageEvent(text='two', source=source)))
        replies = await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert replies == ['ACK_one', 'ACK_two'], replies
        assert executed == ['FOLLOWER', 'one', 'two']
        statuses = {r.request_id: r.status for r in store.persistence.admissions.list(session_id='s', pending_only=False)}
        assert statuses == {'head': 'unknown', 'follower': 'terminal', 'one': 'terminal', 'two': 'terminal'}, statuses
        assert not authority.sessions['s'].pause_notified
        # A restart drain is transient: the saved row runs on the next owner, so the notice must
        # not tell the user to /reset (that would discard the very message that is about to run).
        from gateway.session_ingress import pause_notice
        authority.sessions['s'].pause_notified = False
        draining = pause_notice(authority, ref, 'runtime_draining')
        assert 'restarting' in draining and '/reset' not in draining, draining
        authority.sessions['s'].pause_notified = False
        # The operator discards the lost head; it is never run, nothing else runs again, no notice was owed.
        viewer = AuthorityConnection(authority, Peer(), {'user_id': 'human'})
        await viewer.dispatch({'id': 1, 'method': 'prompt.resolve_unknown', 'params': {
            'session_id': 's', 'admission_id': unknown['admission_id'], 'execution_generation': unknown['generation']}})
        if authority.sessions['s'].task is not None:
            await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == ['FOLLOWER', 'one', 'two']
        assert store.persistence.admissions.get(admission_id=unknown['admission_id']).status == 'terminal'
        assert not authority.sessions['s'].pause_notified
        await viewer.close()
    finally:
        store.close_all_db_handles()


@pytest.mark.skipif(importlib.machinery.PathFinder.find_spec("telegram") is None, reason="python-telegram-bot not installed (on-demand extra)")
@pytest.mark.platforms("linux")
def test_crash_mid_turn_before_any_tool_runs_the_turn_again_and_answers_the_next_messages(tmp_path):
    """Killed mid-turn before any tool step: the next owner queues the lost turn again (msg-retry) and
    runs it, then the next platform messages; none waits behind a paused FIFO, no pause notice is sent."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    bot = ThreadingHTTPServer(('127.0.0.1', 0), BotAPI)
    bot.calls, bot.sent, bot.updates = [], [], queue.Queue()
    for peer in (model, bot):
        threading.Thread(target=peer.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    cfg = {'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
           'gateway': {'multiplex_profiles': False},
           'platforms': {'telegram': {'enabled': True, 'extra': {
               'base_url': f'http://127.0.0.1:{bot.server_port}/bot', 'dm_policy': 'allowlist'}}},
           'auxiliary': {'title_generation': {'enabled': False}},
           'platform_toolsets': {'telegram': []}, 'terminal': {'cwd': str(home)}}
    (home / 'config.yaml').write_text(json.dumps(cfg), encoding='utf-8')
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1',
               TELEGRAM_BOT_TOKEN='987654321:owned-loopback-fixture', TELEGRAM_ALLOWED_USERS='202')

    def rows():
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return {json.loads(payload)['text']: {'session': sid, 'status': status}
                    for sid, status, payload in db.execute(
                        'SELECT target_session_id,status,payload_json FROM session_admissions')}

    def sent_texts():
        # Telegram MarkdownV2 escapes underscores; compare on the unescaped text.
        return [m.get('text', '').replace('\\', '') for m in bot.sent]

    def notices():
        return [t for t in sent_texts() if PAUSE_MARKER in t]

    def diagnostic():
        return repr(rows()) + '\n' + repr(sent_texts()) + '\n' + '\n'.join(
            p.read_text(encoding='utf-8') for p in (home / 'logs').glob('*.log'))

    update_id = 0

    def push(text):
        nonlocal update_id
        update_id += 1
        bot.updates.put({'update_id': update_id, 'message': {
            'message_id': update_id, 'date': int(time.time()),
            'chat': {'id': 202, 'type': 'private', 'first_name': 'Owned'},
            'from': {'id': 202, 'is_bot': False, 'first_name': 'Owned'}, 'text': text}})

    def send(text, status):
        push(text)
        wait_for(lambda: rows().get(text, {}).get('status') == status, diagnostic)

    try:
        with daemon(root, home, env, barrier=False) as (proc, _desc):
            send('WARM_HISTORY', 'terminal')
            send('BLOCK_STARTED', 'started')
            assert model.blocked.wait(20), diagnostic()
            proc.kill()
            assert proc.wait(timeout=10) == -9
        model.release.set()
        with daemon(root, home, env, barrier=False) as (proc, _desc):
            wait_for(lambda: rows()['BLOCK_STARTED']['status'] == 'terminal', diagnostic)
            session = rows()['BLOCK_STARTED']['session']
            send('AFTER_CRASH_ONE', 'terminal')
            send('AFTER_CRASH_TWO', 'terminal')
            for text in ('BLOCK_STARTED', 'AFTER_CRASH_ONE', 'AFTER_CRASH_TWO'):
                wait_for(lambda: any('RECOVERY_ACK_' + text in t for t in sent_texts()), diagnostic)
            after = rows()
            assert after['AFTER_CRASH_ONE']['session'] == after['AFTER_CRASH_TWO']['session'] == session
            assert notices() == [], notices()
        texts = [next(m['content'] for m in reversed(r['messages']) if m['role'] == 'user') for r in model.requests]
        # The lost attempt and its one redelivery, then each following message once, in order.
        assert texts.count('BLOCK_STARTED') == 2, texts
        assert [t for t in texts if 'AFTER_CRASH' in t] == ['AFTER_CRASH_ONE', 'AFTER_CRASH_TWO'], texts
        print(json.dumps({'final_rows': rows()}))
    finally:
        model.release.set()
        for peer in (model, bot):
            peer.shutdown()
            peer.server_close()
