"""Retained consultation answers use the owner's actual automation admission."""
import asyncio

import pytest

from tests.gateway.test_session_bot_retry import _admissions, _settle_quietly

pytest_plugins = ('tests.gateway.test_session_bot_retry',)


@pytest.mark.asyncio
async def test_return_is_acknowledged_only_after_real_admission_settles(bot, monkeypatch):
    from gateway import session_finite
    running, release = asyncio.Event(), asyncio.Event()
    async def held(authority, ref, row):
        running.set()
        await asyncio.wait_for(release.wait(), 10)
        return 'completed'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', held)
    from agent.side_question import TerminalConsultationStore
    from gateway.session_worker_consultation import admit_consultation_return

    store = TerminalConsultationStore(bot.authority.db)
    store.put_request(bot.chat, 'question', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'question', {'request_id': 'question', 'subject_session_id': 'subject',
                                            'answer': 'fixture answer'})
    item = store.pending_returns(bot.chat)[0]
    assert await admit_consultation_return(bot.authority, item) is False
    await asyncio.wait_for(running.wait(), 10)
    assert store.pending_returns(bot.chat)
    release.set()
    await _settle_quietly(bot)
    rows = _admissions(bot)
    assert len(rows) == 1 and rows[0]['outcome'] == 'completed'
    assert await admit_consultation_return(bot.authority, item) is True
    assert len(_admissions(bot)) == 1


@pytest.mark.asyncio
async def test_scheduled_returns_start_later_delivery_while_earlier_is_held(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    for request in ('earlier', 'later'):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject',
                                             'answer': request})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    entered, release, later = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def admit(_authority, item):
        if item['request_id'] == 'earlier':
            entered.set()
            await release.wait()
        else:
            later.set()
        return False
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    task = authority._consultation_scans[bot.chat]['task']
    try:
        await asyncio.wait_for(entered.wait(), 10)
        await asyncio.wait_for(later.wait(), 10)
        assert len(store.pending_returns(bot.chat)) == 2
    finally:
        release.set()
        await asyncio.wait_for(task, 10)


@pytest.mark.asyncio
async def test_new_return_rescan_proceeds_while_earlier_admission_waits(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    def retain(request):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject', 'answer': request})
    retain('earlier')
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    entered, release, later = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def admit(_authority, item):
        if item['request_id'] == 'earlier':
            entered.set()
            await release.wait()
        else:
            later.set()
        return False
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        await asyncio.wait_for(entered.wait(), 5)
        from gateway.session_runtime_workers import mutation_tasks
        assert authority._consultation_deliveries[(bot.chat, 'earlier')]['task'] in mutation_tasks(authority)
        retain('later')
        consultation.schedule_consultations(authority, bot.chat)
        await asyncio.wait_for(later.wait(), 3)
    finally:
        release.set()
        state = authority._consultation_scans.get(bot.chat)
        if state:
            await asyncio.wait_for(state['task'], 10)


@pytest.mark.asyncio
async def test_rescan_during_active_delivery_is_not_lost(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    store.put_request(bot.chat, 'earlier', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'earlier', {'request_id': 'earlier', 'subject_session_id': 'subject', 'answer': 'answer'})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    entered, release, repeated = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []
    async def admit(_authority, item):
        calls.append(item['request_id'])
        if len(calls) == 1:
            entered.set()
            await release.wait()
        else:
            repeated.set()
        return False
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        await asyncio.wait_for(entered.wait(), 5)
        consultation.schedule_consultations(authority, bot.chat)
        state = authority._consultation_scans.get(bot.chat)
        if state:
            await asyncio.wait_for(state['task'], 10)
        release.set()
        await asyncio.wait_for(repeated.wait(), 3)
    finally:
        release.set()
        authority.retiring = True
        for entry in list(getattr(authority, '_consultation_deliveries', {}).values()):
            entry['wake'].set()
            await asyncio.wait_for(entry['task'], 10)


@pytest.mark.asyncio
async def test_retained_return_progresses_during_blocked_consumer(bot, monkeypatch):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    store.put_request(bot.chat, 'earlier', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'earlier', {'request_id': 'earlier', 'subject_session_id': 'subject', 'answer': 'answer'})
    entered, release = threading.Event(), threading.Event()
    admitted = asyncio.Event()
    def consume(_self, **_kwargs):
        entered.set()
        release.wait(10)
        return []
    async def admit(_authority, _item):
        admitted.set()
        return False
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        await asyncio.wait_for(admitted.wait(), 3)
    finally:
        release.set()
        state = authority._consultation_scans.get(bot.chat)
        if state:
            await asyncio.wait_for(state['task'], 10)


@pytest.mark.asyncio
async def test_new_return_during_blocked_consumer_gets_its_own_scan(bot, monkeypatch):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    entered, release = threading.Event(), threading.Event()
    admitted = asyncio.Event()
    def consume(_self, **_kwargs):
        entered.set()
        release.wait(10)
        return []
    async def admit(_authority, _item):
        admitted.set()
        return False
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        store.put_request(bot.chat, 'later', 'subject', bot.chat, 'question')
        store.put_result(bot.chat, 'later', {'request_id': 'later', 'subject_session_id': 'subject', 'answer': 'answer'})
        consultation.schedule_consultations(authority, bot.chat)
        await asyncio.wait_for(admitted.wait(), 3)
    finally:
        release.set()
        state = authority._consultation_scans.get(bot.chat)
        if state:
            await asyncio.wait_for(state['task'], 10)


@pytest.mark.asyncio
async def test_cancelled_scan_keeps_wake_and_physical_consumer_custody(bot, monkeypatch):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    entered, release = threading.Event(), threading.Event()
    admitted = asyncio.Event()
    calls = []
    def consume(_self, **_kwargs):
        calls.append('started')
        entered.set()
        release.wait(10)
        return []
    async def admit(_authority, _item):
        admitted.set()
        return False
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        original = authority._consultation_scans[bot.chat]
        original['task'].cancel()
        with pytest.raises(asyncio.CancelledError):
            await original['task']
        store.put_request(bot.chat, 'later', 'subject', bot.chat, 'question')
        store.put_result(bot.chat, 'later', {'request_id': 'later', 'subject_session_id': 'subject', 'answer': 'answer'})
        consultation.schedule_consultations(authority, bot.chat)
        assert authority._consultation_scans[bot.chat] is original
        # The later return progresses while the original consumer remains blocked.
        await asyncio.wait_for(admitted.wait(), 5)
        assert not release.is_set()
        assert calls == ['started']
    finally:
        release.set()
        authority.retiring = True
        for _ in range(10):
            state = authority._consultation_scans.get(bot.chat)
            deliveries = list(getattr(authority, '_consultation_deliveries', {}).values())
            if not state and not deliveries:
                break
            if state and not state['task'].cancelled():
                await asyncio.gather(state['task'], return_exceptions=True)
            for entry in deliveries:
                entry['wake'].set()
                await asyncio.gather(entry['task'], return_exceptions=True)
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_consumer_result_retained_after_snapshot_is_rescanned(bot, monkeypatch):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    entered, release, snapshot = threading.Event(), threading.Event(), threading.Event()
    admitted = asyncio.Event()
    calls = []
    original_pending = TerminalConsultationStore.pending_returns
    def pending(self, caller):
        rows = original_pending(self, caller)
        snapshot.set()
        return rows
    monkeypatch.setattr(TerminalConsultationStore, 'pending_returns', pending)
    def consume(_self, **_kwargs):
        calls.append('start')
        if len(calls) == 1:
            entered.set()
            release.wait(10)
            store.put_request(bot.chat, 'created', 'subject', bot.chat, 'question')
            store.put_result(bot.chat, 'created', {'request_id': 'created', 'subject_session_id': 'subject', 'answer': 'answer'})
            return [{'request_id': 'created', 'status': 'retained'}]
        return []
    async def admit(_authority, item):
        assert item['request_id'] == 'created'
        admitted.set()
        return False
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await asyncio.to_thread(snapshot.wait, 5)
        state = authority._consultation_scans[bot.chat]
        release.set()
        await asyncio.wait_for(admitted.wait(), 5)
        await asyncio.wait_for(state['task'], 10)
    finally:
        release.set()
        authority.retiring = True
        for entry in list(getattr(authority, '_consultation_deliveries', {}).values()):
            entry['wake'].set()
            await asyncio.gather(entry['task'], return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_scan_rescans_result_from_finishing_consumer(bot, monkeypatch):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    entered, release = threading.Event(), threading.Event()
    admitted = asyncio.Event()
    calls = []
    def consume(_self, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            release.wait(10)
            store.put_request(bot.chat, 'created', 'subject', bot.chat, 'question')
            store.put_result(bot.chat, 'created', {'request_id': 'created', 'subject_session_id': 'subject', 'answer': 'answer'})
            return [{'request_id': 'created', 'status': 'retained'}]
        return []
    async def admit(_authority, item):
        assert item['request_id'] == 'created'
        admitted.set()
        return False
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task = authority._consultation_scans[bot.chat]['task']
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.wait_for(admitted.wait(), 5)
    finally:
        release.set()
        authority.retiring = True
        state = authority._consultation_scans.get(bot.chat)
        if state and not state['task'].cancelled():
            await asyncio.gather(state['task'], return_exceptions=True)
        for entry in list(getattr(authority, '_consultation_deliveries', {}).values()):
            entry['wake'].set()
            await asyncio.gather(entry['task'], return_exceptions=True)


@pytest.mark.asyncio
async def test_transient_return_failure_retries_without_external_wake(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    for request in ('earlier',):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject', 'answer': request})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    original = authority.admit_automation
    attempts = []
    fail_entered = asyncio.Event()
    release_failure = asyncio.Event()
    retried = asyncio.Event()
    async def flaky(adapter, event, identity):
        attempts.append(event.text)
        if 'earlier' in event.text and sum('earlier' in text for text in attempts) == 1:
            fail_entered.set()
            await release_failure.wait()
            raise OSError('precommit transient')
        result = await original(adapter, event, identity)
        if 'earlier' in event.text:
            retried.set()
        return result
    monkeypatch.setattr(authority, 'admit_automation', flaky)
    consultation.schedule_consultations(authority, bot.chat)
    task = authority._consultation_scans[bot.chat]['task']
    await asyncio.wait_for(fail_entered.wait(), 3)
    await asyncio.wait_for(task, 3)
    assert not authority._consultation_scans
    assert not authority._consultation_deliveries[(bot.chat, 'earlier')]['rescan']
    release_failure.set()
    await asyncio.wait_for(retried.wait(), 12)
    await _settle_quietly(bot)
    rows = _admissions(bot)
    assert len(rows) == 1
    assert all(row['outcome'] == 'completed' for row in rows)


@pytest.mark.asyncio
async def test_failed_return_retry_does_not_block_later_and_shutdown_joins(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation
    from gateway.session_runtime_workers import mutation_tasks, stop_authority_work

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    def retain(request):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject', 'answer': request})
    retain('earlier')
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    failed, later = asyncio.Event(), asyncio.Event()
    async def admit(_authority, item):
        if item['request_id'] == 'earlier':
            failed.set()
            raise OSError('precommit failure')
        later.set()
        return True
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    consultation.schedule_consultations(authority, bot.chat)
    await asyncio.wait_for(failed.wait(), 3)
    earlier = authority._consultation_deliveries[(bot.chat, 'earlier')]['task']
    assert earlier in mutation_tasks(authority)
    retain('later')
    consultation.schedule_consultations(authority, bot.chat)
    await asyncio.wait_for(later.wait(), 3)
    assert any(item['request_id'] == 'earlier' for item in store.pending_returns(bot.chat))
    authority.retiring = True
    stop_authority_work(authority)
    await asyncio.wait_for(earlier, 3)
    assert earlier not in mutation_tasks(authority)
    assert any(item['request_id'] == 'earlier' for item in store.pending_returns(bot.chat))


@pytest.mark.asyncio
async def test_sqlite_transient_return_retry_and_later_progress(bot, monkeypatch):
    import sqlite3
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation
    from tests.waiting import async_wait_until

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    for request in ('earlier', 'later'):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject', 'answer': request})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    monkeypatch.setattr(authority.db, '_WRITE_PATIENCE_S', 0)
    authority.db._conn.execute('PRAGMA busy_timeout=0')
    original = authority.admit_automation
    failed, release, later = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []
    async def flaky(adapter, event, identity):
        calls.append(event.text)
        if 'earlier' in event.text and sum('earlier' in text for text in calls) == 1:
            failed.set()
            await release.wait()
            lock = sqlite3.connect(str(authority.db.db_path), timeout=0, isolation_level=None)
            try:
                lock.execute('BEGIN IMMEDIATE')
                return await original(adapter, event, identity)
            finally:
                lock.rollback()
                lock.close()
        result = await original(adapter, event, identity)
        if 'later' in event.text:
            later.set()
        return result
    monkeypatch.setattr(authority, 'admit_automation', flaky)
    consultation.schedule_consultations(authority, bot.chat)
    await asyncio.wait_for(failed.wait(), 3)
    scan = authority._consultation_scans.get(bot.chat)
    if scan:
        await asyncio.wait_for(scan['task'], 3)
    await _settle_quietly(bot)
    assert not authority._consultation_scans
    assert not authority._consultation_deliveries[(bot.chat, 'earlier')]['rescan']
    release.set()
    try:
        assert await async_wait_until(lambda: sum('earlier' in text for text in calls) >= 2, timeout=12)
        await _settle_quietly(bot)
        assert any('earlier' in str(row) for row in _admissions(bot))
    finally:
        authority.retiring = True
        for entry in list(getattr(authority, '_consultation_deliveries', {}).values()):
            entry['wake'].set()
            await asyncio.gather(entry['task'], return_exceptions=True)


@pytest.mark.asyncio
async def test_nonlock_sqlite_failure_is_not_automatically_retried(bot, monkeypatch):
    import sqlite3
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation
    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    store.put_request(bot.chat, 'failed', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'failed', {'request_id': 'failed', 'subject_session_id': 'subject', 'answer': 'answer'})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    entered, release = asyncio.Event(), asyncio.Event()
    attempts = []
    async def refuse(_authority, item):
        attempts.append(item['request_id'])
        entered.set()
        await release.wait()
        raise sqlite3.OperationalError('no such table: fixture_missing')
    monkeypatch.setattr(consultation, 'admit_consultation_return', refuse)
    consultation.schedule_consultations(authority, bot.chat)
    await asyncio.wait_for(entered.wait(), 3)
    task = authority._consultation_deliveries[(bot.chat, 'failed')]['task']
    release.set()
    await asyncio.wait_for(task, 3)
    assert attempts == ['failed']
    assert store.pending_returns(bot.chat)


@pytest.mark.asyncio
async def test_permission_refusal_is_not_automatically_retried(bot, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation
    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    store.put_request(bot.chat, 'denied', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'denied', {'request_id': 'denied', 'subject_session_id': 'subject', 'answer': 'answer'})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    entered, release = asyncio.Event(), asyncio.Event()
    attempts = []
    async def refuse(_authority, item):
        attempts.append(item['request_id'])
        entered.set()
        await release.wait()
        raise PermissionError('refused')
    monkeypatch.setattr(consultation, 'admit_consultation_return', refuse)
    consultation.schedule_consultations(authority, bot.chat)
    await asyncio.wait_for(entered.wait(), 3)
    task = authority._consultation_deliveries[(bot.chat, 'denied')]['task']
    consultation.schedule_consultations(authority, bot.chat)
    scan = authority._consultation_scans.get(bot.chat)
    if scan:
        await asyncio.wait_for(scan['task'], 3)
    release.set()
    await asyncio.wait_for(task, 3)
    assert attempts == ['denied']
    assert store.pending_returns(bot.chat)


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_write', [False, True])
async def test_retirement_keeps_db_owned_until_physical_ack_exits(bot, monkeypatch, fail_write):
    import threading
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
    from gateway import session_worker_consultation as consultation
    from gateway.run_runtime import unserve_profile_runtime
    from gateway.session_runtime_workers import mutation_tasks
    from types import SimpleNamespace

    authority = bot.authority
    store = TerminalConsultationStore(authority.db)
    store.put_request(bot.chat, 'ack', 'subject', bot.chat, 'question')
    store.put_result(bot.chat, 'ack', {'request_id': 'ack', 'subject_session_id': 'subject', 'answer': 'answer'})
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', lambda self, **kwargs: [])
    async def admit(_authority, _item):
        return True
    monkeypatch.setattr(consultation, 'admit_consultation_return', admit)
    entered, release = threading.Event(), threading.Event()
    original_ack = TerminalConsultationStore.acknowledge
    def acknowledge(self, caller, request):
        entered.set()
        assert release.wait(10)
        if fail_write:
            raise OSError('fixture ack write failure')
        return original_ack(self, caller, request)
    monkeypatch.setattr(TerminalConsultationStore, 'acknowledge', acknowledge)
    consultation.schedule_consultations(authority, bot.chat)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        delivery = authority._consultation_deliveries[(bot.chat, 'ack')]['task']
        assert delivery in mutation_tasks(authority)
        from pathlib import Path
        home = Path(authority.db.db_path).parent.resolve()
        removed = []
        registry = SimpleNamespace(for_home=lambda path: authority if path == home else None,
                                   remove=lambda path: removed.append(path))
        runner = SimpleNamespace(session_authorities=registry)
        from gateway import run_runtime
        original_retire = run_runtime._retire_profile_authority
        async def bounded_retire(subject):
            return await original_retire(subject, timeout=0.1)
        monkeypatch.setattr(run_runtime, '_retire_profile_authority', bounded_retire)
        monkeypatch.setattr(run_runtime, '_publish_served_set', lambda _runner: None)
        assert await unserve_profile_runtime(runner, home) is False
        assert removed == []
        assert not authority.retired and delivery in mutation_tasks(authority)
        assert store.pending_returns(bot.chat)
        release.set()
        await asyncio.wait_for(delivery, 5)
        assert delivery not in mutation_tasks(authority)
        assert bool(store.pending_returns(bot.chat)) is fail_write
        assert await unserve_profile_runtime(runner, home) is True
        assert authority.retired and removed == [home]
        authority.db.close()
        from hermes_state import SessionDB
        reopened = SessionDB(authority.db.db_path)
        try:
            reopened_store = TerminalConsultationStore(reopened)
            assert bool(reopened_store.pending_returns(bot.chat)) is fail_write
        finally:
            reopened.close()
    finally:
        release.set()


@pytest.mark.asyncio
async def test_unknown_earlier_return_does_not_prevent_later_admission(bot, monkeypatch):
    from agent.side_question import TerminalConsultationStore
    from gateway.session_worker_consultation import admit_consultation_return, _return_identity
    from hermes_state_runtime import admit_session_input, claim_session_input

    authority = bot.authority
    live = authority.sessions[bot.chat]
    store = TerminalConsultationStore(authority.db)
    for request in ('earlier', 'later'):
        store.put_request(bot.chat, request, 'subject', bot.chat, request)
        store.put_result(bot.chat, request, {'request_id': request, 'subject_session_id': 'subject',
                                             'answer': request})
    entry = authority.runner.session_store.lookup_by_session_key(live.route)
    identity = _return_identity(bot.chat, 'earlier')
    row = admit_session_input(authority.db, epoch=authority.epoch, principal_id='automation:' + live.route,
                              session_id=bot.chat, request_id=identity,
                              payload={'text': 'previous attempt', 'local_automation_v1': {
                                  'identity': identity, 'owner': bot.chat, 'route': live.route,
                                  'target': entry.session_id}})
    claimed = claim_session_input(authority.db, epoch=authority.epoch, session_id=bot.chat)
    assert claimed['admission_id'] == row['admission_id']
    authority.db._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (row['admission_id'],)))
    items = {entry['request_id']: entry for entry in store.pending_returns(bot.chat)}
    assert await admit_consultation_return(authority, items['earlier']) is False
    assert await admit_consultation_return(authority, items['later']) is False
    rows = _admissions(bot)
    assert any(r['request_id'] == _return_identity(bot.chat, 'earlier', 1) for r in rows)
    assert any(r['request_id'] == _return_identity(bot.chat, 'later', 0) for r in rows)
    await _settle_quietly(bot)
    later = next(r for r in _admissions(bot) if r['request_id'] == _return_identity(bot.chat, 'later', 0))
    assert (later['status'], later['outcome']) == ('terminal', 'completed')
    earlier_retry = next(r for r in _admissions(bot) if r['request_id'] == _return_identity(bot.chat, 'earlier', 1))
    assert (earlier_retry['status'], earlier_retry['outcome']) == ('terminal', 'completed')
    assert await admit_consultation_return(authority, items['earlier']) is True
    assert await admit_consultation_return(authority, items['later']) is True

