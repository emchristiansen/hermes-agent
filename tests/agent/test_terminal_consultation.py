"""Independent consultations use retained context and explicit worker custody."""

import json

import pytest

from agent.side_question import answer_terminal_consultation, load_terminal_consultation_snapshot
from hermes_state import SessionDB


def test_claimed_request_survives_restart_and_does_not_block_later_request(tmp_path):
    from agent.side_question import TerminalConsultationStore

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    for request in ('uncertain', 'later'):
        store.put_bound_request({'request_id': request, 'subject_session_id': 'subject', 'question': request},
                                session_id='caller')
    assert store.claim_request('caller', 'uncertain', 'subject') is True
    db.close()
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    assert store.claim_request('caller', 'uncertain', 'subject') is False
    assert store.uncertain_attempts('caller') == ['uncertain']
    assert store.claim_request('caller', 'later', 'wrong-subject') is False
    assert store.claim_request('caller', 'later', 'subject') is True
    store.put_result('caller', 'later', {'request_id': 'later', 'subject_session_id': 'subject', 'answer': 'answer'})
    db.close()
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    assert store.uncertain_attempts('caller') == ['uncertain']
    assert store.pending_returns('caller')[0]['result']['answer'] == 'answer'
    assert store.claim_request('caller', 'later', 'subject') is False
    db.close()


def test_bound_consumer_end_to_end_with_durable_delivery(tmp_path, monkeypatch):
    import asyncio
    import agent.side_question as side
    import hermes_state_runtime as runtime
    from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    db.create_session('subject', 'cli', model='model', system_prompt='prompt',
                      model_config={'gateway_runtime': {'provider': 'test', 'api_mode': 'chat_completions'}})
    db.append_message('subject', 'user', 'original context')
    epoch = runtime.begin_runtime_epoch(db, instance_id='owner')
    store = TerminalConsultationStore(db)
    for request in ('one', 'two'):
        store.put_bound_request({'request_id': request, 'subject_session_id': 'subject', 'question': request},
                                session_id='caller')
    store.put_bound_request({'request_id': 'other', 'subject_session_id': 'subject', 'question': 'other'},
                            session_id='another-caller')
    store.put_request('caller', 'forged', 'subject', 'another-caller', 'no')
    calls = []
    def model(snapshot, question, request_id, *, caller_id, execution_id, provider):
        calls.append(question)
        return {'caller_id': caller_id, 'request_id': request_id, 'subject_session_id': snapshot.session_id,
                'execution_id': execution_id, 'answer': question}
    monkeypatch.setattr(side, 'run_terminal_consultation', model)
    consumer = TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='test')
    assert consumer.consume(limit=1) == [{'request_id': 'one', 'status': 'retained'}]
    assert consumer.consume(limit=10) == [{'request_id': 'two', 'status': 'retained'}]
    assert calls == ['one', 'two']
    db.close()

    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    consumer = TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='test')
    async def deliver():
        seen = []
        async def send(destination, result):
            seen.append((destination, result['answer']))
            if len(seen) == 1:
                raise TimeoutError('delivery happened but receipt was lost')
            return True
        dispatcher = consumer.return_dispatcher(send)
        assert await dispatcher.dispatch_round() == 2
        assert [item['request_id'] for item in store.pending_returns('caller')] == ['one']
        assert await dispatcher.dispatch_round() == 1
        assert seen == [('caller', 'one'), ('caller', 'two'), ('caller', 'one')]
    asyncio.run(deliver())
    assert calls == ['one', 'two']
    assert [item['request_id'] for item in store.pending_requests('another-caller')] == ['other']
    db.close()


def test_uncertain_consultation_is_not_replayed_and_later_request_advances(tmp_path, monkeypatch):
    import hermes_state_runtime as runtime
    import agent.side_question as side

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    db.create_session('subject', 'cli', model='model', system_prompt='prompt',
                      model_config={'gateway_runtime': {'provider': 'test', 'api_mode': 'chat_completions'}})
    epoch = runtime.begin_runtime_epoch(db, instance_id='owner')
    store = side.TerminalConsultationStore(db)
    for request in ('uncertain', 'later'):
        store.put_bound_request({'request_id': request, 'subject_session_id': 'subject', 'question': request},
                                session_id='caller')
    calls = []
    def answer(snapshot, question, request_id, *, caller_id, execution_id, provider):
        calls.append(request_id)
        if request_id == 'uncertain':
            raise TimeoutError('unknown model effect')
        return {'caller_id': caller_id, 'request_id': request_id, 'subject_session_id': snapshot.session_id,
                'execution_id': execution_id, 'answer': 'ok'}
    monkeypatch.setattr(side, 'run_terminal_consultation', answer)
    consumer = side.TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='test')
    assert consumer.consume(limit=2) == [{'request_id': 'uncertain', 'status': 'failed_or_uncertain'},
                                         {'request_id': 'later', 'status': 'retained'}]
    db.close()
    db = SessionDB(path)
    store = side.TerminalConsultationStore(db)
    consumer = side.TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='test')
    assert consumer.consume(limit=2) == []
    assert calls == ['uncertain', 'later']
    assert store.uncertain_attempts('caller') == ['uncertain']
    assert [item['request_id'] for item in store.pending_requests('caller')] == ['uncertain']
    assert [item['request_id'] for item in store.pending_returns('caller')] == ['later']
    db.close()


def test_snapshot_reads_null_end_timestamp_and_content_addressed_prompt(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='original-model', system_prompt='original prompt')
        db.append_message('subject', 'user', 'first ' + 'x' * 30000)
        db.append_message('subject', 'assistant', 'answer')
        checks = []
        snapshot = load_terminal_consultation_snapshot(db, 'subject', assert_terminal_custody=checks.append)
        assert db.get_session('subject')['ended_at'] is None
        assert checks == ['subject', 'subject']
        assert snapshot.model == 'original-model'
        assert snapshot.system_prompt == 'original prompt'
        assert snapshot.history[0]['content'] == 'first ' + 'x' * 30000
        assert snapshot.history[1]['content'] == 'answer'
        assert snapshot.revision == db.conversation_revision('subject', include_ancestors=True)
    finally:
        db.close()


def test_snapshot_rejects_transcript_changed_during_read(tmp_path, monkeypatch):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='model', system_prompt='prompt')
        db.append_message('subject', 'user', 'original')
        read = db.get_messages_as_conversation

        def read_then_change(*args, **kwargs):
            history = read(*args, **kwargs)
            db.append_message('subject', 'assistant', 'changed')
            return history

        monkeypatch.setattr(db, 'get_messages_as_conversation', read_then_change)
        with pytest.raises(RuntimeError, match='changed while reading'):
            load_terminal_consultation_snapshot(db, 'subject', assert_terminal_custody=lambda _: None)
    finally:
        db.close()


def test_snapshot_requires_custody_and_rejects_missing_session(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('live', 'cli', model='model', system_prompt='prompt')
        def reject(_):
            raise RuntimeError('worker still active')
        with pytest.raises(RuntimeError, match='still active'):
            load_terminal_consultation_snapshot(db, 'live', assert_terminal_custody=reject)
        with pytest.raises(ValueError, match='existing session'):
            load_terminal_consultation_snapshot(db, 'absent', assert_terminal_custody=lambda _: None)
    finally:
        db.close()


def test_independent_call_receives_full_snapshot_without_tools(tmp_path, monkeypatch):
    import agent.auxiliary_client as auxiliary

    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='original-model', system_prompt='retained prompt')
        db.append_message('subject', 'user', 'x' * 30000)
        snapshot = load_terminal_consultation_snapshot(db, 'subject', assert_terminal_custody=lambda _: None)
        seen = {}
        def call(**kwargs):
            seen.update(kwargs)
            kwargs['route_info']['provider'] = 'provider'
            return object()
        monkeypatch.setattr(auxiliary, 'call_llm', call)
        monkeypatch.setattr(auxiliary, 'extract_content_or_reasoning', lambda _: 'independent answer')
        result = answer_terminal_consultation(snapshot, 'What happened?', 'request-1', provider='provider')
        assert seen['tools'] is None
        assert seen['model'] == 'original-model'
        payload = json.loads(seen['messages'][1]['content'])
        assert payload['system_prompt'] == 'retained prompt'
        assert payload['history'] == snapshot.history
        assert payload['question'] == 'What happened?'
        assert result == {'request_id': 'request-1', 'subject_session_id': 'subject',
                          'subject_revision': snapshot.revision, 'answer': 'independent answer',
                          'route': {'provider': 'provider'}}
    finally:
        db.close()


def test_bound_request_rejects_model_identity_and_survives_reopen(tmp_path):
    from agent.side_question import TerminalConsultationStore

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    args = {'request_id': 'request', 'subject_session_id': 'subject', 'question': 'What happened?'}
    store.put_bound_request(args, session_id='executor-session')
    store.put_bound_request(args, session_id='executor-session')
    for field in ('session_id', 'caller_id', 'destination'):
        with pytest.raises(ValueError):
            store.put_bound_request({**args, field: 'other-session'}, session_id='executor-session')
    with pytest.raises(ValueError):
        store.put_bound_request({**args, 'question': 'different'}, session_id='executor-session')
    with pytest.raises(ValueError):
        store.put_bound_request(args, session_id='')
    db.close()

    db = SessionDB(path)
    try:
        store = TerminalConsultationStore(db)
        assert store.pending_requests('executor-session') == [{
            'request_id': 'request', 'subject_session_id': 'subject',
            'destination': 'executor-session', 'question': 'What happened?',
        }]
        assert store.pending_requests('other-session') == []
    finally:
        db.close()


def test_durable_returns_retry_without_blocking_later_results(tmp_path):
    from agent.side_question import TerminalConsultationStore

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    for request in ('one', 'two', 'three'):
        store.put_request('real-caller', request, 'subject', 'return-route', f'question {request}')
    db.close()

    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    assert [r['request_id'] for r in store.pending_requests('real-caller')] == ['one', 'two', 'three']
    for request in ('one', 'two'):
        store.put_result('real-caller', request, {'request_id': request, 'subject_session_id': 'subject', 'answer': request})
    deliveries = []
    def delivery(item):
        deliveries.append(item['request_id'])
        if item['request_id'] == 'one':
            raise TimeoutError('receipt lost after delivery')
        return True
    first, second = store.pending_returns('real-caller')
    with pytest.raises(TimeoutError):
        store.deliver_one(first, delivery)
    assert store.deliver_one(second, delivery)
    assert deliveries == ['one', 'two']
    db.close()

    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    assert [r['request_id'] for r in store.pending_returns('real-caller')] == ['one']
    assert [r['request_id'] for r in store.pending_requests('real-caller')] == ['three']
    store.put_result('real-caller', 'three', {'request_id': 'three', 'subject_session_id': 'subject', 'answer': 'three'})
    for item in store.pending_returns('real-caller'):
        assert store.deliver_one(item, lambda item: deliveries.append(item['request_id']) or True)
    assert deliveries == ['one', 'two', 'one', 'three']
    assert store.pending_returns('real-caller') == []
    db.close()
    db = SessionDB(path)
    assert TerminalConsultationStore(db).pending_returns('real-caller') == []
    db.close()


def test_acknowledgement_failure_does_not_stop_other_returns(tmp_path, monkeypatch):
    from agent.side_question import TerminalConsultationStore

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    for request in ('first', 'second'):
        store.put_request('caller', request, 'subject', 'route', 'question')
        store.put_result('caller', request, {'request_id': request, 'subject_session_id': 'subject'})
    acknowledge = store.acknowledge
    def fail_first(caller, request):
        if request == 'first':
            raise OSError('ack storage failed')
        acknowledge(caller, request)
    monkeypatch.setattr(store, 'acknowledge', fail_first)
    deliveries = []
    first, second = store.pending_returns('caller')
    with pytest.raises(OSError, match='ack storage failed'):
        store.deliver_one(first, lambda item: deliveries.append(item['request_id']) or True)
    assert store.deliver_one(second, lambda item: deliveries.append(item['request_id']) or True)
    assert deliveries == ['first', 'second']
    assert [item['request_id'] for item in store.pending_returns('caller')] == ['first']
    db.close()


def test_request_and_result_correlation_cannot_be_overwritten(tmp_path):
    from agent.side_question import TerminalConsultationStore

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    store.put_request('caller', 'id', 'subject', 'route', 'question')
    store.put_request('caller', 'id', 'subject', 'route', 'question')
    with pytest.raises(ValueError, match='conflicts'):
        store.put_request('caller', 'id', 'subject', 'other-route', 'question')
    with pytest.raises(ValueError, match='correlation'):
        store.put_result('caller', 'id', {'request_id': 'id', 'subject_session_id': 'other'})
    with pytest.raises(ValueError, match='no completed'):
        store.acknowledge('caller', 'id')
    result = {'request_id': 'id', 'subject_session_id': 'subject', 'answer': 'answer'}
    store.put_result('caller', 'id', result)
    store.put_result('caller', 'id', result)
    with pytest.raises(ValueError, match='conflicts'):
        store.put_result('caller', 'id', {**result, 'answer': 'different'})
    assert store.pending_returns('other-caller') == []
    assert store.pending_returns('caller')[0]['result'] == result
    forged = {**store.pending_returns('caller')[0], 'destination': 'different'}
    with pytest.raises(ValueError, match='does not match'):
        store.deliver_one(forged, lambda _: True)
    assert len(store.pending_returns('caller')) == 1
    db.close()


def test_outstanding_first_attempt_does_not_prevent_independent_second(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from agent.side_question import TerminalConsultationStore

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    for request in ('first', 'second'):
        store.put_request('caller', request, 'subject', 'route', 'question')
        store.put_result('caller', request, {'request_id': request, 'subject_session_id': 'subject'})
    first, second = store.pending_returns('caller')
    entered, release = Event(), Event()

    def blocked(_):
        entered.set()
        assert release.wait(10)
        raise TimeoutError('receipt lost')

    with ThreadPoolExecutor(max_workers=2) as executor:
        future = executor.submit(store.deliver_one, first, blocked)
        try:
            assert entered.wait(5)
            assert executor.submit(store.deliver_one, second, lambda _: True).result(timeout=5)
            assert [item['request_id'] for item in store.pending_returns('caller')] == ['first']
        finally:
            release.set()
        with pytest.raises(TimeoutError):
            future.result(timeout=5)
    assert store.deliver_one(first, lambda _: True)
    assert store.pending_returns('caller') == []
    db.close()


def test_dispatcher_progress_timeout_retry_and_restart(tmp_path):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    store = TerminalConsultationStore(db)
    for request in ('first', 'second', 'third'):
        store.put_request('caller', request, 'subject', 'route', 'question')
        store.put_result('caller', request, {'request_id': request, 'subject_session_id': 'subject'})

    async def exercise():
        entered, second_delivered, third_delivered = asyncio.Event(), asyncio.Event(), asyncio.Event()
        seen = []

        async def send(item):
            request = item['request_id']
            seen.append(request)
            if request == 'first':
                entered.set()
                await asyncio.Event().wait()
            if request == 'second':
                second_delivered.set()
            if request == 'third':
                third_delivered.set()
            return True

        dispatcher = TerminalReturnDispatcher(store, 'caller', send, timeout=2)
        task = asyncio.create_task(dispatcher.dispatch_round())
        await asyncio.wait_for(entered.wait(), 5)
        await asyncio.wait_for(second_delivered.wait(), 5)
        await asyncio.wait_for(third_delivered.wait(), 5)
        assert not task.done()
        assert await asyncio.wait_for(task, 8) == 3
        assert seen == ['first', 'second', 'third']
        assert [item['request_id'] for item in store.pending_returns('caller')] == ['first']

    asyncio.run(exercise())
    db.close()
    db = SessionDB(path)
    store = TerminalConsultationStore(db)

    async def retry():
        seen = []
        async def send(item):
            seen.append(item['request_id'])
            return True
        dispatcher = TerminalReturnDispatcher(store, 'caller', send)
        assert await dispatcher.dispatch_round() == 1
        assert seen == ['first']
        assert store.pending_returns('caller') == []

    asyncio.run(retry())
    db.close()


def test_dispatcher_polls_new_returns_during_inflight_delivery(tmp_path):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    store.put_request('caller', 'first', 'subject', 'route', 'question')
    store.put_result('caller', 'first', {'request_id': 'first', 'subject_session_id': 'subject'})

    async def exercise():
        entered, delivered, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def send(item):
            if item['request_id'] == 'first':
                entered.set()
                await asyncio.Event().wait()
            delivered.set()
            return True
        dispatcher = TerminalReturnDispatcher(store, 'caller', send, timeout=30, retry_interval=0.05)
        task = asyncio.create_task(dispatcher.run(stop))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            store.put_request('caller', 'second', 'subject', 'route', 'question')
            store.put_result('caller', 'second', {'request_id': 'second', 'subject_session_id': 'subject'})
            await asyncio.wait_for(delivered.wait(), 5)
            assert [item['request_id'] for item in store.pending_returns('caller')] == ['first']
        finally:
            stop.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    try:
        asyncio.run(exercise())
    finally:
        db.close()


def test_later_return_progresses_when_all_earlier_sends_are_waiting(tmp_path):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    for request in ('first', 'second'):
        store.put_request('caller', request, 'subject', 'route', 'question')
        store.put_result('caller', request, {'request_id': request, 'subject_session_id': 'subject'})

    async def exercise():
        entered = {name: asyncio.Event() for name in ('first', 'second')}
        delivered, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def send(item):
            name = item['request_id']
            if name in entered:
                entered[name].set()
                await release.wait()
            else:
                delivered.set()
            return True

        dispatcher = TerminalReturnDispatcher(store, 'caller', send, timeout=30, retry_interval=0.05)
        task = asyncio.create_task(dispatcher.run(stop))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 5)
            store.put_request('caller', 'later', 'subject', 'route', 'question')
            store.put_result('caller', 'later', {'request_id': 'later', 'subject_session_id': 'subject'})
            await asyncio.wait_for(delivered.wait(), 2)
            assert {entry['request_id'] for entry in store.pending_returns('caller')} == {'first', 'second'}
        finally:
            release.set()
            stop.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        db.close()


def test_later_return_progresses_after_other_sends_suppress_cancellation(tmp_path):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    for request in ('first', 'second'):
        store.put_request('caller', request, 'subject', 'route', 'question')
        store.put_result('caller', request, {'request_id': request, 'subject_session_id': 'subject'})

    async def exercise():
        suppressed = {name: asyncio.Event() for name in ('first', 'second')}
        delivered, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def send(item):
            name = item['request_id']
            if name in suppressed:
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    suppressed[name].set()
                    await release.wait()
                return False
            delivered.set()
            return True

        dispatcher = TerminalReturnDispatcher(store, 'caller', send, timeout=0.1, retry_interval=0.05)
        task = asyncio.create_task(dispatcher.run(stop))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in suppressed.values())), 5)
            store.put_request('caller', 'later', 'subject', 'route', 'question')
            store.put_result('caller', 'later', {'request_id': 'later', 'subject_session_id': 'subject'})
            await asyncio.wait_for(delivered.wait(), 2)
            assert {entry['request_id'] for entry in store.pending_returns('caller')} == {'first', 'second'}
        finally:
            release.set()
            stop.set()
            await asyncio.wait_for(task, 5)

    try:
        asyncio.run(exercise())
    finally:
        db.close()


def test_dispatcher_recovers_after_poll_failure(tmp_path, monkeypatch):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    store.put_request('caller', 'one', 'subject', 'route', 'question')
    store.put_result('caller', 'one', {'request_id': 'one', 'subject_session_id': 'subject'})
    read = store.pending_returns
    calls = []
    def flaky(caller):
        calls.append(caller)
        if len(calls) == 1:
            raise OSError('transient read failure')
        return read(caller)
    monkeypatch.setattr(store, 'pending_returns', flaky)

    async def exercise():
        stop = asyncio.Event()
        async def send(item):
            stop.set()
            return True
        dispatcher = TerminalReturnDispatcher(store, 'caller', send, retry_interval=0.05)
        await asyncio.wait_for(dispatcher.run(stop), 5)
        assert len(calls) >= 2
        assert read('caller') == []
    try:
        asyncio.run(exercise())
    finally:
        db.close()


def test_dispatcher_retries_lost_receipt_without_replaying_business_work(tmp_path):
    import asyncio
    from agent.side_question import TerminalConsultationStore, TerminalReturnDispatcher

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    store.put_request('caller', 'one', 'subject', 'route', 'question')
    store.put_result('caller', 'one', {'request_id': 'one', 'subject_session_id': 'subject', 'answer': 'retained'})

    async def exercise():
        deliveries = []
        stop = asyncio.Event()
        async def send(item):
            deliveries.append(item['result']['answer'])
            if len(deliveries) == 1:
                raise TimeoutError('receipt lost')
            stop.set()
            return True
        dispatcher = TerminalReturnDispatcher(store, 'caller', send, retry_interval=0.01)
        await asyncio.wait_for(dispatcher.run(stop), 5)
        assert deliveries == ['retained', 'retained']
        assert store.pending_returns('caller') == []
        assert store.pending_requests('caller') == []

    asyncio.run(exercise())
    db.close()
