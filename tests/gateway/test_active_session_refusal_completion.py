"""A refused turn still ends with message.complete, so the viewer never hangs."""
from types import SimpleNamespace

from gateway.session_events import SessionEvents
from gateway.session_settlement_recovery import _publish_completion
from hermes_cli.active_sessions import MAX_CONCURRENT_SESSIONS, ActiveSessionRefusal


def test_refused_turn_publishes_completion_with_its_reason():
    stream = SessionEvents()
    received = []
    stream.observers.add(received.append)
    # Fork (rb4765 R3, 28432c7674): completion settles only the finished claim's controls and stamps its frame
    # with that claim's execution identity, so the row carries its owner epoch and generation as stored rows do.
    completed = []
    live = SimpleNamespace(controls=SimpleNamespace(complete_execution=lambda *a: completed.append(a)),
                           event_stream=stream)
    refusal = ActiveSessionRefusal('Too many active sessions.', MAX_CONCURRENT_SESSIONS)

    _publish_completion(SimpleNamespace(runner=None), live, SimpleNamespace(session_id='s'),
                        {'admission_id': 'a1', 'request_id': 'r1', 'owner_epoch': 7, 'generation': 3},
                        {'outcome': 'failed'}, refusal, None)

    execution = {'authority_epoch': 7, 'execution_generation': 3, 'admission_id': 'a1'}
    assert completed == [('s', execution)]
    [frame] = received
    payload = frame['params']['payload']
    assert frame['params']['type'] == 'message.complete'
    assert {k: frame['params'][k] for k in execution} == execution
    assert payload['text'] == 'Too many active sessions.'
    assert payload['text'].reason == MAX_CONCURRENT_SESSIONS
