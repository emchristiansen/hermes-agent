"""Managed control submission is not proof that the worker consumed a ticket."""
from types import SimpleNamespace

from gateway.session_managed_worker import ManagedWorker
from gateway.session_queued_controls import steer_transfers


def test_managed_queue_and_ticket_fate_are_distinct():
    worker = ManagedWorker(SimpleNamespace())
    assert not worker.steer('answer', ticket='q1', delivered_by={})
    worker.steer_ready = True
    assert worker.steer('answer', ticket='q1', delivered_by={})
    assert worker.commands.get_nowait() == {
        'type': 'steer', 'ticket': 'q1', 'text': 'answer', 'delivered_by': {}}
    authority = SimpleNamespace(steer_transfers={'caller': (7, {'q1': True, 'q2': True})},
                                adopted={'caller': (7, worker)})
    worker.steer_fates = {'q1': True}
    assert steer_transfers(authority, 'caller', 7) == {'q1': True, 'q2': False}
