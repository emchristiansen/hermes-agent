"""Exercise the managed worker's actual control reader without live services."""
import io
import threading

from agent.managed_worker import WorkerControls, encode_frame


def test_steering_control_is_not_currently_accepted():
    class Channel:
        def send(self, *args, **kwargs):
            raise AssertionError('invalid control must not produce an acceptance receipt')

    class Agent:
        def __init__(self):
            self.steers = []
            self.interrupted = threading.Event()

        def steer(self, text, *, ticket=None, delivered_by=None):
            self.steers.append((text, ticket))
            return True

        def interrupt(self, *args, **kwargs):
            self.interrupted.set()

    # Set the agent before invoking the real reader, without launching its reader thread.
    controls = WorkerControls.__new__(WorkerControls)
    controls.channel = Channel()
    controls.route = 'fixture'
    controls.stream = io.BytesIO(encode_frame({'type': 'steer', 'ticket': 'request-1', 'text': 'answer'}))
    controls.agent = Agent()
    controls.stopped = threading.Event()
    controls.finish = threading.Event()
    controls.clarifications = {}
    controls.lock = threading.Lock()
    controls.read()
    assert controls.stopped.is_set()
    assert controls.finish.is_set()
    assert controls.agent.interrupted.is_set()
    assert controls.agent.steers == []


def test_ticketed_control_crosses_owner_pipe_without_claiming_consumption():
    import os
    from types import SimpleNamespace
    from agent.interrupt_control import InterruptControlMixin
    from gateway.session_managed_worker import ManagedWorker
    from gateway.session_queued_controls import steer_transfers

    class Agent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()

    read_fd, write_fd = os.pipe()
    pipe_in = os.fdopen(read_fd, 'rb')
    pipe_out = os.fdopen(write_fd, 'wb', buffering=0)
    worker = ManagedWorker(SimpleNamespace(stdin=pipe_out))
    agent = Agent()
    controls = WorkerControls.__new__(WorkerControls)
    controls.channel = None
    controls.route = 'fixture'
    controls.stream = pipe_in
    controls.agent = agent
    controls.steer_open = True
    controls.steer_tickets = set()
    controls.stopped = threading.Event()
    controls.finish = threading.Event()
    controls.clarifications = {}
    controls.lock = threading.Lock()
    worker.steer_ready = True
    reader = threading.Thread(target=controls.read)
    reader.start()
    worker.writer.start()
    try:
        assert worker.steer('answer', ticket='q1', delivered_by={})
        worker.control({'type': 'finish'})
        reader.join(timeout=5)
        assert not reader.is_alive()
        assert controls.steer_tickets == {'q1'}
        assert 'answer' in agent._drain_pending_steer()
        worker.steer_fates = {ticket: not agent.withdraw_steer(ticket) for ticket in controls.steer_tickets}
        authority = SimpleNamespace(steer_transfers={'s': (1, {'q1': True})}, adopted={'s': (1, worker)})
        assert steer_transfers(authority, 's', 1) == {'q1': False}
    finally:
        worker.closed.set()
        worker.writer.join(timeout=5)
        pipe_out.close()


def test_drained_ticket_without_model_request_remains_unconsumed():
    from agent.interrupt_control import InterruptControlMixin

    class Agent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()

    agent = Agent()
    assert agent.steer('answer', ticket='q1', delivered_by={})
    assert 'answer' in agent._drain_pending_steer()
    # A turn may terminate after draining but before issuing its next model request.
    assert agent.withdraw_steer('q1') is True


def test_supported_ticketed_control_reaches_agent_and_preserves_requeue():
    from agent.interrupt_control import InterruptControlMixin, requeue_drained_steer

    class Agent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()

    controls = WorkerControls.__new__(WorkerControls)
    controls.channel = None
    controls.route = 'fixture'
    controls.stream = io.BytesIO(
        encode_frame({'type': 'steer', 'ticket': 'q1', 'text': 'answer', 'delivered_by': {}})
        + encode_frame({'type': 'finish'}))
    controls.agent = Agent()
    controls.steer_open = True
    controls.steer_tickets = set()
    controls.stopped = threading.Event()
    controls.finish = threading.Event()
    controls.clarifications = {}
    controls.lock = threading.Lock()
    controls.read()
    assert not controls.stopped.is_set()
    assert controls.steer_tickets == {'q1'}
    text = controls.agent._drain_pending_steer()
    assert 'answer' in text
    requeue_drained_steer(controls.agent, text)
    assert controls.agent.withdraw_steer('q1') is True

