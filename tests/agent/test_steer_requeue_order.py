"""A failed drain retains its original order and attribution across later arrivals."""

import threading

from agent.interrupt_control import ConsultNoteText, InterruptControlMixin, requeue_drained_steer
from agent.prompt_builder import format_steer_marker, steer_user_row


class BufferedAgent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()


def test_requeue_preserves_originals_before_new_arrival():
    agent = BufferedAgent()
    agent.steer("same body", ticket="A", delivered_by={"id": "a", "name": "A"})
    agent.steer("same body", ticket="B", delivered_by={"id": "b", "name": "B"})
    drained = agent._drain_pending_steer()
    agent.steer("later", ticket="C", delivered_by={"id": "c", "name": "C"})
    requeue_drained_steer(agent, drained)
    rendered = format_steer_marker(agent._drain_pending_steer())
    assert rendered.index("from A (a)") < rendered.index("from B (b)") < rendered.index("from C (c)")
    assert rendered.count("same body") == 2


def test_identical_drains_requeue_their_own_ticket():
    agent = BufferedAgent()
    agent.steer('same', ticket='A', delivered_by={})
    first = agent._drain_pending_steer()
    agent.steer('same', ticket='B', delivered_by={})
    second = agent._drain_pending_steer()
    requeue_drained_steer(agent, first)
    assert agent.withdraw_steer('A') is True
    assert agent.withdraw_steer('B') is True
    requeue_drained_steer(agent, second)
    assert agent.withdraw_steer('B') is True


def test_requeued_identified_notes_keep_their_identities_and_text():
    agent = BufferedAgent()
    for ident in ("A", "B"):
        text = ConsultNoteText("same body")
        text.note = {"id": ident, "text": str(text)}
        agent.steer(text, delivered_by={"id": ident, "name": ident})
    drained = agent._drain_pending_steer()
    agent.steer("later")
    requeue_drained_steer(agent, drained)
    row = steer_user_row(agent._drain_pending_steer())
    assert [note["id"] for note in row["display_metadata"]["consult_notes"]] == ["A", "B"]
    assert row["content"].count("same body") == 2
    assert row["content"].index("from A (A)") < row["content"].index("from B (B)")
    assert row["content"].index("from B (B)") < row["content"].index("later")
