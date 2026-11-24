"""Live operator-note injection into a running kanban worker.

``tools.kanban_tools.inject_new_comments_from_env`` polls the worker's task
for comments added *after* the run started and folds them into the live turn
via the agent's OUT-OF-BAND steer channel — so a user can talk to a running
task without the block→comment→unblock dance or a restart.

Verifies: no-op off a worker, watermark seeding (history isn't re-injected),
new comments steer, and own-authored comments are skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
import tools.kanban_tools as kt


class FakeAgent:
    def __init__(self):
        self.steers: list[str] = []

    def steer(self, text: str) -> bool:
        self.steers.append(text)
        return True


@pytest.fixture
def worker_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants
        hermes_constants._cached_default_hermes_root = None  # type: ignore[attr-defined]
    except Exception:
        pass
    kb._INITIALIZED_PATHS.clear()
    # Reset module-level poll state so tests don't leak into each other.
    kt._comment_watermark.clear()
    kt._comment_accepted_after_gap.clear()
    kt._comment_poll_last_attempt = 0.0
    return home


def _unthrottle():
    """Bypass the inter-poll rate limit for deterministic tests."""
    kt._comment_poll_last_attempt = 0.0


def test_explicit_consult_registry_request_survives_reopen_without_comment_replay(worker_home):
    import json
    import subprocess
    from agent.side_question import TerminalConsultationStore
    from hermes_state_registry import acquire, release_or_close
    from tools.registry import registry

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="historical work")
        kb.add_comment(conn, tid, author="operator", body="historic business instruction")
    finally:
        conn.close()
    db = acquire()
    db.create_session('caller', 'cli', model='model', system_prompt='prompt')
    release_or_close(db)
    args = {'request_id': 'r1', 'subject_session_id': 'original', 'question': 'What happened?'}
    response = json.loads(registry.dispatch('kanban_consult', args, session_id='caller'))
    assert response['status'] == 'retained_not_dispatched'
    assert 'error' in json.loads(registry.dispatch('kanban_consult', args, session_id='missing'))
    assert 'error' in json.loads(registry.dispatch('kanban_consult', {**args, 'caller_id': 'forged'}, session_id='caller'))
    assert 'error' in json.loads(registry.dispatch('kanban_consult', {**args, 'question': 'different'}, session_id='caller'))
    db = acquire()
    try:
        pending = TerminalConsultationStore(db).pending_requests('caller')
        assert pending == [{'request_id': 'r1', 'subject_session_id': 'original',
                            'destination': 'caller', 'question': 'What happened?'}]
        assert TerminalConsultationStore(db).pending_requests('another-caller') == []
    finally:
        release_or_close(db)
    code = ("import json; from hermes_state import SessionDB; "
            "from agent.side_question import TerminalConsultationStore; "
            "db=SessionDB(); print(json.dumps(TerminalConsultationStore(db).pending_requests('caller'))); db.close()")
    reconstructed = json.loads(subprocess.check_output([sys.executable, '-c', code], text=True))
    assert reconstructed == pending


def test_noop_without_worker_env(worker_home, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    agent = FakeAgent()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def test_comment_after_worker_context_before_first_poll_is_not_lost(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="context snapshot race")
        kb.add_comment(conn, tid, author="desktop", body="already in context")
        context = kb.build_worker_context(conn, tid)
        kb.add_comment(conn, tid, author="desktop", body="arrived after context")
    finally:
        conn.close()
    assert "already in context" in context
    assert "arrived after context" not in context
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    assert any("arrived after context" in note for note in agent.steers)


def test_seed_then_inject_new_comment(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="live task")
        kb.add_comment(conn, tid, author="desktop", body="pre-existing note")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = FakeAgent()

    # First poll seeds the watermark past the existing thread — no injection.
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="actually use the v2 API")
    finally:
        conn.close()

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is True
    assert len(agent.steers) == 1
    assert "v2 API" in agent.steers[0]

    # Watermark advanced — a re-poll with no new comments injects nothing.
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert len(agent.steers) == 1


def test_skips_own_authored_comments(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="echo guard")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = FakeAgent()

    _unthrottle()
    kt.inject_new_comments_from_env(agent)  # seed

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="worker-bot", body="i did a thing")
    finally:
        conn.close()

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def test_delegated_child_in_worker_process_neither_receives_nor_consumes_notes(worker_home, monkeypatch):
    """A delegate_task child inherits the worker's ``HERMES_KANBAN_TASK``; operator notes
    address the worker, so the child must not be steered by them and must not advance the
    shared watermark (which would make the worker miss them) (#112817)."""
    from agent.delegation_context import delegated_child_context

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="live task")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")

    worker = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(worker) is False  # seed

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="operator note for the worker")
    finally:
        conn.close()

    child = FakeAgent()
    with delegated_child_context():
        _unthrottle()
        assert kt.inject_new_comments_from_env(child) is False
    assert child.steers == []

    _unthrottle()
    assert kt.inject_new_comments_from_env(worker) is True
    assert "operator note" in worker.steers[0]


def test_skips_own_authored_comments_without_env_profile(worker_home, monkeypatch):
    """Own comments are skipped even when ``HERMES_PROFILE`` is absent: the
    injection filter resolves the worker's identity the same way the persisted
    write side does (env → ``HERMES_HOME``-derived active profile), so a worker's
    own notes can never steer its live turn as fake operator messages."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="identity echo guard")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.delenv("HERMES_PROFILE_NAME", raising=False)
    agent = FakeAgent()

    _unthrottle()
    kt.inject_new_comments_from_env(agent)  # seed

    identity = kt._persisted_identity()
    assert identity != "worker"  # resolved from HERMES_HOME, not the generic label

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author=identity, body="note to self")
    finally:
        conn.close()

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


@pytest.mark.parametrize("failure", ["false", "exception"])
def test_failed_steer_retries_without_stranding_later_comments(worker_home, monkeypatch, failure):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="retry notes")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")

    class SelectiveAgent:
        def __init__(self):
            self.reject_first = True
            self.accepted = []

        def steer(self, note):
            if "first note" in note and self.reject_first:
                if failure == "exception":
                    raise RuntimeError("not accepted")
                return False
            self.accepted.append(note)
            return True

    agent = SelectiveAgent()
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="first note")
        kb.add_comment(conn, tid, author="worker-bot", body="own note")
        kb.add_comment(conn, tid, author="desktop", body="later note")
    finally:
        conn.close()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    assert len(agent.accepted) == 1 and "later note" in agent.accepted[0]
    agent.reject_first = False
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    assert len(agent.accepted) == 2 and "first note" in agent.accepted[1]
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)


@pytest.mark.parametrize("drain", ["pre_api", "post_tool"])
def test_comment_bodies_and_ids_reach_durable_history(worker_home, monkeypatch, tmp_path, drain):
    import threading
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_iteration_prep import _inject_steer_after_newest_tool_result
    from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results
    from hermes_state import SessionDB
    from tests.agent.test_compression_closed_adoption import _flush_agent

    class BufferedAgent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="durable note identity")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = BufferedAgent()
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    conn = kbc.connect()
    try:
        a = kb.add_comment(conn, tid, author="alice", body="same body")
        b = kb.add_comment(conn, tid, author="bob", body="same body")
    finally:
        conn.close()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    messages = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "content": "result", "tool_call_id": "t"}]
    if drain == "pre_api":
        _inject_steer_after_newest_tool_result(agent, messages, agent._drain_pending_steer(), turn_start=0)
    else:
        apply_pending_steer_to_tool_results(agent, messages, 1)
    db = SessionDB(tmp_path / "history.db")
    db.create_session("original", source="cli")
    assert _flush_agent(db, "original")._flush_messages_to_session_db(messages, [])
    db.close()
    db = SessionDB(tmp_path / "history.db")
    rows = db.get_messages_as_conversation("original", repair_alternation=False)
    # Queue acceptance does not advance the cursor; the real history commit does.
    assert kt._comment_watermark.get(tid, 0) == 0
    agent._session_db = db
    agent.session_id = "original"
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    assert kt._comment_watermark[tid] == b
    db.close()
    steer = rows[-1]
    assert steer["content"].count("same body") == 2
    notes = steer.get("display_metadata", {}).get("consult_notes", [])
    assert {str(note["id"]) for note in notes} == {str(a), str(b)}
    assert [note["author_label"] for note in notes] == ["alice", "bob"]
    assert all(note["task_id"] == tid and note["board_db"] for note in notes)
    assert all(note["text"] in steer["content"] for note in notes)

def test_drained_but_uncommitted_note_is_retried(worker_home, monkeypatch):
    import threading
    from agent.interrupt_control import InterruptControlMixin

    class BufferedAgent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="uncommitted drained note")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = BufferedAgent()
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="needs durable commit")
    finally:
        conn.close()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    # A note still in the queue does not need another queued copy.
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    assert "needs durable commit" in agent._drain_pending_steer()
    # The drain took the note out of the queue; its history write did not occur.
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    assert "needs durable commit" in agent._drain_pending_steer()


def test_failed_history_flush_keeps_note_retryable(worker_home, monkeypatch, tmp_path):
    import threading
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_iteration_prep import _inject_steer_after_newest_tool_result
    from hermes_state import SessionDB
    from tests.agent.test_compression_closed_adoption import _flush_agent

    class BufferedAgent(InterruptControlMixin):
        def __init__(self, db):
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()
            self._session_db = db
            self.session_id = "recipient"

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="failed durable flush")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    db = SessionDB(tmp_path / "recipient.db")
    db.create_session("recipient", source="cli")
    agent = BufferedAgent(db)
    _unthrottle()
    assert not kt.inject_new_comments_from_env(agent)
    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="retain after failure")
    finally:
        conn.close()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    messages = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "content": "result", "tool_call_id": "t"}]
    _inject_steer_after_newest_tool_result(agent, messages, agent._drain_pending_steer(), turn_start=0)
    flush_agent = _flush_agent(db, "recipient")
    append = db.append_messages_batch
    def fail_write(*args, **kwargs):
        raise OSError("injected history failure")
    monkeypatch.setattr(db, "append_messages_batch", fail_write)
    assert not flush_agent._flush_messages_to_session_db(messages, [])
    monkeypatch.setattr(db, "append_messages_batch", append)
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent)
    assert "retain after failure" in agent._drain_pending_steer()
    db.close()


def test_restart_retries_failed_comment_after_later_acceptance(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="restart retry")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")

    class RejectFirst(FakeAgent):
        def steer(self, text):
            if "first note" in text:
                return False
            return super().steer(text)

    first = RejectFirst()
    _unthrottle()
    assert not kt.inject_new_comments_from_env(first)
    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="first note")
        kb.add_comment(conn, tid, author="desktop", body="later note")
    finally:
        conn.close()
    _unthrottle()
    assert kt.inject_new_comments_from_env(first)
    assert len(first.steers) == 1 and "later note" in first.steers[0]

    # Simulate loss of process-local bookkeeping when the consumer restarts.
    kt._comment_watermark.clear()
    kt._comment_accepted_after_gap.clear()
    resumed = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(resumed)
    assert any("first note" in text for text in resumed.steers)
    # Queue acceptance alone did not commit the later note to session history.
    assert any("later note" in text for text in resumed.steers)
