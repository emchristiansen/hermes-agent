"""Terminal consultation snapshots retain the model-fed conversation without truncation."""

import pytest

from agent.side_question import load_terminal_consultation_snapshot
from hermes_state import SessionDB


def test_terminal_snapshot_reads_durable_context_and_original_model(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='original-model', system_prompt='original prompt')
        db.append_message('subject', 'user', 'first ' + 'x' * 30000)
        db.append_message('subject', 'assistant', 'answer')
        db.end_session('subject', 'completed')
        snapshot = load_terminal_consultation_snapshot(db, 'subject')
        assert snapshot.model == 'original-model'
        assert snapshot.system_prompt == 'original prompt'
        assert snapshot.history[0]['content'] == 'first ' + 'x' * 30000
        assert snapshot.history[1]['content'] == 'answer'
        assert snapshot.revision == db.conversation_revision('subject', include_ancestors=True)
    finally:
        db.close()


def test_snapshot_rejects_live_or_missing_session(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('live', 'cli', model='model', system_prompt='prompt')
        with pytest.raises(ValueError):
            load_terminal_consultation_snapshot(db, 'live')
        with pytest.raises(ValueError):
            load_terminal_consultation_snapshot(db, 'absent')
    finally:
        db.close()
