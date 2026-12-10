"""The canonical Bot Chat between-turn refresh may replace a known SOUL-origin Home edition with the current SOUL's one
complete block (``agent.home_guidance.soul_edition_stale`` / ``build_with_soul_edition_refresh``); every other session
keeps its frozen edition."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent import home_guidance as hg
from tests.agent.test_home_guidance import _agent, _config, _prompt

pytest_plugins = ["tests.agent.test_home_guidance"]  # its ``home`` fixture

SOUL_A = '<workstation_guidance source="s">\nSOUL edition A\n</workstation_guidance>'
SOUL_B = '<workstation_guidance source="s">\nSOUL edition B\n</workstation_guidance>'


def _db(stored, title):
    db = MagicMock()
    db.db_path = Path(os.environ["HERMES_HOME"]) / "state.db"
    db.get_session.return_value = {"system_prompt": stored}
    db.get_session_title.return_value = title
    db.gateway_routing_entry_for_session.return_value = None
    return db


def _stored_then_revised(home, session_id):
    soul = home.hermes / "SOUL.md"
    soul.write_text(f"I am a role.\n\n{SOUL_A}\n", encoding="utf-8")
    _config(home.hermes)
    first = _agent(session_id=session_id)
    try:
        stored = _prompt(first)
    finally:
        first.close()
    assert stored.count(SOUL_A) == 1
    soul.write_text(f"I am a role.\n\n{SOUL_B}\n", encoding="utf-8")
    return stored


def _restore(agent, db):
    from agent.conversation_loop import _restore_or_build_system_prompt
    agent._session_db = db
    with patch("agent.conversation_loop._refresh_bot_chat_tools"):
        _restore_or_build_system_prompt(agent, None, [{"role": "user", "content": "hi"}])


def test_canonical_bot_chat_refresh_adopts_the_current_soul_edition(home):
    stored = _stored_then_revised(home, "bc1")
    resumed = _agent(session_id="bc1")
    try:
        db = _db(stored, "Bot Chat")
        resumed._session_db = db
        assert hg.soul_edition_stale(resumed, stored)
        _restore(resumed, db)
        rebuilt = resumed._cached_system_prompt
        assert rebuilt.count("<workstation_guidance") == 1 and SOUL_B in rebuilt and "edition A" not in rebuilt
        assert hg.frozen(resumed) == hg.Carried(SOUL_B, "soul")
        # The allowance does not outlive the refresh: an ordinary rebuild keeps the adopted edition.
        assert "_home_guidance_refreshing" not in resumed.__dict__
        (home.hermes / "SOUL.md").write_text(f"I am a role.\n\n{SOUL_A}\n", encoding="utf-8")
        resumed._invalidate_system_prompt()
        assert SOUL_B in _prompt(resumed)
    finally:
        resumed.close()


def test_a_noncanonical_session_keeps_its_frozen_soul_edition(home):
    stored = _stored_then_revised(home, "tr1")
    resumed = _agent(session_id="tr1")
    try:
        db = _db(stored, "Triage")
        resumed._session_db = db
        assert not hg.soul_edition_stale(resumed, stored)
        _restore(resumed, db)
        assert resumed._cached_system_prompt == stored
    finally:
        resumed.close()


def test_a_failed_refresh_build_restores_the_previous_decision(home):
    stored = _stored_then_revised(home, "bc2")
    resumed = _agent(session_id="bc2")
    try:
        resumed._session_db = _db(stored, "Bot Chat")
        hg.restore_home_guidance(resumed, stored)
        before = hg.frozen(resumed)
        with patch.object(type(resumed), "_build_system_prompt", side_effect=RuntimeError("boom")):
            try:
                hg.build_with_soul_edition_refresh(resumed)
            except RuntimeError:
                pass
        assert hg.frozen(resumed) == before and "_home_guidance_refreshing" not in resumed.__dict__
    finally:
        resumed.close()
