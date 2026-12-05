"""A branch keeps the provenance its rows carry (R8-BRANCH-01, R8-NIT-03).

The CLI and gateway ``/branch`` commands copy the parent's transcript into a child session. A failed-turn notice that
stands for a real reply (``display_metadata.stands_for_turn_row``), a delivery mirror (``delivery_mirror``) and the
notice's own type (``display_kind``) are what home guidance reads to tell a conversation under way from one with no
reply yet, so the copy keeps them: a child whose prompt survives carries the parent's decision, one whose prompt is lost
says so explicitly, and a child of a history with no reply takes up the configured file on its first actual turn.

The classic CLI's store is its ``GatewaySessionStore`` on a connection to the profile's gateway owner
(``tests.fixtures.gateway_owner``): its ``/branch`` is the owner's ``session.mutate branch``, which forks the stored
transcript, so the rows the CLI copies are the parent's stored rows, not its live list.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent import home_guidance as hg
from tests.agent.test_home_guidance import CORE_B, _agent, _expected_block, _turn
from tests.agent.test_home_guidance_boundaries import (MIRRORS, _append, _conv, _create, _mirror, _mirror_store,
                                                       _next_turn, _rows, _set_prompt, _unavailable_only)
from tests.agent.test_home_guidance_failed_provenance import _compact_live_tail, _gateway_close, _produce
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row

pytest_plugins = ["tests.agent.test_home_guidance"]


@pytest.fixture(autouse=True)
def _own_prompt_toolkit_session():
    """The CLI ``/branch`` prints through prompt_toolkit, whose default session keeps the first output it
    builds (this test's captured stdout) for the whole process, so a later test's capsys would see
    nothing: print through a session of the test's own."""
    from prompt_toolkit.application import create_app_session
    with create_app_session():
        yield


class _Carrier:
    """The session store the *carrier*'s ``/branch`` runs over: the gateway's real ``SessionStore``, or for the CLI
    the profile's gateway owner (its ``store`` and storage handle) and a classic CLI's ``GatewaySessionStore`` client
    of it. ``store`` is the gateway store the producers write through; ``db`` its storage interface handle."""

    def __init__(self, home, monkeypatch, carrier):
        self.carrier, self.owner, self.client = carrier, None, None
        self.store = _mirror_store(home, monkeypatch)
        if carrier == "cli":
            from tests.fixtures.gateway_owner import GatewayOwner
            self.store.close_all_db_handles()
            self.owner = GatewayOwner(home.hermes, monkeypatch)
            self.store, self.client = self.owner.store, self.owner.client()
        self.db = self.store.persistence

    def parent(self):
        """The parent session id: the gateway's own session for its chat, or the session the CLI's owner created."""
        if self.carrier == "gateway":
            from tests.gateway.test_branch_routing_columns import _make_source
            return self.store.get_or_create_session(_make_source()).session_id
        return self.client.create()  # the CLI's ``session.create``; the owner writes the row

    def branch(self, parent, history=None):
        """Run the real ``/branch`` command of the carrier over the parent's live transcript (or *history*, the CLI's
        live list); returns the child id."""
        if self.carrier == "gateway":
            from tests.gateway.test_branch_routing_columns import _make_branch_runner, _make_event, _make_source
            asyncio.run(_make_branch_runner(self.store)._handle_branch_command(_make_event("/branch --here probe")))
            child = self.store.get_or_create_session(_make_source()).session_id
        else:
            from hermes_cli.cli_commands_mixin import CLICommandsMixin
            from hermes_cli.cli_init_mixin import CLIInitMixin
            cli = SimpleNamespace(_agent_running=False, _session_db=self.client, _gateway_session_open=True,
                                  session_id=parent, agent=None, _pending_title=None, _resumed=False,
                                  conversation_history=self.store.load_transcript(parent) if history is None else history,
                                  model="anthropic/claude-sonnet-4.6", max_turns=20, reasoning_config={})
            cli._new_session_id = lambda now, **kw: CLIInitMixin._new_session_id(cli, now, **kw)
            cli._title_session_id = lambda: cli.session_id
            CLICommandsMixin._handle_branch_command(cli, "/branch probe")
            child = cli.session_id
        assert child != parent
        return child

    def close(self):
        if self.owner is not None:
            self.owner.close()
        self.store.close_all_db_handles()


@pytest.mark.parametrize("lose_prompt", [False, True])
@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("shape", ["verification-notice", "late-partial"])
@pytest.mark.parametrize("carrier", ["cli", "gateway"])
def test_a_branch_of_a_reply_behind_a_notice_keeps_the_conversation_under_way(home, no_network, monkeypatch, carrier,
                                                                             shape, compacted, lose_prompt):
    """Real producers write a reply with a failed-turn notice after or before it; the parent is optionally compacted;
    the real ``/branch`` copies it with the parent's prompt. The child carries the notice row that stands for the
    reply. With its prompt it carries A even after the file changes to B; without it, an explicit notice, never B.
    The parent's prompt is unchanged."""
    from agent.message_metadata import STANDS_FOR_TURN_ROW
    run = _Carrier(home, monkeypatch, carrier)
    store, db = run.store, run.db
    try:
        parent = run.parent()
        _produce(home, store, parent, shape)
        if compacted:
            _compact_live_tail(db, parent, 1)
        parent_prompt = session_row(db, parent)["system_prompt"]
        child = run.branch(parent)
        assert session_row(db, child)["system_prompt"] == parent_prompt
        if lose_prompt:
            _set_prompt(db, child, None)
        home.core.write_text(CORE_B, encoding="utf-8")
        sent, decided = _next_turn(db, child, "construction")
        assert "Fixture rule B" not in sent and session_row(db, parent)["system_prompt"] == parent_prompt
        if lose_prompt:
            assert _unavailable_only(sent) and isinstance(decided, hg.Unavailable)
        else:
            assert "Fixture rule A" in sent and isinstance(decided, hg.Carried)
        # The live replay every resume reads (the alternation repair). The CLI's owner forks the stored rows as they
        # are, so an uncompacted child holds the notice and the reply it stands for as the parent does, unfolded.
        assert [m.get("display_metadata") for m in _conv(db, child, repair_alternation=True)
                if m.get("display_kind") == "failed_turn"] == [{STANDS_FOR_TURN_ROW: True}]
    finally:
        run.close()


@pytest.mark.parametrize("history", ["mirror-only", "notice-only"])
@pytest.mark.parametrize("carrier", ["cli", "gateway"])
def test_a_branch_of_a_history_with_no_reply_takes_up_the_file_first(home, no_network, monkeypatch, carrier, history):
    """A parent holding only a delivered brief and outgoing mirror (no turn), or a request whose turn failed before any
    agent was built (the gateway closer's notice): the branch keeps those rows' provenance, so the child's first actual
    turn takes up the configured file instead of reporting a lost decision (R8-NIT-03 for mirrors)."""
    from agent.turn_failure_copy import FAILED_TURN_NOTICE
    run = _Carrier(home, monkeypatch, carrier)
    store, db = run.store, run.db
    try:
        parent = run.parent()
        if history == "mirror-only":
            _mirror(parent, MIRRORS["brief-then-outgoing"])
        else:
            _append(db, parent, "user", "first request")
            _gateway_close(store, parent, FAILED_TURN_NOTICE)
        assert session_row(db, parent)["system_prompt"] is None
        child = run.branch(parent)
        kinds = [(m.get("display_kind"), m.get("display_metadata")) for m in _conv(db, child)
                 if m["role"] == "assistant"]
        _append(db, child, "user", "First actual request to the branch")
        sent, decided = _next_turn(db, child, "construction")
        assert sent.count(_expected_block(home.core)) == 1 and isinstance(decided, hg.Carried)
        assert kinds and all(k == "failed_turn" or (meta or {}).get("delivery_mirror") for k, meta in kinds)
    finally:
        run.close()


def test_a_cli_branch_copies_rows_without_sharing_or_dropping_their_fields(home, no_network, monkeypatch):
    """The CLI's ``/branch`` (the owner's fork of the stored transcript) leaves the CLI's live list unmutated: the
    parent's dicts keep their metadata; the child's rows carry the uid, data-use requirement and provenance; and the
    request the child's next turn builds (``build_api_messages``) carries the text but none of that
    persistence-only metadata."""
    from agent.message_metadata import STANDS_FOR_TURN_ROW
    from agent.turn_context import build_api_messages
    run = _Carrier(home, monkeypatch, "cli")
    store, db = run.store, run.db
    try:
        parent = run.parent()
        _produce(home, store, parent, "late-partial")
        # The stored notice carries a data-use requirement (the store keeps it inside display_metadata); the reply the
        # abandoned turn wrote after it is the row the notice stands for once live replay folds it.
        notice = _rows(db, parent)[-2]
        assert notice["display_kind"] == "failed_turn" and not notice.get("display_metadata")
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET display_metadata = ? WHERE id = ?",
            (json.dumps({"data_use": ["no_training"]}), notice["id"])))
        history = store.load_transcript(parent)
        assert history[-1]["display_metadata"] == {STANDS_FOR_TURN_ROW: True, "data_use": ["no_training"]}
        assert history[-1]["data_use"] == ["no_training"]
        before = json.dumps(history, sort_keys=True, default=str)
        child = run.branch(parent, history)
        assert json.dumps(history, sort_keys=True, default=str) == before
        copied = _conv(db, child, repair_alternation=True)[-1]
        assert copied.get("display_kind") == "failed_turn" and copied["message_uid"] == history[-1]["message_uid"]
        assert copied["display_metadata"] == {STANDS_FOR_TURN_ROW: True, "data_use": ["no_training"]}
        assert copied["data_use"] == ["no_training"]
        child_history = _conv(db, child, repair_alternation=True) + [{"role": "user", "content": "next question"}]
        agent = _agent(session_id=child, persistence=db)
        try:
            prompt = _turn(agent, child_history)
            api, _system = build_api_messages(agent, child_history, current_turn_user_idx=len(child_history) - 1,
                                              ext_prefetch_cache=None, plugin_user_context=None, moa_config=None,
                                              active_system_prompt=prompt)
        finally:
            agent.close()
        wire = json.dumps(api, default=str)
        assert "Here is the first half of the answer you asked" in wire
        assert "display_metadata" not in wire and STANDS_FOR_TURN_ROW not in wire and "display_kind" not in wire
    finally:
        run.close()
