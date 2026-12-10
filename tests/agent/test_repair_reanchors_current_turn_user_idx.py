"""``prepare_iteration`` runs the alternation repair, which merges adjacent user rows in place
(after a compaction the role=user summary sits next to the protected first user message). The
index recorded at turn start then points past this turn's user row; hosts that settle the
transcript by that index (WebUI) write the current turn to the FRONT of the context. The
iteration prep must hand back a re-anchored index and mirror it into the persist override."""


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    from persistence_assembly import open_persistence, profile_scope

    return AIAgent(persistence=open_persistence(profile_scope(home=tmp_path)),
                   model="test-model", provider="openai-compat", api_key="test",
                   base_url="http://127.0.0.1:1/v1", max_iterations=4,
                   quiet_mode=True, skip_context_files=True, skip_memory=True)


def test_prepare_iteration_reanchors_after_the_repair_merges_rows(tmp_path, monkeypatch):
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import prepare_iteration

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        messages = [
            {"role": "assistant", "content": "**Context snapshot**"},
            {"role": "user", "content": "compaction summary written as a user row"},
            {"role": "user", "content": "first protected user message"},
            {"role": "assistant", "content": "ok",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
            {"role": "user", "content": "NEW question"},
        ]
        recorded_idx = len(messages) - 1  # what run_conversation records at turn start
        prep = prepare_iteration(
            agent, messages=messages, api_call_count=1,
            user_message="NEW question", current_turn_user_idx=recorded_idx,
        )
        assert prep.action == "fallthrough"
        assert len(prep.messages) < len(messages) + 1 and recorded_idx >= len(prep.messages)
        assert prep.messages[prep.current_turn_user_idx]["content"] == "NEW question"
        assert agent._persist_user_message_idx == prep.current_turn_user_idx
    finally:
        agent._session_db.close()


def test_merged_turn_is_the_anchor_and_a_steer_row_never_is(tmp_path, monkeypatch):
    """The repair folds this turn's text into an unanswered user row before it: that row holds the
    turn (the persist override rewrites only the absorbed part). A later /steer row is user input
    but never this turn's row, so the override (text, timestamp) can never land on it."""
    from agent.prompt_builder import steer_user_row
    from agent.turn_context import _reset_per_turn_agent_state, reanchor_current_turn_user_idx
    from agent.turn_iteration_prep import prepare_iteration

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        messages = [
            {"role": "user", "content": "older ask"},
            {"role": "assistant", "content": "older answer"},
            {"role": "user", "content": "unanswered notice"},
            {"role": "user", "content": "NEW question"},
        ]
        prep = prepare_iteration(agent, messages=messages, api_call_count=1,
                                 user_message="NEW question", current_turn_user_idx=3)
        assert prep.current_turn_user_idx == 2
        assert prep.messages[2]["content"] == "unanswered notice\n\nNEW question"
        assert agent._persist_user_message_idx == 2
        prep.messages += [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
            steer_user_row("a mid-turn steer"),
        ]
        assert reanchor_current_turn_user_idx(prep.messages, "NEW question") == 2
        assert reanchor_current_turn_user_idx([steer_user_row("NEW question")], "NEW question") == -1
    finally:
        agent._session_db.close()
