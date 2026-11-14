"""``agent.disabled_tools`` removes single tools after toolset selection.

A profile that lists ``skill_manage`` keeps ``skills_list`` and ``skill_view`` from the same
``skills`` toolset. The removal reaches the eager schemas, the tool_search catalogue and
bridge, dispatch and the agent's own tool set; with the key absent nothing changes.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

import pytest
import yaml

import model_tools

_SKILL_TOOLS = {"skills_list", "skill_view", "skill_manage"}


def _write_config(config: dict) -> None:
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    from hermes_cli import config as hermes_config
    hermes_config._LOAD_CONFIG_CACHE.clear()  # a same-size rewrite in the same tick keeps the stat signature


def _names(defs) -> set[str]:
    return {d["function"]["name"] for d in defs}


@pytest.fixture
def skill_manage_disabled():
    _write_config({"agent": {"disabled_tools": ["skill_manage"]}})


def test_default_profile_keeps_every_skills_tool():
    assert model_tools.configured_disabled_tools() == frozenset()
    assert _SKILL_TOOLS <= _names(model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True))


@pytest.mark.parametrize("enabled", [["skills"], ["hermes-cli"], None])
def test_disabled_tool_leaves_the_eager_schemas(skill_manage_disabled, enabled):
    names = _names(model_tools.get_tool_definitions(enabled_toolsets=enabled, quiet_mode=True))
    assert "skill_manage" not in names
    assert {"skills_list", "skill_view"} <= names


def test_config_edit_is_not_served_from_the_definitions_cache(monkeypatch):
    # Pin the config.yaml fingerprint so only the disabled_tools element of the cache key can move.
    monkeypatch.setattr("hermes_cli.config_backend.config_version", lambda path: ("pinned",))
    assert "skill_manage" in _names(model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True))
    _write_config({"agent": {"disabled_tools": ["skill_manage"]}})
    assert "skill_manage" not in _names(model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True))
    _write_config({"agent": {"disabled_tools": []}})
    assert "skill_manage" in _names(model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True))


def test_scalar_and_quoted_list_forms_parse_like_disabled_toolsets():
    for value in ("skill_manage", '["skill_manage"]'):
        _write_config({"agent": {"disabled_tools": value}})
        assert model_tools.configured_disabled_tools() == frozenset({"skill_manage"})


def test_unknown_name_warns_and_changes_nothing_else():
    _write_config({"agent": {"disabled_tools": ["no_such_tool", "skill_manage"]}})
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        names = _names(model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=False))
    assert "Unknown tool in agent.disabled_tools: no_such_tool" in out.getvalue()
    assert "Unknown tool in agent.disabled_tools: skill_manage" not in out.getvalue()
    assert names >= {"skills_list", "skill_view"} and "skill_manage" not in names


def test_disabled_tool_is_absent_from_tool_search_even_when_deferred():
    _write_config({
        "agent": {"disabled_tools": ["skill_manage"]},
        "tools": {"tool_search": {"enabled": "on", "defer": ["skill_manage", "skill_view"]}},
    })
    eager = model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True)
    names = _names(eager)
    assert "tool_search" in names, "skill_view is deferred, so the bridge must be active"
    assert "skill_manage" not in names and "skill_view" not in names and "skills_list" in names
    assert "skill_manage" not in json.dumps(eager)  # nor named in the bridge's catalogue listing

    catalog = model_tools.get_tool_definitions(enabled_toolsets=["skills"], quiet_mode=True,
                                               skip_tool_search_assembly=True)
    assert "skill_manage" not in _names(catalog)

    found = json.loads(model_tools.handle_function_call(
        "tool_search", {"queries": ["skill_manage", "skill"]}, enabled_toolsets=["skills"]))
    assert "skill_view" in found["tools"] and "skill_manage" not in found["tools"]

    described = json.loads(model_tools.handle_function_call(
        "tool_describe", {"name": "skill_manage"}, enabled_toolsets=["skills"]))
    assert "error" in described


def test_dispatch_refuses_a_disabled_tool_like_an_unknown_one(skill_manage_disabled):
    args = {"action": "create", "name": "should-not-exist", "content": "---\nname: x\n---\n"}
    direct = json.loads(model_tools.handle_function_call("skill_manage", args, enabled_toolsets=["skills"]))
    assert direct == {"error": "Unknown tool: skill_manage"}

    bridged = model_tools.handle_function_call(
        "tool_call", {"calls": [{"name": "skill_manage", "arguments": args}]}, enabled_toolsets=["skills"])
    assert "error" in json.loads(bridged)
    assert not list((Path(os.environ["HERMES_HOME"]) / "skills").rglob("should-not-exist"))


def test_sibling_skills_tools_still_run(skill_manage_disabled):
    listed = json.loads(model_tools.handle_function_call("skills_list", {}, enabled_toolsets=["skills"]))
    assert "error" not in listed
    viewed = json.loads(model_tools.handle_function_call("skill_view", {"name": "missing-skill"},
                                                         enabled_toolsets=["skills"]))
    assert viewed.get("error") != "Unknown tool: skill_view"


def test_agent_never_carries_the_disabled_tool(skill_manage_disabled):
    from run_agent import AIAgent

    with contextlib.redirect_stdout(io.StringIO()):
        agent = AIAgent(base_url="https://api.example.invalid/v1", api_key="test-key", provider="openrouter",
                        model="test/model", enabled_toolsets=["skills"], disabled_toolsets=[],
                        quiet_mode=True, skip_memory=True, skip_context_files=True)
    assert "skill_manage" not in agent.valid_tool_names
    assert {"skills_list", "skill_view"} <= agent.valid_tool_names
    assert "skill_manage" not in _names(agent.tools)


def test_tools_listing_names_the_cut(skill_manage_disabled):
    from hermes_cli.tools_config import toolsets_tools_disabled

    config = {"agent": {"disabled_tools": ["skill_manage"]}}
    assert toolsets_tools_disabled(config, {"skills", "web"}) == {"skills": ["skill_manage"]}
    assert toolsets_tools_disabled({}, {"skills"}) == {}
