"""Cross-profile discovery for ``hermes kanban steer|redirect`` (intake t_6c84a97e)."""
from __future__ import annotations

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from hermes_cli import gateway_client as gc
from hermes_cli import gateway_runtime as gr
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from hermes_cli.kanban_redirect import cmd_redirect


def _setup_board(tmp_path: Path, monkeypatch, *, assignee: str = "implementer",
                 caller_profile: str = "reviewer", admit: bool = True, complete: bool = False):
    kanban_home = tmp_path / "hermes"
    caller_home = kanban_home / "profiles" / caller_profile
    target_home = kanban_home / "profiles" / assignee
    caller_home.mkdir(parents=True)
    target_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_home))
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr(
        "hermes_cli.profiles.resolve_profile_env",
        lambda name: str(kanban_home / "profiles" / name),
    )
    kb.create_board("theseus-active")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "theseus-active")
    with connect_closing(board="theseus-active") as conn:
        task_id = kb.create_task(
            conn, title="Target task", body="Do work",
            assignee=assignee, workspace_kind="scratch",
        )
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
        run_id = task.current_run_id
        if admit:
            kb._append_event(
                conn, task_id, "owner_admitted",
                {"db": str(target_home / "state.db"), "session_id": "local-target-session",
                 "request_id": f'kanban:["theseus-active","{task_id}",{run_id}]'},
                run_id=run_id,
            )
        if complete:
            kb.complete_task(conn, task_id, summary="done", result="ok")
    return task_id, run_id, caller_home, target_home


def _args(task_id: str, *, run_id: int | None = None, text: str = "please check X") -> argparse.Namespace:
    return argparse.Namespace(
        task_id=task_id,
        run=run_id,
        text=[text],
        kanban_action="steer",
    )


@pytest.mark.parametrize("explicit_run", [True, False])
def test_steer_finds_active_run_worker_across_profiles(tmp_path, monkeypatch, capsys, explicit_run):
    task_id, run_id, caller_home, target_home = _setup_board(tmp_path, monkeypatch)
    fake_endpoint = gr.GatewayEndpoint(
        profile_id=str(target_home), instance_id="inst-1", authority_epoch=1,
        runtime_protocol=1, api_origin="http://127.0.0.1:18789",
        supervisor="none", capabilities=frozenset({"session-authority-v1"}),
    )
    discovered_homes: list[Path] = []
    connected_targets: list[tuple[object, Path | None]] = []
    rpc_calls: list[tuple[str, dict]] = []

    def fake_discover(home, *, timeout=2.0):
        discovered_homes.append(Path(home))
        assert Path(home).resolve() == target_home.resolve(), f"dialed wrong profile: {home}"
        return gr.GatewayDiscovery("ready", fake_endpoint)

    class Client:
        async def rpc(self, method, **params):
            rpc_calls.append((method, params))
            if method == "session.kanban_run":
                return {"session_id": "local-target-session", "execution_generation": 4}
            if method == "session.steer":
                return {"status": "queued", "delivered": True}
            raise AssertionError(f"unexpected rpc: {method}")

    @asynccontextmanager
    async def fake_connect(endpoint=None, subject=None, ready_timeout=None, *, max_size=8 * 1024 * 1024,
                           profile_home=None):
        connected_targets.append((endpoint, profile_home))
        yield Client()

    monkeypatch.setattr(gr, "discover_gateway_endpoint", fake_discover)
    monkeypatch.setattr(gc, "connect_gateway", fake_connect)

    rc = cmd_redirect(_args(task_id, run_id=run_id if explicit_run else None, text="hello worker"))
    out = json.loads(capsys.readouterr().out)
    assert rc == 0, out
    assert out["status"] == "queued"
    assert out["run_id"] == run_id
    assert out["session_id"] == "local-target-session"
    assert discovered_homes == [target_home.resolve()]
    assert connected_targets == [(fake_endpoint, target_home.resolve())]
    assert rpc_calls == [
        ("session.kanban_run", {"board": "theseus-active", "task_id": task_id, "run_id": run_id}),
        ("session.steer", {"session_id": "local-target-session", "execution_generation": 4, "text": "hello worker"}),
    ]
    assert caller_home.resolve() != target_home.resolve()


def test_steer_refuses_terminal_run_current_and_explicit(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch, complete=True)
    # Current-run form refuses immediately without dialing any gateway.
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out["status"] == "refused" and out["reason"] == "stale_kanban_claim"

    # Explicit --run against a live owner gateway refuses stale_kanban_claim at discovery.
    fake_endpoint = gr.GatewayEndpoint(
        profile_id=str(target_home), instance_id="inst-1", authority_epoch=1,
        runtime_protocol=1, api_origin="http://127.0.0.1:18789",
        supervisor="none", capabilities=frozenset({"session-authority-v1"}),
    )
    monkeypatch.setattr(gr, "discover_gateway_endpoint", lambda home, *, timeout=2.0: gr.GatewayDiscovery("ready", fake_endpoint))

    class Client:
        async def rpc(self, method, **params):
            assert method == "session.kanban_run"
            raise gc.GatewayRPCError("stale_kanban_claim")

    @asynccontextmanager
    async def fake_connect(endpoint=None, subject=None, ready_timeout=None, *, max_size=8 * 1024 * 1024,
                           profile_home=None):
        yield Client()

    monkeypatch.setattr(gc, "connect_gateway", fake_connect)
    rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "stale_kanban_claim"}


def test_steer_refuses_run_whose_owner_gateway_died_without_spawning(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, _target_home = _setup_board(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gr, "discover_gateway_endpoint",
        lambda home, *, timeout=2.0: gr.GatewayDiscovery("absent"),
    )

    def must_not_connect(*args, **kwargs):
        raise AssertionError("connect_gateway must not be called when target owner is absent")

    monkeypatch.setattr(gc, "connect_gateway", must_not_connect)
    rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}


def test_steer_refuses_run_whose_worker_session_died_inside_live_owner(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch)
    fake_endpoint = gr.GatewayEndpoint(
        profile_id=str(target_home), instance_id="inst-1", authority_epoch=1,
        runtime_protocol=1, api_origin="http://127.0.0.1:18789",
        supervisor="none", capabilities=frozenset({"session-authority-v1"}),
    )
    monkeypatch.setattr(gr, "discover_gateway_endpoint", lambda home, *, timeout=2.0: gr.GatewayDiscovery("ready", fake_endpoint))

    class Client:
        async def rpc(self, method, **params):
            assert method == "session.kanban_run"
            raise gc.GatewayRPCError("stale_kanban_claim")

    @asynccontextmanager
    async def fake_connect(endpoint=None, subject=None, ready_timeout=None, *, max_size=8 * 1024 * 1024,
                           profile_home=None):
        yield Client()

    monkeypatch.setattr(gc, "connect_gateway", fake_connect)
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "stale_kanban_claim"}


def test_steer_falls_back_to_assignee_profile_when_unadmitted_and_refuses_not_found(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch, admit=False)
    discovered: list[Path] = []

    def fake_discover(home, *, timeout=2.0):
        discovered.append(Path(home))
        return gr.GatewayDiscovery("absent")

    monkeypatch.setattr(gr, "discover_gateway_endpoint", fake_discover)
    rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert discovered == [target_home.resolve()]
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}
