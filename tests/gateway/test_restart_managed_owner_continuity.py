"""A disposable gateway retains its real managed worker across an aborted restart."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading

import pytest

from gateway.control_socket import pause_gateway_preserving_active
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.gateway.test_normal_runtime_boot import control
from tests.waiting import async_wait_until


@pytest.mark.platforms("linux")
def test_preserving_control_reports_unknown_after_loop_handoff_failure(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")
    with daemon(root, home, env, barrier=True, fixture="preserving_control_failure_daemon.py") as (owner, _desc):
        reply = pause_gateway_preserving_active(home)
        assert reply["request_outcome"] == "unknown"
        assert not reply["pausing"] and not reply["already_stopping"]
        assert owner.poll() is None


@pytest.mark.platforms("linux")
def test_preserving_control_rejects_another_incarnation_before_request(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")
    with daemon(root, home, env, barrier=False) as (owner, _desc):
        from gateway.status import get_process_start_time
        started = get_process_start_time(owner.pid)
        assert started is not None
        for pid, start in ((owner.pid + 1, started), (owner.pid, started + 1)):
            response = pause_gateway_preserving_active(home, expected_pid=pid, expected_start_time=start)
            assert response["request_outcome"] == "identity_mismatch"
            assert not response["pausing"]
            assert owner.poll() is None
        # The refusal did not schedule a restart: a fresh correct request can still be admitted.
        accepted = pause_gateway_preserving_active(home, expected_pid=owner.pid, expected_start_time=started)
        assert accepted["pausing"] and accepted["attempt_id"]
        assert owner.wait(timeout=60) == 75


@pytest.mark.platforms("linux")
def test_preserving_update_helper_checkpoints_before_real_owner_exit(tmp_path, monkeypatch):
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")
    monkeypatch.setattr(record, "record_path", lambda: tmp_path / "pause-record.json")
    monkeypatch.setattr(pause, "_drain_budget", lambda: 60.0)
    with daemon(root, home, env, barrier=False) as (owner, _desc):
        started = get_process_start_time(owner.pid)
        assert started is not None
        entry = {"pid": owner.pid, "ct": started, "home": str(home), "argv": ["gateway"]}
        token = {"pause_id": "disposable", "resume_needed": True, "stop_requested": [str(owner.pid)],
                 "unmapped": [entry], "identities": {str(owner.pid): record.identity(owner.pid)["ct"]}}
        fence = pause._stop_gateways_preserving(token, [entry])
        assert owner.wait(timeout=5) == 75
        assert record.read()["token"]["stop_sent"] == [str(owner.pid)]
        contender = ProfileOwnership()
        try:
            with pytest.raises(OwnershipConflict):
                contender.reserve([home])
            fence.close()
            contender.reserve([home])
        finally:
            contender.close()


@pytest.mark.platforms("linux")
def test_failed_durable_checkpoint_does_not_request_real_owner_stop(tmp_path, monkeypatch):
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli import update_pause_record as record

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")

    def fail_record(*args, **kwargs):
        raise OSError("injected record failure")

    monkeypatch.setattr(record, "write", fail_record)
    with daemon(root, home, env, barrier=False) as (owner, _desc):
        entry = {"pid": owner.pid, "ct": get_process_start_time(owner.pid), "home": str(home), "argv": ["gateway"]}
        assert entry["ct"] is not None
        token = {"pause_id": "disposable", "resume_needed": True, "stop_requested": [str(owner.pid)],
                 "unmapped": [entry], "identities": {str(owner.pid): record.identity(owner.pid)["ct"]}}
        with pytest.raises(OSError, match="injected record failure"):
            pause._stop_gateways_preserving(token, [entry])
        assert owner.poll() is None
        response = pause_gateway_preserving_active(home, expected_pid=owner.pid, expected_start_time=entry["ct"])
        assert response["pausing"]
        assert owner.wait(timeout=60) == 75


@pytest.mark.platforms("linux")
def test_preserving_control_ack_is_followed_by_actual_idle_owner_exit(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")
    with daemon(root, home, env, barrier=False) as (owner, _desc):
        accepted = pause_gateway_preserving_active(home)
        assert accepted["pausing"] and accepted["attempt_id"]
        # ACK means accepted; only the original process's actual exit proves completion.
        assert owner.wait(timeout=60) == 75


@pytest.mark.platforms("linux")
def test_restart_abort_preserves_managed_owner_and_queued_turn(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False, "managed_workers": True},
        "model": {"provider": "custom", "default": "managed-model", "base_url": url},
        "auxiliary": {"title_generation": {"enabled": False}},
        "platform_toolsets": {"cli": []},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url, PYTHONUNBUFFERED="1",
               HERMES_RESTART_AFTER_TURN_TIMEOUT="0")

    def query(sql, args=()):
        with closing(sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)) as db:
            return db.execute(sql, args).fetchall()

    async def exercise(owner, desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, "session.create", request_id="continuity", source="cli", cwd=str(home),
                                model="managed-model", provider="custom", base_url=url,
                                api_key="loopback-only", toolsets=[], ignore_rules=True)
            sid = created["result"]["session_id"]
            first = await rpc(ws, "prompt.submit", session_id=sid, input_id="first", text="BLOCK_STARTED")
            assert "result" in first, first
            assert await asyncio.to_thread(peer.blocked.wait, 30)
            await async_wait_until(lambda: query("SELECT status FROM worker_executions WHERE session_id=?", (sid,))
                                   == [("running",)], timeout=30, what="managed worker ledger to start")
            second = await rpc(ws, "prompt.submit", session_id=sid, input_id="second", text="FOLLOWER")
            assert "result" in second, second
            assert query("SELECT status FROM session_admissions WHERE request_id='second'") == [("queued",)]
            pause = await asyncio.to_thread(
                subprocess.run, [sys.executable, "-m", "hermes_cli.main", "gateway", "request-preserving-pause"],
                cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False)
            assert pause.returncode == 0, pause.stdout + pause.stderr
            assert "not proof of exit" in pause.stdout.lower()
            match = re.search(r"attempt ([0-9a-f-]+), PID", pause.stdout)
            assert match, pause.stdout
            attempt_id = match.group(1)
            log = home / "logs" / "gateway.log"
            await async_wait_until(lambda: log.exists() and "Restart cancelled: active work did not drain" in log.read_text(),
                                   timeout=30, what="restart abort")
            await async_wait_until(
                lambda: control(home, "identify").get("preserving_restart")
                == {"attempt_id": attempt_id, "state": "aborted"},
                timeout=30, what="matching restart attempt to abort")
            assert owner.poll() is None
            assert query("SELECT status FROM session_admissions WHERE request_id='first'") == [("started",)]
            peer.release.set()
            await async_wait_until(lambda: query("SELECT request_id,status FROM session_admissions ORDER BY request_id")
                                   == [("first", "terminal"), ("second", "terminal")],
                                   timeout=90, what="both managed admissions to settle")
            assert query("SELECT status FROM worker_executions WHERE session_id=?", (sid,)) == [("terminal",), ("terminal",)]
            result = await rpc(ws, "session.resume", session_id=sid)
            messages = json.dumps(result["result"]["messages"])
            assert "RECOVERY_ACK_BLOCK_STARTED" in messages and "RECOVERY_ACK_FOLLOWER" in messages
            texts = [next((m.get("content") for m in reversed(r["messages"]) if m["role"] == "user"), "")
                     for r in peer.requests]
            assert texts.count("BLOCK_STARTED") == texts.count("FOLLOWER") == 1
            assert owner.poll() is None

    try:
        with daemon(root, home, env, barrier=False) as (owner, desc):
            asyncio.run(exercise(owner, desc))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
