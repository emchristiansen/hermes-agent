"""Cross-profile discovery and real-client routing for ``hermes kanban steer|redirect``."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import threading

import pytest
from websockets.asyncio.server import serve as ws_serve

from hermes_cli import gateway_client as gc
from hermes_cli import gateway_runtime as gr
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from hermes_cli.kanban_redirect import cmd_redirect


class _IsolatedOwnerServer:
    """Real private Unix control socket + loopback WebSocket JSON-RPC owner for one profile home."""

    def __init__(
        self,
        profile_home: Path,
        *,
        ticket: str = "tok-owner-1",
        instance_id: str = "inst-1",
        rpc_handler=None,
        vanish_after_identify: bool = False,
        reject_ticket_malformed: bool = False,
    ):
        self.profile_home = profile_home.resolve()
        self.ticket = ticket
        self.instance_id = instance_id
        self.rpc_handler = rpc_handler
        self.vanish_after_identify = vanish_after_identify
        self.reject_ticket_malformed = reject_ticket_malformed
        self.ticket_requests: list[dict] = []
        self.ws_subprotocols: list[list[str]] = []
        self.rpc_calls: list[tuple[str, dict]] = []
        self._stop = threading.Event()
        self._sock_dir: tempfile.TemporaryDirectory | None = None
        self._sock_path: Path | None = None
        self._ctl_sock: socket.socket | None = None
        self._ctl_thread: threading.Thread | None = None
        self._ws_loop: asyncio.AbstractEventLoop | None = None
        self._ws_thread: threading.Thread | None = None
        self._ws_ready = threading.Event()
        self.ws_port: int | None = None

    def __enter__(self) -> _IsolatedOwnerServer:
        self.profile_home.mkdir(parents=True, exist_ok=True)
        os.chmod(self.profile_home, 0o700)
        self._start_ws()
        self._start_control()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._ctl_sock is not None:
            try:
                self._ctl_sock.close()
            except OSError:
                pass
        if self._ctl_thread is not None:
            self._ctl_thread.join(timeout=3)
        if self._ws_loop is not None:
            self._ws_loop.call_soon_threadsafe(self._ws_loop.stop)
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=3)
        if self._sock_dir is not None:
            self._sock_dir.cleanup()

    def _start_ws(self) -> None:
        ready = self._ws_ready

        async def handle_ws(websocket):
            requested = websocket.request.headers.get_all("Sec-WebSocket-Protocol")
            parsed = [p.strip() for header in requested for p in header.split(",") if p.strip()]
            self.ws_subprotocols.append(parsed)
            async for raw in websocket:
                frame = json.loads(raw)
                rid = frame.get("id")
                method = frame.get("method")
                params = frame.get("params", {})
                self.rpc_calls.append((method, params))
                if self.rpc_handler is not None:
                    status, body = self.rpc_handler(method, params)
                    if status == "error":
                        await websocket.send(json.dumps({"jsonrpc": "2.0", "id": rid, "error": body}))
                    else:
                        await websocket.send(json.dumps({"jsonrpc": "2.0", "id": rid, "result": body}))
                elif method == "session.kanban_run":
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"session_id": "local-target-session", "execution_generation": 4},
                    }))
                elif method in ("session.steer", "session.redirect"):
                    from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems

                    problems = canonical_param_problems(CANONICAL_METHODS[method], params)
                    if problems:
                        await websocket.send(json.dumps({
                            "jsonrpc": "2.0", "id": rid,
                            "error": {"code": 4001, "message": "invalid_params", "data": {"fields": problems}},
                        }))
                        continue
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"status": "queued", "delivered": True},
                    }))
                else:
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32601, "message": "unknown_method"},
                    }))

        def select_subprotocol(_conn, subprotocols):
            expected = gc.GATEWAY_WS_TICKET_PREFIX + self.ticket
            if gc.GATEWAY_WS_PROTOCOL in subprotocols and expected in subprotocols:
                return gc.GATEWAY_WS_PROTOCOL
            return None

        def run_loop():
            loop = asyncio.new_event_loop()
            self._ws_loop = loop
            asyncio.set_event_loop(loop)

            async def start():
                server = await ws_serve(
                    handle_ws,
                    "127.0.0.1",
                    0,
                    subprotocols=[gc.GATEWAY_WS_PROTOCOL],
                    select_subprotocol=select_subprotocol,
                )
                self.ws_port = server.sockets[0].getsockname()[1]
                ready.set()
                return server

            server = loop.run_until_complete(start())
            try:
                loop.run_forever()
            finally:
                server.close()
                loop.run_until_complete(server.wait_closed())
                loop.close()

        self._ws_thread = threading.Thread(target=run_loop, daemon=True)
        self._ws_thread.start()
        assert ready.wait(timeout=5), "isolated WebSocket server failed to start"

    def _start_control(self) -> None:
        # Use a short /tmp path matching gateway_runtime_discovery._socket_path's pointer contract.
        from gateway.control_socket import _home_hash
        self._sock_dir = tempfile.TemporaryDirectory(prefix="hermes-ctl-")
        os.chmod(self._sock_dir.name, 0o700)
        sock_dir = Path(self._sock_dir.name) / f"hermes-gw-{_home_hash(self.profile_home)}"
        sock_dir.mkdir(mode=0o700)
        os.chmod(sock_dir, 0o700)
        sock_path = sock_dir / "control.sock"
        self._sock_path = sock_path
        ctl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ctl.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        ctl.listen(8)
        ctl.settimeout(0.2)
        self._ctl_sock = ctl

        pointer = self.profile_home / "gateway.sock.path"
        pointer.write_text(str(sock_path), encoding="utf-8")
        os.chmod(pointer, 0o600)

        def serve_control():
            while not self._stop.is_set():
                try:
                    conn, _ = ctl.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    raw = b""
                    while b"\n" not in raw:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        raw += chunk
                    if not raw:
                        continue
                    req = json.loads(raw.decode("utf-8"))
                    verb = req.get("verb")
                    if verb == "identify":
                        reply = {
                            "ok": True,
                            "protocol": 1,
                            "id": req.get("id", 1),
                            "result": {
                                "state": "ready",
                                "profile_id": str(self.profile_home),
                                "served_profiles": [
                                    {"home": str(self.profile_home), "profile_id": str(self.profile_home)},
                                ],
                                "instance_id": self.instance_id,
                                "authority_epoch": 1,
                                "runtime_protocol": 1,
                                "api_origin": f"http://127.0.0.1:{self.ws_port}",
                                "supervisor": "none",
                                "capabilities": ["session-authority-v1"],
                            },
                        }
                        conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                        if self.vanish_after_identify:
                            try:
                                ctl.close()
                            except OSError:
                                pass
                            try:
                                sock_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                            break
                    elif verb == "session-ticket":
                        self.ticket_requests.append(req.get("params", {}))
                        if self.reject_ticket_malformed:
                            conn.sendall(b'{"ok": false, "error": "denied"}\n')
                            continue
                        reply = {
                            "ok": True,
                            "protocol": 1,
                            "id": req.get("id", 1),
                            "result": {
                                "profile_id": str(self.profile_home),
                                "instance_id": self.instance_id,
                                "runtime_protocol": 1,
                                "ticket": self.ticket,
                            },
                        }
                        conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))

        self._ctl_thread = threading.Thread(target=serve_control, daemon=True)
        self._ctl_thread.start()


def _setup_board(
    tmp_path: Path,
    monkeypatch,
    *,
    assignee: str | None = "implementer",
    caller_profile: str = "reviewer",
    create_assignee_profile: bool = True,
    admit: bool = True,
    admit_db: str | None = None,
    complete: bool = False,
):
    kanban_home = tmp_path / "hermes"
    caller_home = kanban_home / "profiles" / caller_profile
    caller_home.mkdir(parents=True)
    (caller_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    target_home: Path | None = None
    if assignee:
        target_home = kanban_home / "profiles" / assignee
        if create_assignee_profile:
            target_home.mkdir(parents=True)
            (target_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_home))
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    # Never allow any test in this module to start a gateway.
    monkeypatch.setattr(
        gr,
        "ensure_gateway_runtime",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ensure_gateway_runtime must not be called")),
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
            db_value = admit_db if admit_db is not None else str((target_home or caller_home) / "state.db")
            kb._append_event(
                conn, task_id, "owner_admitted",
                {"db": db_value, "session_id": "local-target-session",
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
@pytest.mark.parametrize("finite_sender", [True, False])
def test_steer_routes_through_real_client_and_ticket_to_resolved_owner(
    tmp_path, monkeypatch, capsys, explicit_run, finite_sender,
):
    monkeypatch.setenv("HERMES_SESSION_ID", "s42")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "quality")
    task_id, run_id, caller_home, target_home = _setup_board(tmp_path, monkeypatch, caller_profile="quality")
    if finite_sender:
        with connect_closing(board="theseus-active") as conn:
            source = kb.create_task(conn, title="Sending task", assignee="quality", workspace_kind="scratch")
            kb.recompute_ready(conn)
            sender = kb.claim_task(conn, source)
        monkeypatch.setenv("HERMES_KANBAN_TASK", source)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(sender.current_run_id))
        monkeypatch.setenv("HERMES_SESSION_SOURCE", "kanban")
    assert target_home is not None
    with _IsolatedOwnerServer(target_home, ticket="tok-real-owner-42") as owner:
        rc = cmd_redirect(_args(task_id, run_id=run_id if explicit_run else None, text="hello worker"))
    out = json.loads(capsys.readouterr().out)
    assert rc == 0, out
    assert out["status"] == "queued"
    assert out["run_id"] == run_id
    assert out["session_id"] == "local-target-session"
    assert out["execution_generation"] == 4
    assert len(owner.ticket_requests) == 1
    assert owner.ticket_requests[0]["profile_id"] == str(target_home.resolve())
    assert owner.ticket_requests[0]["instance_id"] == "inst-1"
    assert owner.ws_subprotocols == [[gc.GATEWAY_WS_PROTOCOL, gc.GATEWAY_WS_TICKET_PREFIX + "tok-real-owner-42"]]
    assert owner.rpc_calls == [
        ("session.kanban_run", {"board": "theseus-active", "task_id": task_id, "run_id": run_id}),
        ("session.steer", {"session_id": "local-target-session", "execution_generation": 4, "text": "hello worker",
                           "steer_sender": {"profile": "quality", "session": "s42"}}),
    ]
    assert caller_home.resolve() != target_home.resolve()


def test_steer_unadmitted_resolves_real_assignee_profile_and_dials_owner(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch, admit=False)
    assert target_home is not None
    with _IsolatedOwnerServer(target_home, ticket="tok-assignee-7") as owner:
        rc = cmd_redirect(_args(task_id, run_id=run_id, text="via assignee"))
    out = json.loads(capsys.readouterr().out)
    assert rc == 0, out
    assert out["status"] == "queued"
    assert owner.ticket_requests[0]["profile_id"] == str(target_home.resolve())
    assert owner.ws_subprotocols == [[gc.GATEWAY_WS_PROTOCOL, gc.GATEWAY_WS_TICKET_PREFIX + "tok-assignee-7"]]
    assert "steer_sender" not in owner.rpc_calls[-1][1]


def test_steer_unadmitted_refuses_absent_owner_without_starting_gateway(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, _target_home = _setup_board(tmp_path, monkeypatch, admit=False)
    rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}


@pytest.mark.parametrize("explicit_run", [True, False])
def test_steer_refuses_missing_assignee_profile_without_starting_gateway(tmp_path, monkeypatch, capsys, explicit_run):
    task_id, run_id, _caller_home, _target_home = _setup_board(
        tmp_path, monkeypatch, assignee="missing-profile", create_assignee_profile=False, admit=False,
    )
    rc = cmd_redirect(_args(task_id, run_id=run_id if explicit_run else None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}


@pytest.mark.parametrize("foreign_db", [
    r"C:\Users\remote\.hermes\state.db",
    r"\\fileserver\share\hermes\state.db",
    "relative/profile/state.db",
    "/nonexistent-foreign-host/hermes/profiles/implementer/state.db",
])
def test_steer_refuses_nonlocal_admission_marker_without_starting_or_dialing(tmp_path, monkeypatch, capsys, foreign_db):
    task_id, run_id, _caller_home, target_home = _setup_board(
        tmp_path, monkeypatch, admit=True, admit_db=foreign_db,
    )
    assert target_home is not None
    # Even if a local profile matching task.assignee has a live owner, a nonlocal admission marker must not dial it.
    with _IsolatedOwnerServer(target_home) as owner:
        rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}
    assert owner.ticket_requests == []
    assert owner.rpc_calls == []


@pytest.mark.parametrize(("marker", "existing_file"), [
    ("unrelated/state.db", False),
    ("unrelated/analytics.db", True),
    ("hermes/profiles/ghost/state.db", False),
])
def test_steer_refuses_invalid_owner_before_socket_probe(tmp_path, monkeypatch, capsys, marker, existing_file):
    db = tmp_path / marker
    db.parent.mkdir(parents=True)
    if existing_file:
        db.touch()
    task_id, run_id, _, _ = _setup_board(tmp_path, monkeypatch, admit_db=str(db))
    monkeypatch.setattr(gr, "discover_gateway_endpoint", lambda home: pytest.fail(f"unexpected probe of {home}"))
    rc = cmd_redirect(_args(task_id, run_id=run_id))
    assert rc == 3
    assert json.loads(capsys.readouterr().out) == {"status": "refused", "stage": "discovery", "reason": "not_found"}


@pytest.mark.parametrize("scoped", [False, True])
def test_steer_opens_selected_board_readonly(tmp_path, monkeypatch, scoped):
    _setup_board(tmp_path, monkeypatch)
    board_db = kb.kanban_db_path(board="theseus-active")
    pinned_db = tmp_path / "pinned.db"
    pinned_db.touch()
    monkeypatch.setenv("HERMES_KANBAN_DB", str(pinned_db))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    opened = []
    connect = sqlite3.connect

    def record_open(database, **kwargs):
        opened.append((database, kwargs))
        return connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", record_open)
    with kb.scoped_current_board("theseus-active") if scoped else nullcontext():
        rc = cmd_redirect(_args("missing-task"))
    assert rc == 3
    expected = board_db if scoped else pinned_db
    assert opened == [(expected.as_uri() + "?mode=ro", {"uri": True})]


def test_steer_refuses_absent_board_with_explicit_run_without_starting_gateway(tmp_path, monkeypatch, capsys):
    kanban_home = tmp_path / "hermes"
    caller_home = kanban_home / "profiles" / "reviewer"
    caller_home.mkdir(parents=True)
    (caller_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_home))
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "no-such-board")
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr(
        gr,
        "ensure_gateway_runtime",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ensure_gateway_runtime must not be called")),
    )
    rc = cmd_redirect(_args("t_missing", run_id=9))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "not_found"}


def test_steer_refuses_stale_and_reassigned_claim_and_preserves_authority_verdict(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch, complete=True)
    assert target_home is not None
    # Current-run form refuses immediately without dialing any gateway.
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out["status"] == "refused" and out["reason"] == "stale_kanban_claim"

    # Explicit --run dials the real isolated owner; its authority refusal is preserved verbatim.
    def refuse_stale(method, _params):
        assert method == "session.kanban_run"
        return "error", {"code": -32000, "message": "stale_kanban_claim"}

    with _IsolatedOwnerServer(target_home, rpc_handler=refuse_stale) as owner:
        rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "stale_kanban_claim"}
    assert len(owner.ticket_requests) == 1

    # Reassigned / superseded run: new run_id claimed by a second profile; explicit old run still hits old owner -> stale.
    second_home = target_home.parent / "implementer-two"
    second_home.mkdir()
    (second_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with connect_closing(board="theseus-active") as conn:
        conn.execute(
            "UPDATE tasks SET status = 'ready', assignee = ?, current_run_id = NULL WHERE id = ?",
            ("implementer-two", task_id),
        )
        conn.commit()
        kb.recompute_ready(conn)
        reclaimed = kb.claim_task(conn, task_id)
        new_run_id = reclaimed.current_run_id
        assert new_run_id != run_id
        kb._append_event(
            conn, task_id, "owner_admitted",
            {"db": str(second_home / "state.db"), "session_id": "new-session",
             "request_id": f'kanban:["theseus-active","{task_id}",{new_run_id}]'},
            run_id=new_run_id,
        )
    with _IsolatedOwnerServer(target_home, rpc_handler=refuse_stale) as old_owner:
        rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out == {"status": "refused", "stage": "discovery", "reason": "stale_kanban_claim"}
    assert len(old_owner.ticket_requests) == 1

    # Kept-on-card authority verdict on the active successor run stays exit 0 ("kept").
    def answer_kept(method, _params):
        if method == "session.kanban_run":
            return "result", {"session_id": "new-session", "execution_generation": 9}
        return "result", {"status": "rejected", "delivered": False, "kept": "task_comment"}

    with _IsolatedOwnerServer(second_home, rpc_handler=answer_kept) as new_owner:
        rc = cmd_redirect(_args(task_id, run_id=None, text="keep this"))
    out = json.loads(capsys.readouterr().out)
    assert rc == 0, out
    assert out["status"] == "kept" and out["note"] == "kept on card, not delivered"
    assert out["run_id"] == new_run_id and out["session_id"] == "new-session"
    assert new_owner.ticket_requests[0]["profile_id"] == str(second_home.resolve())


def test_steer_preserves_typed_verdict_when_owner_vanishes_during_attach(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, target_home = _setup_board(tmp_path, monkeypatch)
    assert target_home is not None
    # Owner answers identify (discovery succeeds), then unlinks and closes its control socket before session-ticket.
    with _IsolatedOwnerServer(target_home, vanish_after_identify=True):
        rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 4, out
    assert out["status"] == "unreachable"
    assert "reason" in out and out["reason"]

    # Control socket returns a malformed/refused ticket response (DiscoveryError) -> typed unreachable verdict, no traceback.
    with _IsolatedOwnerServer(target_home, reject_ticket_malformed=True):
        rc = cmd_redirect(_args(task_id, run_id=run_id))
    out = json.loads(capsys.readouterr().out)
    assert rc == 4, out
    assert out["status"] == "unreachable"
    assert "inaccessible" in out["reason"]


def test_steer_distinguishes_unavailable_database_and_removed_board_from_stale_claim(tmp_path, monkeypatch, capsys):
    task_id, run_id, _caller_home, _target_home = _setup_board(tmp_path, monkeypatch)
    db_path = kb.kanban_db_path(board="theseus-active")

    # 1. Temporarily unavailable database during open -> exit 4 unreachable, NOT stale_kanban_claim.
    real_connect = sqlite3.connect

    def locked_connect(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", locked_connect)
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 4, out
    assert out["status"] == "unreachable" and out["stage"] == "discovery"
    assert "kanban_board_unavailable" in out["reason"]
    monkeypatch.setattr(sqlite3, "connect", real_connect)

    # 2. Temporarily unavailable database during task lookup -> exit 4 unreachable, NOT stale_kanban_claim.
    monkeypatch.setattr(
        kb, "get_task",
        lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 4, out
    assert out["status"] == "unreachable" and out["stage"] == "discovery"
    assert "kanban_board_unavailable" in out["reason"]
    monkeypatch.undo()

    # 3. Board removed between is_file() and sqlite3.connect() -> exit 3 discovery not_found, NOT stale_kanban_claim.
    _, _, _, _ = _setup_board(tmp_path / "r2", monkeypatch)
    db_path2 = kb.kanban_db_path(board="theseus-active")

    def vanish_then_connect(target, *args, **kwargs):
        db_path2.unlink(missing_ok=True)
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", vanish_then_connect)
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3, out
    assert out == {"status": "refused", "stage": "discovery", "reason": "not_found"}
    monkeypatch.setattr(sqlite3, "connect", real_connect)

    # 4. Uninitialized SQLite file (no tasks table) -> exit 3 discovery not_found, NOT stale_kanban_claim.
    empty_db = tmp_path / "empty.db"
    c = real_connect(empty_db)
    c.close()
    monkeypatch.setenv("HERMES_KANBAN_DB", str(empty_db))
    rc = cmd_redirect(_args(task_id, run_id=None))
    out = json.loads(capsys.readouterr().out)
    assert rc == 3, out
    assert out == {"status": "refused", "stage": "discovery", "reason": "not_found"}
