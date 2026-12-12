"""``hermes kanban redirect|steer <task_id> <text>``: correct the LIVE attempt of a card.

Two owner calls on the caller's own identity, both through the gateway that owns the attempt:
``session.kanban_run`` (read-only, ``session:read``) binds the named run to its session and execution
generation, then ``session.redirect`` / ``session.steer`` (``session:control``) carries that generation to
the protected control point, which rechecks claim, run and generation. An attempt that ended, was
reclaimed or was replaced is reported stale and nothing is delivered to a successor run; a correction the
owner could not hand to a live agent is kept on the card's task and answered as kept. Sending the same
correction again may duplicate it, never lose it: this verb never waits on an earlier send.

Exit 0: delivered, or kept on the card and not delivered (the owner's rejected-but-kept answer). 3: refused
(stale run, denied, validation, rejected); a refusal makes no claim about retention, because the owner may
already have kept the text on the card before refusing. 4: the owner could not be reached or could not say
whether the text was applied (unreachable, timeout, correction_outcome_unknown). Only
correction_outcome_unknown says the owner retained the text; a transport failure may have happened before
the owner received it. In every exit-4 case a resend is safe: a message resend only, never a business replay.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sqlite3


_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


class _BoardMissingError(RuntimeError):
    """The local kanban board is absent or uninitialized."""


class _BoardUnavailableError(RuntimeError):
    """The local kanban database could not be read due to a transient or storage error."""


def _is_missing_table_error(exc: sqlite3.OperationalError) -> bool:
    return "no such table" in str(exc).lower()


def _is_missing_db_file_error(exc: sqlite3.OperationalError, db_path: Path) -> bool:
    return "unable to open database file" in str(exc).lower() and not db_path.is_file()


def _print(payload) -> None:
    print(json.dumps(payload, sort_keys=True))


#: The owner reasons that say a correction may or may not have been applied. Every other owner refusal
#: (``unknown_method``, ``invalid_timeout``, authorization, stale, validation, ...) is a definitive refusal of
#: this request and exits 3; it says nothing about retention, because the owner may already have kept the
#: text on the card before refusing. A transport timeout or lost connection is not an owner reason: it is a
#: plain ``GatewayClientError`` and is exit 4 (unreachable).
AMBIGUOUS_REASONS = frozenset({"correction_outcome_unknown"})


def _ambiguous(reason: str) -> bool:
    return reason in AMBIGUOUS_REASONS


def _local_owner_home_from_db(raw_db: str) -> Path | None:
    """Validate an ``owner_admitted`` ``db`` path as an applicable local profile home, or None."""
    if not raw_db or "\x00" in raw_db:
        return None
    if os.name != "nt" and (_WINDOWS_DRIVE_RE.match(raw_db) or raw_db.startswith("\\\\")):
        return None
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        return None
    candidate = db_path.parent if db_path.suffix == ".db" else db_path
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_dir():
        return None
    from hermes_cli.profiles import profile_root_for_env_home
    from hermes_constants import (
        get_default_hermes_root,
        named_profile_is_live,
    )
    root = profile_root_for_env_home(os.environ.get("HERMES_HOME", ""), get_default_hermes_root()).resolve()
    if resolved.parent == (root / "profiles").resolve():
        return resolved if named_profile_is_live(resolved) else None

    from persistence_assembly import profile_scope, store_location
    store = store_location(profile_scope(home=resolved))
    if store is None:
        return resolved if db_path == resolved else None
    return resolved if db_path == store and store.is_file() else None


def _resolve_owner_home(conn: sqlite3.Connection, task, task_id: str, run_id: int) -> Path | None:
    """Profile home of the gateway that owns *(task_id, run_id)*, or None when unresolved.

    Reads the run's ``owner_admitted`` event first (whose ``db`` records the admitting owner's store
    path, e.g. ``<profile_home>/state.db``), validating that it names an applicable local profile
    location. Falls back to ``task.assignee`` only when the run has no admission marker yet."""
    try:
        marker = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND run_id=? "
            "AND kind='owner_admitted' ORDER BY id DESC LIMIT 1",
            (task_id, run_id),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if _is_missing_table_error(exc):
            raise _BoardMissingError(str(exc)) from exc
        raise _BoardUnavailableError(str(exc)) from exc
    except sqlite3.Error as exc:
        raise _BoardUnavailableError(str(exc)) from exc
    if marker is not None:
        try:
            payload = json.loads(marker[0])
        except (ValueError, TypeError):
            return None
        if isinstance(payload, dict) and isinstance(payload.get("db"), str) and payload["db"]:
            return _local_owner_home_from_db(payload["db"])
        return None
    assignee = getattr(task, "assignee", None)
    if isinstance(assignee, str) and assignee.strip():
        from hermes_cli.profiles import resolve_profile_env
        try:
            return Path(resolve_profile_env(assignee.strip()))
        except (ValueError, OSError):
            return None
    return None


async def _send(task_id: str, board: str, run_id: int, verb: str, text: str,
                *, profile_home: Path | None = None) -> tuple[int, dict]:
    from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError, connect_gateway
    from websockets.exceptions import InvalidStatus
    # The gateway home below belongs to the recipient. The terminal bridges the
    # caller's session variables per command, including on multiplexed gateways.
    origin = {}
    session = os.environ.get("HERMES_SESSION_ID", "").strip()
    if verb == "steer" and session:
        from hermes_cli.profiles import current_profile_name
        profile = os.environ.get("HERMES_SESSION_PROFILE", "").strip() or current_profile_name("worker")
        origin["steer_sender"] = {"profile": profile, "session": session}
    endpoint = None
    if profile_home is not None:
        from hermes_cli.gateway_runtime import (
            attachable,
            discover_gateway_endpoint,
            gateway_profile_home,
            run_elsewhere_verdict,
        )
        refused = run_elsewhere_verdict(profile_home)
        if refused is not None:
            detail = f" ({refused.detail})" if refused.detail else ""
            return 4, {"status": "unreachable",
                       "reason": f"Gateway {refused.state}: {refused.reason_code or 'not_ready'}{detail}"}
        home = gateway_profile_home(profile_home)
        found_owner = await asyncio.to_thread(discover_gateway_endpoint, home)
        if found_owner.state in ("absent", "stale"):
            return 3, {"status": "refused", "stage": "discovery", "reason": "not_found"}
        if not attachable(found_owner):
            detail = f" ({found_owner.detail})" if found_owner.detail else ""
            return 4, {"status": "unreachable",
                       "reason": f"Gateway {found_owner.state}: {found_owner.reason_code or 'not_ready'}{detail}"}
        endpoint = found_owner.endpoint
        profile_home = home
    try:
        conn_ctx = (connect_gateway(endpoint=endpoint, profile_home=profile_home)
                    if profile_home is not None else connect_gateway())
        async with conn_ctx as client:
            try:
                found = await client.rpc("session.kanban_run", board=board, task_id=task_id, run_id=run_id)
            except GatewayRPCError as exc:
                return 3, {"status": "refused", "stage": "discovery", "reason": str(exc)}
            where = {"run_id": run_id, "session_id": found["session_id"],
                     "execution_generation": found["execution_generation"]}
            try:
                reply = await client.rpc(f"session.{verb}", session_id=found["session_id"],
                                         execution_generation=found["execution_generation"], text=text, **origin)
            except GatewayRPCError as exc:
                if _ambiguous(str(exc)):
                    # The owner kept the text and could not say whether the turn took it: a resend is a
                    # harmless duplicate, a refusal verdict would stop callers from sending it.
                    return 4, {"status": "ambiguous", "reason": str(exc), "stage": verb, **where,
                               "note": "ambiguous; text retained; resend allowed"}
                return 3, {"status": "refused", "stage": verb, "reason": str(exc), **where}
    except InvalidStatus as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403):
            return 3, {"status": "refused", "stage": "discovery", "reason": f"gateway_http_{status_code}"}
        return 4, {"status": "unreachable", "reason": f"Gateway rejected WebSocket upgrade (HTTP {status_code or 'error'})"}
    except GatewayClientError as exc:
        return 4, {"status": "unreachable", "reason": str(exc)}
    if reply.get("kept") and reply.get("delivered") is False:
        # The turn could not take it, so the owner kept it on the card's task for the next attempt: durable,
        # not delivered. The owner's own status for that is ``rejected``; the verdict is about retention.
        return 0, {"status": "kept", "note": "kept on card, not delivered", **where, "result": reply}
    status = reply.get("status", "kept" if reply.get("kept") else "delivered")
    return (3 if status == "rejected" else 0), {"status": status, **where, "result": reply}


def cmd_redirect(args: argparse.Namespace) -> int:
    from hermes_cli import kanban_db as kb
    text = " ".join(args.text).strip()
    if not text:
        _print({"status": "refused", "reason": "empty correction"})
        return 3
    board = kb.get_current_board()
    run_id = args.run
    db_path = kb.kanban_db_path()
    if not db_path.is_file():
        _print({"status": "refused", "stage": "discovery", "reason": "not_found"})
        return 3
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError as exc:
        if _is_missing_db_file_error(exc, db_path):
            _print({"status": "refused", "stage": "discovery", "reason": "not_found"})
            return 3
        _print({"status": "unreachable", "stage": "discovery", "reason": f"kanban_board_unavailable: {exc}"})
        return 4
    except (sqlite3.Error, OSError) as exc:
        _print({"status": "unreachable", "stage": "discovery", "reason": f"kanban_board_unavailable: {exc}"})
        return 4
    try:
        conn.row_factory = sqlite3.Row
        conn.text_factory = kb._lossy_text
        try:
            task = kb.get_task(conn, args.task_id)
        except sqlite3.OperationalError as exc:
            if _is_missing_table_error(exc):
                _print({"status": "refused", "stage": "discovery", "reason": "not_found"})
                return 3
            _print({"status": "unreachable", "stage": "discovery", "reason": f"kanban_board_unavailable: {exc}"})
            return 4
        except sqlite3.Error as exc:
            _print({"status": "unreachable", "stage": "discovery", "reason": f"kanban_board_unavailable: {exc}"})
            return 4
        if run_id is None:
            if task is None or task.status != "running" or task.current_run_id is None:
                _print({"status": "refused", "reason": "stale_kanban_claim", "task_id": args.task_id})
                return 3
            run_id = task.current_run_id
        try:
            owner_home = _resolve_owner_home(conn, task, args.task_id, run_id)
        except _BoardMissingError:
            _print({"status": "refused", "stage": "discovery", "reason": "not_found"})
            return 3
        except _BoardUnavailableError as exc:
            _print({"status": "unreachable", "stage": "discovery", "reason": f"kanban_board_unavailable: {exc}"})
            return 4
    finally:
        conn.close()
    if owner_home is None:
        _print({"status": "refused", "stage": "discovery", "reason": "not_found"})
        return 3
    code, payload = asyncio.run(_send(args.task_id, board, run_id, args.kanban_action, text,
                                      profile_home=owner_home))
    _print(payload)
    return code
