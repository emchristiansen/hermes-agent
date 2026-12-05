#!/usr/bin/env python3
"""Vault-backed model-blind browser autofill tools.

One model-facing tool, ``browser_vault``, deferred behind tool_search (only its catalog line is
paid per request) and available wherever a browser is. Its actions:

- ``list``  → handles + metadata (for logins this includes the
  identifier — it is NOT a secret; ``fill`` types it with the password). Passwords are
  never returned.
- ``fill``  → server-side fill of the CURRENT page from a vault
  handle: the password field for logins, card fields for payment items (after
  the user confirms), address fields for address items. The secret is
  resolved locally, the page origin must EXACTLY match the item's bound
  origin (pre-checked AND re-asserted synchronously inside the fill script),
  the field is chosen by the ported login-control classifier, injection runs
  exclusively over the supervisor CDP WebSocket (never argv), in an isolated world created for the command — or, for a plugin browser with no CDP
  endpoint, through its registered ``BrowserPageBackend`` (Camofox's REST evaluate) — and the tool
  result reports only ``{filled_fields, kind, origin, success}`` (a login also says whether its
  identifier was filled, ``identifier_filled``) — the
  password never appears in tool results, logs, or the session DB, and its
  exact bytes are registered with the browser-result redaction boundary so
  no later browser tool call can echo them back to the model.
- ``enter_code`` → a one-time code for the current page: minted from a saved
  login's authenticator key (same origin binding as ``fill``, checked before
  the code is generated) or typed by the user into their surface's prompt.

Ported design from Merit-Systems/OpenInstinct (MIT): opaque-handle vault
autofill (kernel-login-autofill.ts / fill_from_vault.ts).
"""

from __future__ import annotations

import json
import re
import secrets
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

from tools.browser_vault_context import plugin_errors_as_refusal, saved_origins, snapshot_refusal, write_backend_code

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------

def _check_vault_available() -> bool:
    """Schema-gate: the vault rides with the browser. An empty vault still needs save_login so the
    agent can offer to remember a login the first time it meets a form; hiding the tool until an item
    exists meant nobody ever discovered the feature. Deferral keeps that presence nearly free."""
    from agent.browser_page_registry import list_providers
    from tools.browser_session_cdp import get_cdp_override_raw
    from tools.browser_use_cli import browser_exec_available
    return bool(browser_exec_available() or get_cdp_override_raw() or list_providers())


# ---------------------------------------------------------------------------
# JS evaluation plumbing (server-side; results never carry secret values)
# ---------------------------------------------------------------------------

# Set by ``supervisor_only()``: every page access goes through the task's registered supervisor and
# nothing else, never a session attached on demand, a plugin page backend or the preview page.
_SUPERVISOR_ONLY: ContextVar[bool] = ContextVar("vault_supervisor_only", default=False)


@contextmanager
def supervisor_only() -> Iterator[None]:
    """Confine vault page access to the registered supervisor (``hermes vault fill``): no session attached on
    demand, no plugin page backend, no preview page. A missing or failing supervisor is a refusal."""
    token = _SUPERVISOR_ONLY.set(True)
    try:
        yield
    finally:
        _SUPERVISOR_ONLY.reset(token)


# A secret-bearing script runs inside this wrapper on a page backend, so a page exception is answered
# in-page and its message (which may quote the script) never reaches the backend's error path or logs.
_PAGE_FILL_FAILED = {"hermes_vault_eval_failed": True}
# Null-prototype like every vault verdict (see ``agent.vault_login_classifier._ORIGIN_GUARD_JS``).
_PAGE_FILL_FAILED_JS = "{ __proto__: null, hermes_vault_eval_failed: true }"

# Read-back pacing. A framework commits on its own schedule, so one read is a guess: 500 ms (~30
# frames) is where a real commit has happened or is not coming. Polling beats a single sleep because a
# mask or a late revert can write the value twice.
# The read-back is a sample, so a revert shorter than the gap between two samples is not seen. 10 ms
# is under one frame; on a remote browser the CDP round trip is the real gap. A watcher inside the page
# would not close it: an input listener never fires on a programmatic revert, MutationObserver does not
# see the value property, a value-setter hook fights React's own tracker on that property, and a script
# that waits needs a backend that awaits promises (a plugin page backend's evaluate does not promise
# to) and a page whose timers run (a background tab's run about once a second). So every vault script
# answers synchronously, and the supervisor runs them without ``awaitPromise``: an awaited result is
# resolved through the page's own ``then``, which a page can define on ``Object.prototype``.
_FILL_VERIFY_INTERVAL_S = 0.01
_FILL_VERIFY_CEILING_S = 0.5
# A value counts as kept only once every field has read back right for this long without a miss:
# a framework can show the value for a frame and revert it on its next commit.
_FILL_VERIFY_STABLE_S = 0.2

@dataclass(frozen=True)
class _Pin:
    """The page channel a running vault operation checked its origin on: the plugin page backend
    (``page``), or the CDP supervisor (``page`` None) on page session ``session``."""

    page: Any
    session: Optional[str]


# The channel the running fill or enter_code validated. Every script of it goes there: the
# inspection, the write, each focus check, the read-back that carries the expected values, and the
# cleanup. The supervisor refuses a session it has moved off (focus_page, a reconnect), and
# ``_eval_channel`` refuses once ``_page_backend`` names another channel, so no script runs on a page
# the operation never inspected. None = no operation is running.
_fill_pin: ContextVar[Optional[_Pin]] = ContextVar("vault_fill_pin", default=None)

_MOVED = {"success": False, "error_type": "supervisor_required",
          "error": "The browser moved to another tab or is reconnecting since the page origin was checked. "
                   "Nothing was written; retry in a moment."}
# The same move refused at a keystroke: by then the JS write (the password) and any earlier keys are on
# the page the origin check passed, so only what is left is withheld.
_MOVED_WHILE_TYPING = ("The browser moved to another tab or is reconnecting since the page origin was checked. "
                       "Nothing further was typed; retry in a moment.")

# Per-key pacing for a masked field. A mask processes keystrokes as they arrive, so a value typed
# one character at a time (60 ms apart, roughly a fast human) survives where a bulk insert loses
# characters. Only used after a bulk insert read back as a mismatch.
_TYPE_PER_KEY_DELAY_S = 0.06


def _page_backend(task_id: str):
    """The page this operation runs on when it is not the task's CDP session: the Desktop in-app browser
    page pinned for a ``target='preview'`` operation, else the plugin browser holding this task's live page
    (e.g. Camofox), else None. Always None under ``supervisor_only()``."""
    if _SUPERVISOR_ONLY.get():
        return None
    from agent.browser_page_registry import backend_for_task
    from tools.browser_vault_preview import active_page
    return active_page() or backend_for_task(task_id)


def _page_eval(backend: Any, task_id: str, expression: str, *, secret: bool) -> dict[str, Any]:
    """Evaluate on a plugin page backend. On the secret path every failure gets fixed text."""
    if secret:
        expression = ("(() => { try { return (" + expression + "); } catch (_) { return "
                      + _PAGE_FILL_FAILED_JS + "; } })()")
    try:
        result = backend.evaluate(task_id, expression, secret=secret)
    except Exception as exc:  # health: allow BLE001 -- plugin failure becomes a typed refusal
        detail = "" if secret else f": {str(exc)[:200]}"
        return {"success": False, "error_type": "eval_failed",
                "error": f"The {backend.name} browser could not run the vault script{detail}"}
    if secret and _parse_json_result(result) == _PAGE_FILL_FAILED:
        # The script ran and threw on the page: it returned, so it cannot complete later.
        return {"success": False, "error_type": "eval_failed", "threw_in_page": True,
                "error": f"The {backend.name} browser could not run the vault script"}
    return {"success": True, "result": result}


@dataclass(frozen=True)
class _CheckedPage:
    """A page origin and the channel it was checked on: the plugin page backend (``page``), or the
    CDP page session (``session``). ``session`` is None when there is no session to check: a plugin
    page backend owns its page, and without a supervisor there is no CDP."""

    origin: str
    session: Optional[str] = None
    page: Any = None


def _holds_checked_session(task_id: str, checked: Optional[str]) -> bool:
    """True when the CDP side still holds ``checked``: the supervisor is on that session, or there is
    neither a supervisor nor a checked session (nothing to move)."""
    supervisor = _ensure_supervisor(task_id)
    if supervisor is None:
        return checked is None
    return checked is not None and supervisor.current_page_session() == checked


class _InspectionStamps:
    """What the stamp cleanup of one operation needs to know, and what it found."""

    page_blocked = False  # the page did not answer: the cleanup is still sent, with a short wait
    new_document = False  # the cleanup found the isolated world gone: a new document, none of our stamps


@contextmanager
def _stamps_removed(task_id: str, nonce: str,
                    stamps: Optional[_InspectionStamps] = None) -> Iterator[_InspectionStamps]:
    """Remove the stamps of the inspection ``nonce`` (and retire its node registry) on every exit of the
    operation that made them.

    Each operation stamps under its own attribute name, so nothing else ever removes them, and a
    stamp left behind lets a later read address the control the vault targeted. Runs inside the
    pinned block, on the channel the operation checked, and in the command's isolated world (where
    the inspection's registry lives); a failed or refused removal leaves the result as is. After a
    channel move the removal is refused by design (sending it to the new channel would act on a page
    the operation never inspected), so the old page keeps its stamps. On a page known to be blocked
    (``stamps.page_blocked``) it waits only ``_PAGE_CLOCK_WAIT_S``; when the isolated world is gone
    (``stamps.new_document``) the page moved to a new document that carries none of the stamps.
    It still runs while a human holds the Bot Desktop screen (see ``_fenced_page_op``).
    """
    from agent.vault_login_classifier import build_unstamp_js
    stamps = stamps if stamps is not None else _InspectionStamps()
    try:
        yield stamps
    finally:
        res = _eval_js(task_id, build_unstamp_js(nonce), timeout=_PAGE_CLOCK_WAIT_S if stamps.page_blocked else None)
        stamps.new_document = _world_gone(res)


_NEW_DOCUMENT_NOTE = ("The page had moved to a new document, which carries none of this inspection's stamps; "
                      "nothing remained to remove.")


def _noting_new_document(raw: str, stamps: _InspectionStamps) -> str:
    """``raw`` (a tool result) with the stamp cleanup's new-document note when it found the world gone."""
    if not stamps.new_document:
        return raw
    out = _parse_json_result(raw)
    if not isinstance(out, dict):
        return raw
    out["stamps"] = _NEW_DOCUMENT_NOTE
    return json.dumps(out)


@contextmanager
def _pinned_page_session(task_id: str, checked: _CheckedPage) -> Iterator[Optional[dict[str, Any]]]:
    """Pin every eval inside this block to the channel the origin check ran on.

    The pin is that plugin page or CDP session, not the one current when the block is entered: a
    reconnect or a ``focus_page`` in between (a payment prompt can last minutes) moves the
    supervisor to a tab the origin check never looked at, and a plugin page that closed or opened
    moves the operation between the plugin and CDP. ``_eval_channel`` holds every script inside the
    block to the same channel, because ``enter_code`` waits for the user while inside it.
    Yields the refusal to return when the channel is no longer the checked one (the supervisor moved,
    is reconnecting or is gone, a plugin page came or went), or when there was a supervisor but no
    session to check.
    """
    page = _page_backend(task_id)
    moved = page is not checked.page or (page is None and not _holds_checked_session(task_id, checked.session))
    token = _fill_pin.set(_Pin(checked.page, checked.session))
    try:
        yield dict(_MOVED) if moved else None
    finally:
        _fill_pin.reset(token)


def _eval_channel(task_id: str) -> tuple[Any, Optional[str], Optional[dict[str, Any]]]:
    """``(page backend or None for CDP, CDP session to pin, refusal)`` for the next script. Inside a
    pinned block the channel is the checked one; a channel that changed since is refused, so a
    script is never re-routed between the plugin page and the supervisor mid-operation."""
    page = _page_backend(task_id)
    pin = _fill_pin.get()
    if pin is None:
        return page, None, None
    if page is not pin.page:
        return None, None, dict(_MOVED)
    if page is None and pin.session is None and _ensure_supervisor(task_id) is not None:
        # Checked with no CDP session (no supervisor then, or one mid-reconnect): a script sent with no
        # session would run on whatever tab a supervisor attached since holds.
        return None, None, dict(_MOVED)
    return page, pin.session, None


def _eval_js(task_id: str, expression: str, *, timeout: Optional[float] = None) -> dict[str, Any]:
    """Evaluate NON-SECRET JS on the current page (inspection, origin reads): on the plugin browser
    holding the task's page, else over the task's CDP supervisor (``timeout``: its reply wait, default
    the supervisor's), in the command's isolated world when one is set. Without either the call reports it."""
    page, session, refusal = _eval_channel(task_id)
    if refusal is not None:
        return refusal
    if page is not None:
        return _page_eval(page, task_id, expression, secret=False)
    supervisor = _ensure_supervisor(task_id)
    if supervisor is None:
        return {"success": False, "error": "no supervised browser session for this task; open the page with "
                                           "browser_exec first"}
    sup = supervisor.evaluate_runtime(expression, session_id=session, await_promise=False,
                                      **({"timeout": timeout} if timeout is not None else {}), **_world_kwargs())
    if sup.get("ok"):
        return {"success": True, "result": sup.get("result")}
    return {"success": False, "error": str(sup.get("error") or "evaluate failed"), **_markers(sup)}


def _markers(sup: dict[str, Any]) -> dict[str, Any]:
    """The supervisor's typed markers: ``timed_out`` (no reply in time), ``sent: False`` (the command never
    reached the browser), ``protocol_error`` (the CDP error object's code and message) and ``addressed``
    (how an isolated-world evaluation was addressed)."""
    return {**({"timed_out": True} if sup.get("timed_out") is True else {}),
            **({"sent": False} if sup.get("sent") is False else {}),
            **({"protocol_error": sup["protocol_error"]} if isinstance(sup.get("protocol_error"), dict) else {}),
            **({"addressed": sup["addressed"]} if isinstance(sup.get("addressed"), str) else {})}


# The isolated world (tools.browser_supervisor_worlds) every page script of the current vault command runs in,
# when the command runs over a CDP supervisor: inspection, page-clock reads, the fill script, focus checks,
# the read-back and stamp cleanup. Trusted typing (``Input.insertText``) is not a script and goes to focus.
_WORLD: ContextVar[Optional[dict[str, Any]]] = ContextVar("vault_world", default=None)


def _world_kwargs() -> dict[str, Any]:
    world = _WORLD.get()
    return {"world": world} if world is not None else {}


@contextmanager
def _page_world(task_id: str, nonce: str, *, nothing: str) -> Iterator[Optional[dict[str, Any]]]:
    """Run the block's page scripts in a new isolated world on the task's page (one per command, named after
    the inspection ``nonce`` and never reused), yielding None, or yield the refusal when the world cannot be
    created. Inside a pinned block the world is created on the pinned page session only. Page code cannot
    replace that world's built-ins (clock, value accessors, JSON) and cannot see its globals (the inspection
    registry). A plugin page backend has no isolated world: the block runs in the page's own world there (a
    documented limit). ``nothing``: what the refusal says was not done."""
    from tools.browser_supervisor_worlds import VAULT_WORLD_PREFIX

    create = None if _page_backend(task_id) is not None else getattr(_ensure_supervisor(task_id),
                                                                    "create_isolated_world", None)
    if not callable(create):
        yield None
        return
    made = create(VAULT_WORLD_PREFIX + nonce, timeout=_PAGE_CLOCK_WAIT_S)
    made = made if isinstance(made, dict) else {}
    world = made.get("world") if made.get("ok") else None
    pin = _fill_pin.get()
    if isinstance(world, dict) and pin is not None and pin.session and world.get("session_id") != pin.session:
        # Created on another page session than the one the origin check ran on (a focus_page or a
        # reconnect in between): no script of this command may run there.
        yield dict(_MOVED)
        return
    if not isinstance(world, dict) or not world.get("unique_id"):
        if made.get("timed_out") is True:
            yield {"success": False, "error_type": "page_unresponsive",
                   "error": (f"Refused: the page did not answer the creation of the vault's isolated script world "
                             f"within {_PAGE_CLOCK_WAIT_S:g} s ({_dialog_note(task_id)}); {nothing}.")}
        else:
            reason = ("the browser did not report the world's unique context id" if made.get("no_unique_id") is True
                      or (isinstance(world, dict) and not world.get("unique_id")) else "the browser refused it")
            yield {"success": False, "error_type": "world_unavailable",
                   "error": f"Refused: the vault's isolated script world could not be created on the tab ({reason}); {nothing}."}
        return
    token = _WORLD.set(world)
    try:
        yield None
    finally:
        _WORLD.reset(token)


def _ensure_supervisor(task_id: str):
    """The supervisor for ``task_id`` (browser_exec attaches one on every call), attaching one on demand to
    the task's session CDP endpoint when none is running. None when no endpoint is known; a fill then
    refuses rather than touching argv. Under ``supervisor_only()`` only the registered one, never an attach."""
    from tools.browser_supervisor import SUPERVISOR_REGISTRY

    supervisor = SUPERVISOR_REGISTRY.get(task_id)
    if supervisor is not None or _SUPERVISOR_ONLY.get():
        return supervisor
    from tools.browser_session import session_for_task
    from tools.browser_session_cdp import get_dialog_policy_config, resolve_cdp_override

    cdp_url = str(session_for_task(task_id).get("cdp_url") or "")
    if not cdp_url:
        return None
    policy, timeout_s = get_dialog_policy_config()
    try:
        return SUPERVISOR_REGISTRY.get_or_start(task_id=task_id, cdp_url=resolve_cdp_override(cdp_url),
                                                dialog_policy=policy, dialog_timeout_s=timeout_s)
    except Exception as exc:  # health: allow BLE001 -- a failed attach is reported as supervisor_required
        logger.debug("vault fill: supervisor attach to the task's session failed (%s)", exc)
        return None


def _eval_js_secret(task_id: str, expression: str) -> dict[str, Any]:
    """Evaluate a SECRET-BEARING JS expression. Supervisor CDP-WS only.

    Fails closed: there is deliberately NO subprocess path, because that would
    place the expression — and therefore the credential bytes — in argv,
    visible to any process listing. When no supervisor session is available
    the caller gets a typed refusal (``error_type='supervisor_required'``) and
    nothing is written. A plugin browser holding the task's page (no CDP endpoint) carries the
    expression over its own transport instead; see ``agent.browser_page_backend``.
    Inside a pinned block the script goes only to the checked channel (``_eval_channel``), and in the
    command's isolated world when one is set. A refusal before the script was sent carries ``sent: False``.
    """
    page, session, refusal = _eval_channel(task_id)
    if refusal is not None:
        return {**refusal, "sent": False}
    supervisor = None
    if page is None:
        try:
            supervisor = _ensure_supervisor(task_id)
        except Exception as exc:
            logger.debug("vault fill: supervisor unavailable (%s)", exc)

    if page is None and supervisor is None:
        return {
            "success": False,
            "sent": False,
            "error_type": "supervisor_required",
            "error": (
                "Vault fill requires the supervised browser session (direct "
                "CDP WebSocket), and this task has none. Open the page with "
                "browser_exec and retry."
            ),
        }

    taken = _human_lease_refusal(task_id)
    if taken is not None:
        return {**taken, "sent": False}

    if page is not None:
        return _page_eval(page, task_id, expression, secret=True)
    try:
        sup = supervisor.evaluate_runtime(expression, session_id=session, await_promise=False, **_world_kwargs())
    except Exception as exc:  # health: allow BLE001 -- its text can quote the expression, i.e. the secret
        logger.debug("vault fill: secret-bearing evaluate raised %s", type(exc).__name__)
        return {"success": False, "error_type": "eval_failed",
                "error": "The browser could not run the vault script."}
    if sup.get("ok"):
        return {"success": True, "result": sup.get("result"), "document": sup.get("document")}
    return {
        "success": False,
        "error_type": "supervisor_required"
        if "supervisor" in str(sup.get("error") or "").lower() or sup.get("code") == "session_changed"
        else "eval_failed",
        "error": str(sup.get("error") or "eval failed"),
        **_markers(sup),
    }


def _human_lease_refusal(task_id: str) -> Optional[dict[str, Any]]:
    """The refusal for a write while a human holds the Bot Desktop screen, else None.

    Re-admit at every WRITE: the handler-level fence (_fenced_page_op) admitted before a possibly
    human-length prompt (enter_code waits for the user's code) or a run of focus checks; a takeover
    since must refuse before the credential lands in a page the human is now typing into. The outer
    epoch check only discards the result, and a fill is a side effect, not a result.
    """
    from tools.browser_vault_preview import active_page
    if (active_page() is not None and not _SUPERVISOR_ONLY.get()) or not _bot_desktop_browser_session(task_id):
        return None
    from tools.bot_desktop import lease as _bd_lease
    try:
        _bd_lease.assert_agent_may_act()
    except _bd_lease.HumanHasControl as exc:
        return {"success": False, "error_type": "human_has_control", "error": str(exc)}
    return None


# The wait for the non-secret page-clock read sent just before a fill script. A page that cannot answer this
# quickly is blocked (a dialog, a debugger pause, a print dialog, a long-running script): the secret is never
# sent. Stamp cleanup on a page known to be blocked waits this long too.
_PAGE_CLOCK_WAIT_S = 2.0


def _open_dialog(task_id: str) -> Optional[dict[str, Any]]:
    """The native dialog the task's CDP supervisor recorded open on its page (``{"type", "opened_at"}``), or
    None. Passive: the record comes from Page.javascriptDialogOpening/Closed and nothing acts on the dialog."""
    if _page_backend(task_id) is not None:
        return None
    from tools.browser_supervisor import SUPERVISOR_REGISTRY

    probe = getattr(SUPERVISOR_REGISTRY.get(task_id), "open_dialog", None)
    found = probe() if callable(probe) else None
    return found if isinstance(found, dict) else None


def _dialog_words(dialog: dict[str, Any]) -> str:
    kind = str(dialog.get("type") or "").strip()
    return f"a JavaScript {kind} dialog" if kind else "a JavaScript dialog"


def _dialog_note(task_id: str) -> str:
    dialog = _open_dialog(task_id)
    if dialog is None:
        return "no dialog was recorded open on the tab"
    return f"{_dialog_words(dialog)} is open on the tab"


def _dialog_refusal(task_id: str, nothing: str) -> Optional[dict[str, Any]]:
    """The plain refusal for a dialog recorded open on the tab (passive record), else None."""
    dialog = _open_dialog(task_id)
    if dialog is None:
        return None
    return {"success": False, "error_type": "dialog_open",
            "error": f"Refused: {_dialog_words(dialog)} is open on the tab; {nothing}. Ask the user to close it, then retry."}


# What _page_clock returns when the command's isolated world is gone (the page moved to a new document).
_WORLD_GONE: dict[str, float] = {}


def _world_gone(result: dict[str, Any]) -> bool:
    """The command's isolated world no longer exists: a typed match on the CDP protocol error of an evaluation
    addressed by uniqueContextId (tools.browser_supervisor_worlds.world_gone), never on error text."""
    from tools.browser_supervisor_worlds import world_gone

    return _WORLD.get() is not None and isinstance(result, dict) and world_gone(result)


def _page_clock(task_id: str) -> Optional[dict[str, float]]:
    """The page's ``performance.timeOrigin`` and ``performance.now()``, read with a short wait (non-secret),
    or None when the page does not answer in time or answers something else, or ``_WORLD_GONE``."""
    import math

    from agent.vault_login_classifier import PAGE_CLOCK_JS

    res = _eval_js(task_id, PAGE_CLOCK_JS, timeout=_PAGE_CLOCK_WAIT_S)
    if _world_gone(res):  # FC-2: the page answered; the isolated world is gone (a new document)
        return _WORLD_GONE
    clock = _parse_json_result(res.get("result")) if res.get("success") else None
    if not isinstance(clock, dict):
        return None
    values = (clock.get("timeOrigin"), clock.get("now"))
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        return None
    return {"timeOrigin": float(values[0]), "now": float(values[1])}


def _moved_since_check(task_id: str) -> Optional[dict[str, Any]]:
    """``_MOVED`` when, inside a pinned block, the channel is no longer the one the origin check ran on (a
    plugin page came or went, or the supervisor left the checked CDP session), else None."""
    pin = _fill_pin.get()
    if pin is None:
        return None
    _, _, moved = _eval_channel(task_id)
    if moved is None and pin.page is None and not _holds_checked_session(task_id, pin.session):
        moved = dict(_MOVED)
    return moved


def _send_gate(task_id: str, *, nothing: str = "the value was not sent; nothing was written"
               ) -> tuple[Optional[dict[str, float]], Optional[dict[str, Any]]]:
    """``(anchor, None)`` when the page is free now, else ``(None, refusal)``: a dialog recorded open on the
    tab, or a page that does not answer a clock read within _PAGE_CLOCK_WAIT_S. Checked before inspection and
    again just before a secret-bearing fill script is sent, whose budget the anchor starts
    (agent.vault_login_classifier.FILL_PAGE_BUDGET_S). ``nothing``: what the refusal says was not done."""
    dialog = _dialog_refusal(task_id, nothing)
    if dialog is not None:
        return None, dialog
    anchor = _page_clock(task_id)
    if anchor is _WORLD_GONE:
        return None, {"success": False, "error_type": "page_navigated",
                      "error": ("Refused: the page moved to a new document (the vault's isolated world for the "
                                f"inspected page is gone); {nothing}. Inspect the new page again.")}
    if anchor is None:
        moved = _moved_since_check(task_id)
        if moved is not None:  # the clock read was refused because the channel moved: name that cause
            return None, moved
        return None, {"success": False, "error_type": "page_unresponsive",
                      "error": (f"Refused: the page did not answer within {_PAGE_CLOCK_WAIT_S:g} s "
                                f"({_dialog_note(task_id)}; a dialog, a debugger pause, a print dialog or a "
                                f"long-running script can block it); {nothing}.")}
    return anchor, None


def _not_sent(result: dict[str, Any]) -> bool:
    """The secret-bearing script never reached the page: a refusal before sending (``sent: False``), a moved
    channel or a human takeover (both refused before the script is sent)."""
    return result.get("sent") is False or result.get("error_type") in ("supervisor_required", "human_has_control")


def _sent_failure(task_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """The result for a secret-bearing script that was sent and gave no report: a script that threw on a
    plugin page (its wrapper answered) keeps ``eval_failed`` and says what is not known; anything else
    is :func:`_after_send`."""
    if result.get("threw_in_page") is True:
        return {"success": False, "error_type": "eval_failed", "filled_fields": 0,
                "error": (f"{result.get('error') or 'The browser could not run the vault script'}. The script failed "
                          "on the page; whether it wrote anything before it failed is not established: check the "
                          "tab before doing anything else.")}
    return _after_send(task_id, result)


def _after_send(task_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """The result when the fill script was sent and no report came back (FB-2). Only a lost isolated world (the
    CDP protocol error -32000 "Cannot find context with specified id" or -32602 "uniqueContextId not found" for
    an evaluation addressed by uniqueContextId, matched on the error object: the page moved to a new document
    before the script started) means nothing was written. Every other failure after sending (no reply in time,
    the connection closing, an exception, the document going away while the script ran) leaves the field's
    state not established: the script may still complete, or may have written before it stopped. Page text is
    never repeated."""
    from agent.vault_login_classifier import FILL_PAGE_BUDGET_S
    from tools.browser_supervisor import EVAL_REPLY_WAIT_S

    error = str(result.get("error") or "")
    if _world_gone(result):
        return {"success": False, "error_type": "page_navigated", "filled_fields": 0,
                "error": ("Refused: the page moved to a new document before the fill script started (the vault's "
                          "isolated world for the old document is gone), so the script never ran. Nothing was "
                          "written, and the new document carries none of this inspection's stamps.")}
    logger.debug("vault fill: no report from the fill script after it was sent (%s)", type(result.get("error")).__name__)
    if _timed_out(result):
        kind, cause = "fill_timeout", f"the page did not answer the fill script within {EVAL_REPLY_WAIT_S:g} s"
    else:
        kind, cause = "fill_unconfirmed", _SEND_FAILURES.get(next((k for k in _SEND_FAILURES if k in error), ""),
                                                            "the fill script failed after it was sent")
    return {"success": False, "error_type": kind, "may_complete_later": True, "filled_fields": 0,
            "error": (f"{cause[0].upper()}{cause[1:]}; {_dialog_note(task_id)}. The script may still complete on "
                      "this tab, or may have written before it stopped, so what the field holds is not "
                      "established: check the tab before doing anything else. (The script refuses to write "
                      f"once {FILL_PAGE_BUDGET_S:g} s have passed on the page clock since the page last answered; "
                      "that covers a dialog closed later, not a paused debugger.)")}


# Our own failure texts (never page text) for a fill script that was sent and gave no report.
_SEND_FAILURES = {
    "CDP connection closed before reply": "the connection to the browser closed before the fill script reported",
    "Inspected target navigated or closed": "the tab navigated or closed while the fill script was running",
    "Execution was terminated": "the fill script's execution was terminated before it reported",
    "Execution context was destroyed": "the page's document went away while the fill script was running",
}


def _timed_out(result: dict[str, Any]) -> bool:
    """The page did not answer in time (the supervisor's typed ``timed_out`` marker, not error text)."""
    return not result.get("success") and result.get("timed_out") is True


def _parse_json_result(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return raw
    return raw


def _current_page_origin(task_id: str) -> Optional[str]:
    res = _eval_js(task_id, "window.location.href")
    if not res.get("success"):
        return None
    href = str(res.get("result") or "").strip().strip('"').strip("'")
    if not href or href == "about:blank":
        return None
    try:
        from agent.vault_store import normalize_origin

        return normalize_origin(href)
    except Exception:
        return None


def _deep_probe(selector: str) -> str:
    """A JS expression truthy when ``selector`` matches in the document or any open shadow root (the
    inspection and fill scripts reach shadow-root forms, so tab selection must too)."""
    return ("((s) => { const w = (r) => r.querySelector(s) || Array.from(r.querySelectorAll('*'))"
            ".some((e) => e.shadowRoot && w(e.shadowRoot)); return !!w(document); })(" + json.dumps(selector) + ")")


# Per kind: a JS probe that is truthy on a tab holding the form this kind fills.
_TAB_PROBES = {
    "login": _deep_probe("input[type=password]"),
    "payment": _deep_probe("input[autocomplete^=cc-], [name*=card i], [placeholder*=card i], [name*=cvc i], [name*=cvv i]"),
    "address": _deep_probe("input[autocomplete^=address-], [autocomplete=postal-code], [name*=address i], [name*=zip i], [name*=postal i]"),
}
# Input.insertText types into whatever holds focus, and a frame on the page (another origin, its own
# process) can take focus between the focus check and the keystroke. Such a page gets the JS write,
# which addresses the stamped control itself; the focus check refuses a frame that appears later.
_FRAME_PROBE = _deep_probe("iframe, frame, object, embed")


def _focus_bound_origin(task_id: str, origin: str, kind: str) -> Optional[_CheckedPage]:
    """Point the supervisor's page session at the open tab on ``origin`` that holds a ``kind`` form
    (browser_exec sessions open their own tabs, so the tab the supervisor attached to first is rarely the
    login page). Returns the origin (its URL for ``origin=""``) and the session ``focus_page`` attached
    when a tab was focused, else None (caller falls back to the current page).
    A plugin page backend's current page IS the tab the agent drove, so there is nothing to focus."""
    if _page_backend(task_id) is not None:
        return None
    try:
        supervisor = _ensure_supervisor(task_id)
    except Exception:
        supervisor = None
    if supervisor is None:
        return None
    focused = supervisor.focus_page(origin, accept=_TAB_PROBES.get(kind))
    if not focused.get("ok"):
        return None
    return _CheckedPage(origin or str(focused.get("url") or ""), focused.get("session_id"))


def _current_page_check(task_id: str) -> Optional[_CheckedPage]:
    """The current page's origin, read on the channel current now (the plugin page, or the session the
    supervisor holds) and returned with it. The read is pinned to that channel, so a reconnect or a
    plugin page coming or going during the read cannot answer for another tab."""
    page = _page_backend(task_id)
    supervisor = None if page is not None else _ensure_supervisor(task_id)
    session = supervisor.current_page_session() if supervisor is not None else None
    token = _fill_pin.set(_Pin(page, session))
    try:
        origin = _current_page_origin(task_id)
    finally:
        _fill_pin.reset(token)
    return _CheckedPage(origin, session, page) if origin else None


def _bound_page_origin(task_id: str, meta: Any, probe_kind: str) -> _CheckedPage | dict[str, Any]:
    """The origin guard every fill of a stored secret (password, one-time code, card, address) passes
    BEFORE the backend resolves any value: the checked page (origin + the session it was checked on)
    when its origin is one of the item's saved origins, else the refusal to return. Manager items may
    bind several websites; matching is exact and nothing wildcard or parent-domain is inferred. The
    caller pins the checked session and hands the origin to ``build_fill_js``, which re-asserts it
    inside the page immediately before the write (navigation between check and fill). A JavaScript dialog
    recorded open on the tab refuses first, before any origin probe."""
    blocked = _dialog_refusal(task_id, "nothing was resolved, sent or written")
    if blocked is not None:  # a blocked tab: answer plainly instead of timing out on origin probes
        return blocked
    allowed = saved_origins(meta)
    if not allowed:
        return {"success": False, "error_type": "no_origin",
                "error": f"Vault item {meta.id!r} has no bound origin; {meta.kind} items are filled only on "
                         "the site they were saved for."}
    page = next((p for p in (_focus_bound_origin(task_id, c, probe_kind) for c in allowed) if p), None)
    page = page or _current_page_check(task_id)
    if page is None:
        return {"success": False,
                "error": "Could not determine the current page origin. Navigate to the login page first."}
    if page.origin not in allowed:
        return {"success": False, "error_type": "origin_mismatch",
                "error": (f"Refused: current page origin ({page.origin}) does not match the vault item's bound "
                          f"origin(s) ({', '.join(allowed)}). Vault fills only run on the exact origin(s) the "
                          "credential was saved for.")}
    return page


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def browser_vault_list() -> str:
    """List login handles + metadata across every enabled backend. Passwords are never included.

    A locked external manager contributes no items; instead it is reported under ``locked`` so the
    agent knows to call fill (which prompts the user to unlock) or tell the user.
    """
    from agent.vault_backends import enabled_backends
    from agent.vault_backends.unlock import can_prompt_here

    items, locked, errors = [], [], []
    for backend in enabled_backends():
        if backend.needs_unlock and not backend.is_unlocked():
            locked.append({"backend": backend.name, "display_name": backend.display_name,
                           "unlock": "browser_vault action=unlock" if can_prompt_here() else "unavailable_in_this_session"})
            continue
        try:
            metas = backend.list_items()
        except Exception as exc:
            errors.append({"backend": backend.name, "error": str(exc)[:200]})
            continue
        for meta in metas:
            entry = {"handle": meta.id, "backend": backend.name, "label": meta.label, "kind": meta.kind,
                     "origin": meta.origin, "available": meta.kind == "login" or bool(meta.origin)}
            if len(meta.allowed_origins) > 1:
                entry["allowed_origins"] = list(meta.allowed_origins)
            if meta.has_otp or backend.needs_unlock:
                entry["two_factor"] = "automatic" if meta.has_otp else "automatic if the manager stores a TOTP seed, else the user is asked"
            if meta.identifier:
                entry["identifier"] = meta.identifier
                entry["identifier_type"] = meta.identifier_type
            items.append(entry)
    out: dict[str, Any] = {"success": True, "items": items}
    if not items:
        out["hint"] = ("No saved logins. On a login page, call browser_vault action=save_login to ask the user to save one. "
                       "Never type a password yourself or ask for one in chat, even if it is shown on the page.")
    if locked:
        out["locked"] = locked
    if errors:
        out["errors"] = errors
    return json.dumps(out, ensure_ascii=False)


def browser_vault_unlock(backend_name: str) -> str:
    """Ask the user (via the surface's masked prompt) to unlock an external manager for this session."""
    from agent.vault_backends import enabled_backends
    from agent.vault_backends.unlock import can_prompt_here, get_unlock_prompt_callback

    backend = next((b for b in enabled_backends() if b.name == backend_name and b.needs_unlock), None)
    if backend is None:
        return json.dumps({"success": False, "error": f"No unlockable vault backend named {backend_name!r}."})
    if backend.is_unlocked():
        return json.dumps({"success": True, "backend": backend.name, "already_unlocked": True})
    if not can_prompt_here():
        return json.dumps({"success": False, "error_type": "unlock_unavailable",
                           "error": (f"{backend.display_name} is locked and this session cannot prompt for the "
                                     "master password (headless/cron/API). Unlock it from an interactive Hermes "
                                     "session or the Desktop app first.")})
    prompt = get_unlock_prompt_callback()
    master = prompt(backend.name, backend.display_name) if prompt else ""
    if not master:
        return json.dumps({"success": False, "error_type": "unlock_cancelled",
                           "error": f"The user declined to unlock {backend.display_name}."})
    try:
        backend.unlock(master)  # type: ignore[attr-defined]
    except Exception as exc:
        return json.dumps({"success": False, "error_type": "unlock_failed", "error": str(exc)[:300]})
    finally:
        del master
    return json.dumps({"success": True, "backend": backend.name})


def browser_vault_save_login(label: str = "", task_id: Optional[str] = None) -> str:
    """Ask the user (masked prompt on their surface) for the login of the CURRENT page, store it in the local
    vault bound to that origin, and fill the login at once. The values never enter the conversation."""
    from agent.vault_backends.unlock import can_prompt_here, get_save_login_prompt_callback
    from agent.vault_store import get_vault_store

    effective_task_id = task_id or "default"
    # The supervisor's default page session is whatever tab it attached to first (on Browser Use that is
    # the daemon's blank tab); the login form lives in the tab with a password field, so focus that one.
    _focus_bound_origin(effective_task_id, "", "login")
    origin = _current_page_origin(effective_task_id)
    if not origin:
        return json.dumps({"success": False, "error": "Open the site's login page first; the login is saved for that page's origin."})
    prompt = get_save_login_prompt_callback()
    if prompt is None or not can_prompt_here():
        return json.dumps({"success": False, "error_type": "prompt_unavailable",
                           "error": (f"This session cannot ask the user for a login (headless/cron/API). Tell them to run "
                                     f"`hermes vault add` or use Desktop → Settings → Passwords & Logins for {origin}.")})
    host = origin.split("://", 1)[-1]
    site = label.strip() or host
    answer = prompt(origin, host)  # the prompt names the site by host: the user recognises URLs, not agent labels
    if not answer or not answer.get("password") or not answer.get("identifier"):
        return json.dumps({"success": False, "error_type": "save_declined",
                           "error": "The user chose not to save a login for this site. Do not ask again this turn."})
    identifier = str(answer["identifier"]).strip()
    id_type = "email" if "@" in identifier else ("phone" if _looks_like_phone(identifier) else "username")
    try:
        meta = get_vault_store().add_item("login", site, {"identifier_type": id_type, "identifier": identifier,
                                                        "password": str(answer["password"])}, origin=origin)
    except Exception as exc:
        return json.dumps({"success": False, "error_type": "save_failed", "error": str(exc)[:200]})
    finally:
        answer.clear()
    filled = json.loads(browser_vault_fill(meta.id, task_id=effective_task_id))
    return json.dumps({"success": True, "handle": meta.id, "origin": origin, "identifier": identifier,
                       "identifier_type": id_type, "fill": filled,
                       "next": filled.get("next") or "The login is saved but the fill did not land (see fill); call "
                                                     "browser_vault action=fill with this handle once the form is ready."},
                      ensure_ascii=False)


# Digits with the separators people type a number with ("+48 600 100 200", "(600) 100-200").
# The + may lead, or follow one "(" ("(+48) 600 ..."), as the tel read-back allows; nowhere else.
_RE_PHONE = re.compile(r"(?:\(\s*)?\+?[\d\s().-]+")


def _looks_like_phone(identifier: str) -> bool:
    """A typed phone number, however it is grouped: the fill reads a phone back as ``tel``, which
    lets a site's mask regroup the digits. Seven digits at least, so a short numeric handle stays a
    username. The identifier itself is stored as typed."""
    return bool(_RE_PHONE.fullmatch(identifier)) and sum(ch.isdigit() for ch in identifier) >= 7


_TAB_PROBES["otp"] = _deep_probe("input[autocomplete=one-time-code], input[name*=otp i], input[name*=code i], "
                                  "input[id*=otp i], input[id*=code i], input[name*=totp i], input[aria-label*=code i]")


def _saved_login(handle: str) -> tuple[Any, Any]:
    """(backend, meta) for a vault handle, or (None, None) when nothing is saved under it (or its manager is
    locked): enter_code then asks the user instead of minting a code."""
    from agent.vault_backends import UnlockRequired, backend_for_handle

    backend = backend_for_handle(handle) if handle else None
    if backend is None:
        return None, None
    try:
        return backend, backend.get_meta(handle)
    except UnlockRequired:
        return backend, None


@plugin_errors_as_refusal
def browser_vault_enter_code(handle: str = "", task_id: Optional[str] = None) -> str:
    """Second factor: fill the one-time code the CURRENT page asks for. If the saved login (``handle``) has an
    authenticator seed, the code is minted server-side and nobody is asked; otherwise the user is prompted on
    their surface for the code their phone/email/app shows. The code goes into the page over the supervisor
    socket and never enters the conversation. A saved login's code is only minted on its saved origin(s)."""
    effective_task_id = task_id or "default"
    backend, meta = _saved_login(handle)
    if meta is not None:
        page = _bound_page_origin(effective_task_id, meta, "otp")
        if isinstance(page, dict):
            if page.get("error_type") == "origin_mismatch":
                page["next"] = ("If this page asks for the code of a different account, call enter_code without a "
                                "handle so the user is asked.")
            return json.dumps(page)
    else:
        # N-j: no saved login, so no origin guard ran: the dialog record is consulted before any tab probe.
        blocked = _dialog_refusal(effective_task_id, "nothing was inspected or written")
        if blocked is not None:
            return json.dumps(blocked)
        _focus_bound_origin(effective_task_id, "", "otp")
        page = _current_page_check(effective_task_id)
        if page is None:
            return json.dumps({"success": False, "error": "No page with a code field is open."})
    with _pinned_page_session(effective_task_id, page) as unpinned:
        if unpinned is not None:
            return json.dumps(unpinned)
        nonce = secrets.token_hex(8)
        nothing = "nothing was inspected or written"
        with _page_world(effective_task_id, nonce, nothing=nothing) as refused:
            if refused is not None:
                return json.dumps(refused)
            # N-j: a blocked tab (a dialog, an unresponsive page) refuses before inspection.
            _, blocked = _send_gate(effective_task_id, nothing=nothing)
            if blocked is not None:
                return json.dumps(blocked)
            # FC-6: this inspection's stamps, registry and observer are retired on every exit, in the
            # command's world.
            with _stamps_removed(effective_task_id, nonce) as stamps:
                result = _enter_code_on_page(backend, handle, meta, page.origin, effective_task_id, nonce, stamps)
            return _noting_new_document(result, stamps)


def _enter_code_on_page(backend: Any, handle: str, meta: Any, origin: str, effective_task_id: str,
                        nonce: str, stamps: Optional[_InspectionStamps] = None) -> str:
    """Inspect the page for its code field (stamping under ``nonce``) and write the code (minted, else
    asked of the user). ``stamps`` learns whether the page was found blocked (the cleanup waits less)."""
    from agent.redact import register_vault_redaction_value
    from agent.vault_backends.unlock import can_prompt_here, get_code_prompt_callback
    from agent.vault_login_classifier import (LoginControl, build_fill_js, build_inspection_js, build_otp_fills,
                                              classify_otp_controls)

    stamps = stamps if stamps is not None else _InspectionStamps()
    site = origin.split("://", 1)[-1]
    inspect = _eval_js(effective_task_id, build_inspection_js(nonce))
    raw_controls = _parse_json_result(inspect.get("result")) if inspect.get("success") else None
    if isinstance(raw_controls, str):
        raw_controls = _parse_json_result(raw_controls)
    otp_controls = classify_otp_controls([LoginControl.from_dict(r) for r in (raw_controls or []) if isinstance(r, dict)])
    if not otp_controls:
        return json.dumps({"success": False, "error_type": "no_code_field",
                           "error": ("No one-time-code field on the current page. If the site wants a passkey, hardware key or "
                                     "an approval tap in an app, tell the user to complete it on their device and wait for the page to move on.")})

    def write(code: str, source: str) -> str:
        # A dialog or a blocked renderer: never send the code. Otherwise the page's clock anchors the
        # script's budget (FILL_PAGE_BUDGET_S).
        anchor, refusal = _send_gate(effective_task_id)
        if refusal is not None:
            stamps.page_blocked = True
            return json.dumps(refusal)
        register_vault_redaction_value(code)
        fills = build_otp_fills(otp_controls, code)
        result = _eval_js_secret(effective_task_id, build_fill_js(fills, expected_origin=origin, nonce=nonce,
                                                                  anchor=anchor))
        del code
        if not result.get("success"):
            if _not_sent(result):  # never reached the page: its own refusal, nothing written
                failed = {"success": False, "error": str(result.get("error") or "fill failed")[:200]}
                if result.get("error_type"):
                    failed["error_type"] = result["error_type"]
                return json.dumps(failed)
            stamps.page_blocked = True  # the cleanup is still sent, with the short wait
            return json.dumps(_sent_failure(effective_task_id, result))
        parsed = _parse_json_result(result.get("result"))
        if isinstance(parsed, str):
            parsed = _parse_json_result(parsed)
        return json.dumps(_code_write_outcome(parsed, origin, source, len(fills)))

    if meta is not None:  # a saved login on its bound origin: mint + write inside the backend's fill_context
        written = write_backend_code(backend, handle, meta, origin, lambda code: write(code, backend.name))
        if written is not None:
            return written
    prompt = get_code_prompt_callback()
    if prompt is None or not can_prompt_here(prompt):
        return json.dumps({"success": False, "error_type": "prompt_unavailable",
                           "error": (f"{site} asks for a one-time code and this session cannot ask the user (headless/cron/API). "
                                     "Save an authenticator key for this login so codes can be generated automatically.")})
    code = (prompt(site, "") or "").strip().replace(" ", "").replace("-", "")
    if not code:
        return json.dumps({"success": False, "error_type": "code_declined",
                           "error": "The user did not enter a code. Do not ask again this turn."})
    return write(code, "user")


@plugin_errors_as_refusal
def browser_vault_fill(handle: str, task_id: Optional[str] = None, *, with_identifier: bool = True,
                       require_empty: bool = False, backend: Any = None) -> str:
    """Fill the current page's login from a vault handle: the identifier and the password.

    The identifier is typed as trusted browser input: a normal input tool writes the value into
    the DOM without React/Vue/MUI accepting it, and the page then re-renders the field empty. The
    password goes by the guarded JS write on its stamped control (never a keystroke, which lands
    wherever focus is). Both are read back. A card or address item goes by the same JS write:
    the login identifier is the only value ever typed.
    Pass ``with_identifier=False`` to write the password only.
    The password is resolved server-side and never enters a result; the result reports only
    counts and metadata.

    ``require_empty`` (logins only) refuses with ``field_not_empty`` when the password field already
    holds a value, and with ``no_password_field`` when the page has none, both before any value is
    resolved; the fill script re-checks the field after focus, immediately before it writes. An
    explicit ``backend`` is the only store consulted (no other backend is enumerated) and must own
    ``handle``. A login's target is an actual ``type=password`` control. A JavaScript dialog recorded
    open on the tab (passively; the fill never answers one), or a page that does not answer a short
    clock read, refuses before inspection and again just before the value is sent. Over a CDP
    supervisor every page script of the command (inspection, clock reads, the fill script, focus
    checks, the read-back, stamp cleanup) runs in one isolated world created for it, whose built-ins
    page code cannot replace; page listeners still run synchronously on focus and on the fill's
    events. The fill script refuses at its checks once its page-clock budget has passed (a dialog
    closed later); that is defence in depth, not a guarantee: on any failure after the script was
    sent (no reply in time, the connection or document gone) the result says the script may still
    complete and that the tab must be checked; only a world lost before the script started
    (``page_navigated``) means nothing was written.
    """
    from agent.vault_backends import UnlockRequired

    effective_task_id = task_id or "default"
    backend, refused = _fill_backend(handle, backend)
    if refused is not None:
        return refused

    try:
        meta = backend.get_meta(handle) if backend is not None else None
    except UnlockRequired:
        return json.dumps({"success": False, "error_type": "unlock_required",
                           "error": f"{backend.display_name} locked again; call browser_vault action=unlock."})
    if meta is None:
        return json.dumps(
            {
                "success": False,
                "error": (
                    f"No vault item with handle {handle!r}. Use browser_vault action=list. "
                    "To save a credential: run `hermes vault add` in a terminal, or "
                    "in the desktop app open Settings → Credential Vault."
                ),
            }
        )
    # Origin binding pre-check (the authoritative re-check runs inside the fill script), before the user is
    # asked to confirm a card, before the backend's fill_context is entered and before any value is resolved.
    page = _bound_page_origin(effective_task_id, meta, meta.kind)
    if isinstance(page, dict):
        return json.dumps(page)
    if meta.kind == "payment" and not _confirm_payment_fill(meta.label, page.origin):
        return json.dumps({"success": False, "error_type": "payment_declined",
                           "error": "The user did not confirm filling this payment card. Do not retry; ask them instead."})

    with backend.fill_context(), _pinned_page_session(effective_task_id, page) as unpinned:
        refusal = unpinned or snapshot_refusal(backend, handle, meta, page.origin)
        if refusal is not None:
            return json.dumps(refusal)
        nonce = secrets.token_hex(8)  # binds this fill to THIS inspection's stamps and names its isolated world
        nothing = "nothing was inspected, resolved, sent or written"
        with _page_world(effective_task_id, nonce, nothing=nothing) as no_world:
            if no_world is not None:
                return json.dumps(no_world)
            _, blocked = _send_gate(effective_task_id, nothing=nothing)
            if blocked is not None:
                return json.dumps(blocked)
            with _stamps_removed(effective_task_id, nonce) as stamps:
                result = _fill_bound_page(backend, handle, meta, page.origin, effective_task_id, nonce,
                                          with_identifier, require_empty=require_empty, stamps=stamps)
            return _noting_new_document(result, stamps)


def _fill_backend(handle: str, backend: Any) -> tuple[Any, Optional[str]]:
    """The store a fill reads, and a refusal when it must not be read. An explicit ``backend`` is used as
    supplied: it must own ``handle`` and is never unlocked or looked up by name. Without one, the handle
    picks its backend, which may prompt to unlock."""
    from agent.vault_backends import backend_for_handle

    if backend is not None:
        if not backend.owns(handle):
            return backend, json.dumps({"success": False, "error_type": "backend_mismatch",
                                        "error": f"Handle {handle!r} does not belong to the {backend.display_name} backend."})
        if backend.needs_unlock and not backend.is_unlocked():
            return backend, json.dumps({"success": False, "error_type": "unlock_required",
                                        "error": f"{backend.display_name} is locked; nothing was read or written."})
        return backend, None
    backend = backend_for_handle(handle)
    if backend is not None and backend.needs_unlock and not backend.is_unlocked():
        unlocked = json.loads(browser_vault_unlock(backend.name))
        if not unlocked.get("success"):
            return backend, json.dumps(unlocked)
    return backend, None


def _identifier_fill(classified: list, raw_controls: list[dict[str, Any]],
                     password_fill: list[dict[str, Any]], identifier: str,
                     identifier_type: Optional[str] = None) -> list[dict[str, Any]]:
    """The username/email/phone control for a user-chosen login.

    With a password field, only a control in the password's form is a candidate (a formless
    password takes only formless controls): a newsletter or search box in another form is never
    the identifier. The best classified candidate wins; when none was classified, the fallback
    takes the single other text box in that form that the classifier does not exclude outright —
    a phone entry on a framework form often carries no autocomplete, name, id or placeholder at
    all, so there is nothing to score. On an identifier-only step (no password field yet) the
    best classified control on the page is the whole fill (formless first, as before).

    A saved phone number is read back as ``tel`` whatever box it went into: only ``tel`` lets a
    display mask regroup the digits ("+48 600 100 200"), and the box's own guess (``username``, or
    nothing at all in the fallback) would report a correctly masked number as reverted.
    """
    if not identifier:
        return []
    from agent.vault_login_classifier import classify_otp_controls

    phone = identifier_type == "phone"
    anchor = password_fill[0]["index"] if password_fill else None
    form = next((c.control.form_index for c in classified if c.control.index == anchor), None)

    # A box enter_code would write the code into (one-time-code, or a code/OTP/2FA name or label) is not the
    # identifier unless the page declares a login token on it (score 100): a type=tel code box would otherwise
    # be classified as a phone and outscore a labelled username box.
    fields = [c for c in classified if c.token in ("username", "email", "tel")
              and (anchor is None or c.control.form_index == form)
              and (c.score == 100 or not classify_otp_controls([c.control]))]
    if fields:
        best = min(fields, key=lambda c: (c.control.form_index != form, -c.score, c.control.index))
        return [{"index": best.control.index, "token": "tel" if phone else best.token, "value": identifier}]
    if anchor is None:
        return []
    box = _single_unclassified_box(raw_controls, form, {f["index"] for f in password_fill})
    return [] if box is None else [{"index": box, "token": "tel" if phone else "username", "value": identifier}]


def _single_unclassified_box(raw_controls: list[dict[str, Any]], form: Optional[int], taken: set) -> Optional[int]:
    """The index of the only text box in ``form`` outside ``taken`` that is neither excluded nor a code
    box, or None when there is none or more than one (ambiguous: fill nothing rather than guess)."""
    from agent.vault_login_classifier import LoginControl, classify_otp_controls, is_excluded_login_control

    candidates = []
    for raw in raw_controls:
        if not isinstance(raw, dict):
            continue
        try:
            control = LoginControl.from_dict(raw)
        except (TypeError, ValueError):
            continue
        if control.index in taken or control.type not in ("text", "tel", "email"):
            continue
        # A one-time-code or new-password box is never the identifier, classified or not.
        if control.form_index != form or is_excluded_login_control(control) or classify_otp_controls([control]):
            continue
        candidates.append(control.index)
    return candidates[0] if len(candidates) == 1 else None


def _trusted_typing_fill(supervisor: Any, task_id: str, type_fills: list[dict[str, Any]],
                         js_fills: list[dict[str, Any]], page_origin: str, nonce: str,
                         secret: dict[str, Any], *, require_empty: bool = False,
                         anchor: Optional[dict[str, float]] = None,
                         stamps: Optional[_InspectionStamps] = None) -> dict[str, Any]:
    """Fill a login's identifier with CDP TRUSTED typing (``Input.insertText``).

    A framework-controlled input (React/Vue/MUI) accepts a trusted input event and rejects a
    JS value write: the page sees the same ``input`` event a human keystroke produces.
    ``Input.insertText`` types into whatever element holds focus, so the focus is asserted
    immediately before every insert (``build_focus_js``) — once per field, and before every key of
    a key-by-key retype — and every insert is pinned to the page session the fill started on; the
    value is read back after it
    (``build_fill_verify_js``). A focus that drifted, or a value the page reverted, aborts the
    whole fill: nothing further is typed (the caller removes this fill's inspection stamps).

    ``js_fills`` (the password, ``select`` / checkbox / radio controls) go by the guarded JS write
    (``build_fill_js``, with ``require_empty`` and the page-clock ``anchor``) on their stamped controls,
    never by keystroke; a refusal it reports, or a failure after it was sent, is reported as by
    :func:`_js_write`.

    Returns ``{"ok": True, "filled": n, "landed": n, "reverted": n}`` or
    ``{"ok": False, "success": False, "error_type": ..., "error": ...}``.
    """
    from agent.vault_login_classifier import (
        build_clear_js,
        build_fill_js,
        build_fill_verify_js,
        build_focus_js,
        build_origin_check_js,
    )
    from agent.vault_store import scrub_secret_from_text

    last = {"failure": None, "document": None}  # the latest script's refusal, and its document

    def _abort(error_type: str, message: str) -> dict[str, Any]:
        # A script refused because the channel moved or a human took over names that cause, not the
        # check it broke (focus_lost, origin_changed): the caller retries or stops on it.
        moved = _channel_refusal(last["failure"])
        if moved is not None:
            return {"ok": False, **moved}
        return {"ok": False, "success": False, "error_type": error_type, "filled_fields": 0,
                "error": scrub_secret_from_text(message, secret)}

    def _script(expression: str) -> Any:
        res = _eval_js_secret(task_id, expression)
        last["failure"] = None if res.get("success") else res
        last["document"] = res.get("document")
        if not res.get("success"):
            return None
        parsed = _parse_json_result(res.get("result"))
        if isinstance(parsed, str):
            parsed = _parse_json_result(parsed)
        return parsed

    # Every keystroke goes to the page session this fill validated, the one its focus checks ran on.
    # If another tool moves the supervisor to a different page session (focus_page, a reconnect), the
    # next keystroke is refused rather than typed into a page the focus check never looked at.
    pin = _fill_pin.get()
    pinned = pin.session if pin is not None else None
    if not pinned:
        return _abort("fill_unverified", "The browser has no attached page to type into; nothing was written.")

    def _insert(text: str, document: Any) -> Optional[dict[str, Any]]:
        # The same write-time admissions every secret script gets (_eval_js_secret): the channel the
        # origin check ran on (a plugin page that took the task during the focus check leaves the CDP
        # session and document as they were), and the screen a human can have taken since.
        if _eval_channel(task_id)[2] is not None:
            return _abort("supervisor_required", _MOVED_WHILE_TYPING)
        taken = _human_lease_refusal(task_id)
        if taken is not None:
            return _abort("human_has_control", taken["error"])
        # Typed only into the document the focus check ran on (``document``): a redirect that
        # committed since is refused by the supervisor.
        typed = supervisor.insert_text(text, session_id=pinned, document=document)
        if typed.get("ok"):
            return None
        error_type, message = _INSERT_REFUSALS.get(typed.get("code"), ("fill_unverified", ""))
        return _abort(error_type, message or ("The browser refused the trusted input for one field: "
                                              f"{scrub_secret_from_text(str(typed.get('error') or 'input failed'), secret)}"))

    # The page that holds the stamps must still be the bound origin: the supervisor's tab can
    # have navigated between the inspection and the first keystroke.
    origin = _script(build_origin_check_js(page_origin))
    if not isinstance(origin, dict) or origin.get("refused") == "origin_changed":
        # FB-4: the page-reported origin is page text and is never repeated in the result.
        return _abort("origin_changed",
                      f"Refused: the page navigated away from the bound origin ({page_origin}) "
                      "before the value could be typed. Nothing was written.")

    filled = 0
    # The password and non-text controls (select, checkbox, radio) go by the JS write.
    if js_fills:
        res = _eval_js_secret(task_id, build_fill_js(js_fills, expected_origin=page_origin, nonce=nonce,
                                                     require_empty=require_empty, anchor=anchor))
        last["failure"] = None if res.get("success") else res
        if not res.get("success"):
            if _not_sent(res):
                return _abort("fill_unverified", "The page could not be written to; nothing was filled.")
            if stamps is not None:
                stamps.page_blocked = True  # the cleanup is still sent, with the short wait
            return {"ok": False, **_sent_failure(task_id, res)}
        js_result = _parse_json_result(res.get("result"))
        if isinstance(js_result, str):
            js_result = _parse_json_result(js_result)
        if not isinstance(js_result, dict):
            return _abort("fill_unverified", "The page could not be written to; whether anything was written "
                                             "is not established.")
        refused = _in_page_refusal(js_result, page_origin)
        if refused is not None:
            return {"ok": False, "filled_fields": 0, **refused}
        filled += int(js_result.get("filled", 0) or 0)

    def _type_field(f: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Type one field, read it back, and retype key by key when a mask mangled it.

        Returns ``None`` when the field holds exactly the value we typed, or a finished refusal.
        """
        def _verify() -> Any:
            return _script(build_fill_verify_js([f], nonce=nonce, expected_origin=page_origin, unstamp=False))

        def _holds(checked: Any) -> bool:
            return (isinstance(checked, dict)
                    and int(checked.get("landed", 0) or 0) == 1
                    and not int(checked.get("reverted", 0) or 0))

        def _focused_insert(text: str, *, refocus: bool = True) -> Optional[dict[str, Any]]:
            return _assert_focus(refocus=refocus) or _insert(text, last["document"])

        def _assert_focus(*, refocus: bool = True) -> Optional[dict[str, Any]]:
            focus = _script(build_focus_js([f], nonce, expected_origin=page_origin, refocus=refocus))
            if isinstance(focus, dict) and focus.get("focused") == f["index"]:
                return None
            if isinstance(focus, dict) and focus.get("refused") == "frame_on_page":
                return _abort("frame_on_page", "Refused: a frame appeared on the page before the value could be typed; "
                                               "a frame can take the focus. Nothing further was typed.")
            if isinstance(focus, dict) and focus.get("refused") == "origin_changed":
                return _abort("origin_changed",
                              f"Refused: the page navigated away from the bound origin ({page_origin}) "
                              "while the value was being typed. Nothing further was typed.")  # FB-4
            tag = focus.get("tag") if isinstance(focus, dict) else None
            found = focus.get("found") if isinstance(focus, dict) else None
            return _abort("focus_lost",
                          f"Refused: focus moved off the target field (tag {tag or 'unknown'}, "
                          f"focus now on {found or 'nothing'}) before the value could be typed. "
                          "Nothing further was typed.")

        aborted = _focused_insert(f["value"])
        if aborted:
            return aborted
        verified = _verify()
        if not isinstance(verified, dict):
            return _abort("fill_unverified",
                          "The page could not be read back after the value was typed; "
                          "treating the fill as failed.")
        if _holds(verified):
            return None

        # A bulk insert lands wrong in a masked field (phone, date, card): the mask drops or
        # reformats characters as they stream in. Clear it and type the value one key at a time,
        # the way a person does, then read it back again.
        # Focus is asserted before EVERY key: a page can move it after the first one, and the rest
        # of the value would land in whatever took it. Only the first key may (re)focus the field.
        _script(build_clear_js([f], nonce, expected_origin=page_origin))
        for position, char in enumerate(str(f["value"])):
            aborted = _focused_insert(char, refocus=position == 0)
            if aborted:
                return aborted
            time.sleep(_TYPE_PER_KEY_DELAY_S)
        verified = _verify()
        if _holds(verified):
            return None
        return _abort("fill_reverted",
                      "The page rejected the value: the field did not hold it after it was "
                      "typed key by key. Nothing is filled.")

    for f in type_fills:
        aborted = _type_field(f)
        if aborted:
            return aborted

    return {"ok": True, "filled": filled + len(type_fills)}


# ``insert_text`` refusals that name a page move, mapped to the cause the fill reports.
_INSERT_REFUSALS = {
    "session_changed": ("supervisor_required", _MOVED_WHILE_TYPING),
    "document_changed": ("page_navigated", "The page navigated after the focus check, before the value could be "
                                           "typed. Nothing further was typed; retry once the page settles."),
}


def _channel_refusal(failure: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The refusal to report when a failed script names a moved channel or a human takeover, else None.

    A move is reported with the fixed ``_MOVED`` text (the browser's own error text stays out of the
    result); a takeover with the lease's text, which is Hermes's.
    """
    if not failure or failure.get("error_type") not in ("supervisor_required", "human_has_control"):
        return None
    text = failure.get("error") if failure["error_type"] == "human_has_control" else _MOVED["error"]
    return {"success": False, "error_type": failure["error_type"], "filled_fields": 0, "error": str(text or "")}


def _typing_channel(task_id: str) -> tuple[Any, Any, Any]:
    """The trusted-typing channel for a task: ``(supervisor, insert_text, page_backend)``.

    A plugin or preview page backend owns the page and has no CDP channel: asking the supervisor for
    one would attach a managed browser to a preview-only session. When no supervisor is reachable the
    first two are None and the caller stays on the JS path.
    """
    page_backend, _session, moved = _eval_channel(task_id)
    if moved is not None:  # the JS path's first script reports the refusal
        return None, None, None
    if page_backend is not None:
        return None, None, page_backend
    try:
        supervisor = _ensure_supervisor(task_id)
    except Exception as exc:  # health: allow BLE001 -- a missing supervisor is not a fill failure
        logger.debug("vault fill: supervisor unavailable for trusted typing (%s)", exc)
        return None, None, None
    return supervisor, getattr(supervisor, "insert_text", None), None


def _js_write(task_id: str, fills: list[dict[str, Any]], page_origin: str, nonce: str,
              secret: dict[str, str], *, require_empty: bool = False,
              anchor: Optional[dict[str, float]] = None,
              stamps: Optional[_InspectionStamps] = None) -> dict[str, Any]:
    """Write the fields with the JS fill script (no CDP channel: page/plugin backends, or a page with a frame).

    Returns ``{"success": True}`` or a refusal dict ready to be serialised: the caller does not have
    to interpret anything. Every error string is scrubbed of the secret before it leaves. A refusal
    the script reports says what it wrote (``_in_page_refusal``); a failure after the script was sent
    says that the field's state is not established (``_after_send``).
    """
    from agent.vault_login_classifier import build_fill_js
    from agent.vault_store import scrub_secret_from_text

    try:
        fill_result = _eval_js_secret(task_id, build_fill_js(fills, expected_origin=page_origin, nonce=nonce,
                                                             require_empty=require_empty, anchor=anchor))
    except Exception as exc:  # health: allow BLE001 -- any failure after sending is reported as not established
        fill_result = {"success": False, "error": type(exc).__name__}
    if not fill_result.get("success"):
        if _not_sent(fill_result):  # never reached the page: its own refusal, nothing written
            out = {"success": False, "error": scrub_secret_from_text(str(fill_result.get("error") or "fill failed"), secret)}
            if fill_result.get("error_type"):
                out["error_type"] = fill_result["error_type"]
            return out
        if stamps is not None:
            stamps.page_blocked = True  # the stamp cleanup is still sent, with the short wait
        return _sent_failure(task_id, fill_result)
    parsed = _parse_json_result(fill_result.get("result"))
    if isinstance(parsed, str):
        parsed = _parse_json_result(parsed)
    refused = _in_page_refusal(parsed, page_origin)
    if refused is not None:
        return {"filled_fields": 0, **refused}
    filled, written = _counts(parsed)
    if not filled:
        if written:  # FC-1: written (or attempted), but nothing held a value
            return {"success": False, "error_type": "fill_not_written", "filled_fields": 0,
                    "error": (f"{_written_clause(parsed, before=False)} None of the targeted fields held a value after "
                              "the page's own events (the page emptied or changed it); nothing is filled. Do not "
                              "submit this form.")}
        if written is None:  # FC-1: the script reported no write count, so "nothing was written" is not known
            return {"success": False, "error_type": "fill_not_written", "filled_fields": 0,
                    "error": "No targeted field holds a value; whether anything was written is not established."}
        return {"success": False, "error_type": "fill_not_written", "filled_fields": 0,
                "error": "No field accepted the write: nothing was filled on this page."}
    return {"success": True}


def _read_back(task_id: str, fills: list[dict[str, Any]], nonce: str, page_origin: str) -> dict[str, Any]:
    """Poll the filled controls until the page has kept every value for ``_FILL_VERIFY_STABLE_S``.

    A miss resets the window; a fill that has not landed in full by ``_FILL_VERIFY_CEILING_S`` is
    reported as reverted, so the longest wait is the ceiling plus one stability window.

    The fill's own count is a claim about the write; this is the claim about the page. A controlled
    input (React/Vue/MUI) reverts a value it did not accept, and a re-rendered field loses its stamp.
    Polling rather than sleeping once: a mask reformat or a late revert writes twice, and the second
    write is the one that matters. Counts only — no value leaves the page. Each poll re-asserts
    ``page_origin`` in the page: a login that submits on input can land on the next page mid-poll.
    """
    from agent.vault_login_classifier import build_fill_verify_js

    expected = len(fills)
    started = time.monotonic()
    held_since: Optional[float] = None
    landed = 0
    reverted = 0
    while True:
        time.sleep(_FILL_VERIFY_INTERVAL_S)
        verify = _eval_js_secret(task_id, build_fill_verify_js(fills, nonce=nonce, expected_origin=page_origin,
                                                               unstamp=False))
        moved = _channel_refusal(verify)
        if moved is not None:
            return moved
        verified = _parse_json_result(verify.get("result")) if verify.get("success") else None
        if isinstance(verified, str):
            verified = _parse_json_result(verified)
        if isinstance(verified, dict) and verified.get("refused") == "origin_changed":
            return {"success": False, "error_type": "origin_changed", "filled_fields": 0,
                    "error": (f"The page left the bound origin ({page_origin}) before the fill could be read "
                              "back; treating it as failed.")}  # FB-4: the page-reported origin is not repeated
        if not isinstance(verified, dict):
            return {"success": False, "error_type": "fill_unverified", "filled_fields": 0,
                    "error": "The page could not be read back; treating the fill as failed rather than claiming it landed."}
        landed = int(verified.get("landed", 0) or 0)
        reverted = int(verified.get("reverted", 0) or 0)
        now = time.monotonic()
        if landed < expected:
            held_since = None
            if now - started >= _FILL_VERIFY_CEILING_S:
                break
            continue
        held_since = now if held_since is None else held_since
        if now - held_since >= _FILL_VERIFY_STABLE_S:
            break
    if landed < expected:
        return {"success": False, "error_type": "fill_reverted", "filled_fields": 0,
                "error": (f"The page did not keep the value: {reverted} of {expected} field(s) reverted "
                          "or were re-rendered. Nothing is filled.")}
    return {"success": True, "landed": landed}


def _fill_bound_page(backend: Any, handle: str, meta: Any, page_origin: str, effective_task_id: str,
                     nonce: str, with_identifier: bool = False, *, require_empty: bool = False,
                     stamps: Optional[_InspectionStamps] = None) -> str:
    """Inspect the page (stamping under ``nonce``), resolve the item's secret and write it; runs inside
    the backend's fill_context after the origin guard passed, in the command's isolated world.
    ``with_identifier`` also writes the login's (non-secret) identifier; ``require_empty`` see
    :func:`browser_vault_fill`; ``stamps`` learns whether the page was found blocked."""
    from agent.redact import register_vault_redaction_value
    from agent.vault_login_classifier import (
        ClassifiedLoginControl,
        LoginControl,
        best_password_control,
        build_inspection_js,
        classify_checkout_control,
        classify_login_control,
        select_checkout_fills,
        select_password_fill,
    )
    from agent.vault_backends import UnlockRequired
    from agent.vault_store import ADDRESS_FIELDS, PAYMENT_FIELDS, scrub_secret_from_text

    # ── Inspect + classify page controls ────────────────────────────────────
    inspect = _eval_js(effective_task_id, build_inspection_js(nonce))
    if not inspect.get("success"):
        return json.dumps(
            {"success": False, "error": f"Could not inspect page inputs: {inspect.get('error', 'eval failed')}"}
        )
    raw_controls = _parse_json_result(inspect.get("result"))
    if isinstance(raw_controls, str):
        raw_controls = _parse_json_result(raw_controls)
    if not isinstance(raw_controls, list):
        return json.dumps({"success": False, "error": "Page input inspection returned no usable controls."})

    classify = classify_login_control if meta.kind == "login" else classify_checkout_control
    classified: list[ClassifiedLoginControl] = []
    # Every inspected control's type, classified or not: the identifier fallback picks an
    # unclassified text box, and it is typed like any other text field.
    type_by_index: dict[int, str] = {}
    for raw in raw_controls:
        if not isinstance(raw, dict):
            continue
        control = LoginControl.from_dict(raw)
        type_by_index[control.index] = control.type
        result = classify(control)
        if result is not None:
            classified.append(result)
    if not classified:
        return json.dumps({"success": False, "error": f"No {meta.kind} form fields were found on the current page."})
    if require_empty:
        # Before anything is resolved: a login needs an actual, empty type=password target (the same
        # control the writer selects).
        if meta.kind != "login":
            return json.dumps({"success": False, "error_type": "unsupported",
                               "error": "require_empty applies to login fills only."})
        target = best_password_control(classified)
        if target is None:
            return json.dumps({"success": False, "error_type": "no_password_field",
                               "error": "No password field on the page. Nothing was resolved or written."})
        if target.control.has_value:
            return json.dumps({"success": False, "error_type": "field_not_empty",
                               "error": "Refused: the password field already holds a value. Nothing was resolved or written."})

    # ── Resolve secret and fill (secret never enters any logged string) ─────
    identifier_fill: list[dict[str, Any]] = []
    try:
        if meta.kind == "login":
            secret = {"password": backend.resolve_password(handle)}
            fills = select_password_fill(classified, secret["password"])
            if with_identifier:
                identifier_fill = _identifier_fill(classified, raw_controls, fills, str(meta.identifier or ""),
                                                   meta.identifier_type)
                fills += identifier_fill
        else:
            secret = backend.resolve_secret(handle)
            fills = select_checkout_fills(classified, secret, PAYMENT_FIELDS if meta.kind == "payment" else ADDRESS_FIELDS)
    except UnlockRequired:
        return json.dumps({"success": False, "error_type": "unlock_required",
                           "error": f"{backend.display_name} locked again; call browser_vault action=unlock."})
    if not fills:
        return json.dumps(
            {"success": False, "error": f"No fillable {meta.kind} field matched the saved item on this page."}
        )

    # A dialog or a blocked renderer: never send the secret. Otherwise the page's clock (read in the isolated
    # world) anchors the fill script's budget (defence in depth against a script released late;
    # FILL_PAGE_BUDGET_S).
    anchor, blocked = _send_gate(effective_task_id)
    if blocked is not None:
        if stamps is not None:
            stamps.page_blocked = True
        return json.dumps(blocked)

    # Register the secret bytes with the model-egress redaction boundary
    # BEFORE they touch the page: any later browser_* result (including
    # browser_cdp Runtime.evaluate reads) that echoes them is scrubbed.
    # Address values are not secrets but the card fields are: register every payment value.
    for value in (secret.values() if meta.kind == "payment" else [secret.get("password", "")]):
        register_vault_redaction_value(value)

    # Trusted typing (CDP ``Input.insertText``) types the identifier when the task's CDP supervisor
    # is available: a controlled input (React/Vue/MUI) accepts a trusted input event and rejects a
    # JS value write. ``Input.insertText`` types into whatever holds focus, so the focus is
    # asserted immediately before every single keystroke (build_focus_js) and the value is read
    # back after it. A page backend (plugin browser) has no CDP channel: that path stays on JS.
    supervisor, insert_text, page_backend = _typing_channel(effective_task_id)
    # The trusted path types into the SUPERVISOR's page: only use it when that page is the page the
    # inspection stamped (no plugin page backend in front of it).
    trusted = (bool(callable(insert_text)) and page_backend is None
               and _eval_js(effective_task_id, _FRAME_PROBE).get("result") is not True)
    # Only a login's identifier is typed: Input.insertText lands wherever focus is when the browser
    # processes it, and a frame inside a closed shadow root (which no page script can see) can take
    # focus after the check. The password, card and address values go by the guarded JS write,
    # which addresses the stamped control itself; an address is bound to its site like a card.
    type_fills = [f for f in fills
                  if f["index"] in type_by_index
                  and type_by_index[f["index"]] not in ("select", "checkbox", "radio")
                  and meta.kind == "login" and f.get("token") != "current-password"]
    js_fills = [f for f in fills if f not in type_fills]

    if trusted and type_fills:
        typed = _trusted_typing_fill(supervisor, effective_task_id, type_fills, js_fills,
                                     page_origin, nonce, secret, require_empty=require_empty, anchor=anchor,
                                     stamps=stamps)
        if not typed.get("ok"):
            return json.dumps({k: v for k, v in typed.items() if k != "ok"})
    else:
        written = _js_write(effective_task_id, fills, page_origin, nonce, secret, require_empty=require_empty,
                            anchor=anchor, stamps=stamps)
        if not written.get("success"):
            return json.dumps(written)

    checked = _read_back(effective_task_id, fills, nonce, page_origin)
    if not checked.get("success"):
        return json.dumps(checked)
    landed = int(checked["landed"])


    out = {"success": True, "filled_fields": landed, "backend": backend.name,
           "kind": meta.kind, "origin": page_origin}
    if meta.kind == "login":
        # The read-back passed, so every targeted field holds its value: the identifier was filled
        # exactly when one was targeted.
        out["identifier_filled"] = bool(identifier_fill)
        out["next"] = _login_next(meta, identifier_filled=bool(identifier_fill))
    if meta.kind != "login":
        out["fields"] = sorted(f["token"] for f in fills)  # which controls were targeted, never the values
    return json.dumps(out)


def _login_next(meta: Any, *, identifier_filled: bool) -> str:
    """The next step after a login fill landed: submit, after typing the identifier when the fill
    found no single box for it (the password field is filled; the username box may still be empty)."""
    first = ("Type the identifier into the username field if the form has one, then submit."
             if meta.identifier and not identifier_filled else "Submit.")
    return (first + " If the site then asks for a verification code, call browser_vault action=enter_code with "
            "this handle" + (" (a code will be generated automatically)." if meta.has_otp else "."))


# What the fill script reports when the page changed under it, did not keep the exact value (what was written
# was cleared; see _VALUE_MISMATCH_NOT_CLEARED for a field the page refilled), or changed the field after the
# write (not established). The written clause (_written_clause) comes from the script's own count.
_IN_PAGE_REFUSALS = {
    "field_not_empty": "Refused: the field gained a value before the fill could write it.",
    "target_changed": "Refused: the field changed, or was removed, reinserted or replaced, before the fill could write it.",
    "value_mismatch": ("Refused: the password field did not keep the exact stored value (the field or the page "
                       "changed it, e.g. a line break a single-line input drops). What was written was cleared; "
                       "nothing is filled."),
    "not_established": ("Refused: the value was written, but by the end of the fill the password field was no longer "
                        "the inspected field holding exactly the stored value (the page removed, replaced, moved or "
                        "changed it). Whether the page's password field holds the value is not established. It is "
                        "not filled; do not submit this form."),
}
# A value_mismatch the fill script did not report as cleared: the page's own input/change handlers put a value
# back into the original field ("intact": true), or removed, moved or replaced the original, or the state was
# not reported (either way the field the page now shows is not claimed to be empty).
_MISMATCH = ("Refused: the password field did not keep the exact stored value (the field or the page changed it, "
             "e.g. a line break a single-line input drops). ")
_VALUE_MISMATCH_NOT_CLEARED = {
    False: _MISMATCH + ("The fill emptied the field, but the page's own input/change handlers then put a value "
                        "back: the field is not empty, and what it holds is not established. It is not filled; "
                        "do not submit this form."),
    None: _MISMATCH + ("The fill emptied the field, but the page's own input/change handlers then removed, "
                       "moved or replaced it, or its state was not reported: that the password field on the page "
                       "is empty is not established. It is not filled; do not submit this form."),
}
_ROLE_WORDS = {"current-password": "the password field", "one-time-code": "a one-time-code box",
               "username": "the identifier field", "email": "the identifier field", "tel": "the identifier field"}


def _role_words(role: Any) -> str:
    """A closed table: our own fill tokens by name, card and address tokens by kind, anything else
    "another field" (no reported text is ever repeated)."""
    from agent.vault_login_classifier import ADDRESS_AUTOFILL_TOKENS, PAYMENT_AUTOFILL_TOKENS

    role = role if isinstance(role, str) else ""
    if role in _ROLE_WORDS:
        return _ROLE_WORDS[role]
    if role in PAYMENT_AUTOFILL_TOKENS:
        return "a card field"
    if role in ADDRESS_AUTOFILL_TOKENS or role == "country-name":
        return "an address field"
    return "another field"


def _written_clause(parsed: dict[str, Any], *, before: bool = True) -> str:
    """What the fill script says it wrote and left written (roles, never values); ``before``: said of a refusal
    that came after those writes."""
    count, roles = parsed.get("written"), parsed.get("roles")
    if count == 0:
        return "Nothing was written."
    if isinstance(count, int) and not isinstance(count, bool) and count > 0 and isinstance(roles, list):
        names = ", ".join(_role_words(r) for r in roles)
        return (f"{count} field{' was' if count == 1 else 's were'} written (or a write was attempted)"
                f"{' before this' if before else ''} and {'was' if count == 1 else 'were'} not cleared: {names}.")
    return "Whether anything was written is not established."


def _in_page_refusal(parsed: Any, page_origin: str) -> Optional[dict[str, Any]]:
    """The tool result for a refusal the fill script reported (None when it reported none): never success,
    never a Submit hint, and it says what was written, from the script's own count. Shared by fill and
    enter_code."""
    from agent.vault_login_classifier import FILL_PAGE_BUDGET_S

    refused = parsed.get("refused") if isinstance(parsed, dict) else None
    if refused is None:
        return None
    written = _written_clause(parsed)
    if refused == "origin_changed":
        # The origin guard is the script's first statement: its refusal carries no count, and nothing ran.
        written = written if "written" in parsed else "Nothing was written."
        # FB-4: the page-reported origin (``found``) is page text and is never repeated in the result.
        error = ("Refused: the page navigated away from the bound origin "
                 f"({page_origin}) before the fill could run. " + written)
        return {"success": False, "error_type": refused, "error": error}
    if refused == "value_mismatch":
        cleared = parsed.get("cleared") is True and parsed.get("intact") is True
        refilled = parsed.get("cleared") is False and parsed.get("intact") is True
        error = (_IN_PAGE_REFUSALS[refused] if cleared
                 else _VALUE_MISMATCH_NOT_CLEARED[False if refilled else None])
        if parsed.get("written") != 0:  # other fields: say what remains written, or that it is unknown
            error += " Other fields: " + written
        return {"success": False, "error_type": refused, "field_cleared": cleared, "error": error}
    if refused == "expired":
        error = (f"Refused: the fill script reached the page more than {FILL_PAGE_BUDGET_S:g} s (page clock) after "
                 "the page last answered, or in another document; the page was blocked (e.g. by a dialog). " + written)
        return {"success": False, "error_type": refused, "error": error}
    if refused == "not_established":
        exposed = parsed.get("exposed_cleared")
        emptied = (" The page had turned the field into a non-password field that showed the value; it was emptied "
                   "without page events (a framework's own state may still hold the value)."
                   if isinstance(exposed, int) and not isinstance(exposed, bool) and exposed > 0 else "")
        if emptied:  # FB-3: the emptied field no longer counts as written; the clause covers the others only
            written = "No other field was left written." if parsed.get("written") == 0 else "Other fields: " + written
        return {"success": False, "error_type": refused, "error": _IN_PAGE_REFUSALS[refused] + emptied + " " + written,
                "exposed_cleared": bool(emptied)}
    if refused in _IN_PAGE_REFUSALS:
        return {"success": False, "error_type": refused, "error": _IN_PAGE_REFUSALS[refused] + " " + written}
    return {"success": False, "error_type": "fill_refused",
            "error": "Refused by the fill script for an unrecognised reason. " + written}


def _counts(parsed: Any) -> tuple[int, Optional[int]]:
    """``(filled, written)`` from the fill script's report; ``written`` None when not reported."""
    fields = parsed if isinstance(parsed, dict) else {}
    filled, written = fields.get("filled", 0), fields.get("written")
    ok = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0
    return (filled if ok(filled) else 0), (written if ok(written) else None)


def _partial(filled: int, written: Optional[int], expected: int, what: str) -> str:
    """N-k: the words for a fill that did not write and keep every field it targeted."""
    wrote = (f"{written} written" if written is not None else "how many were written is not established")
    return (f"Only {filled} of the {expected} {what} hold a value after the fill ({wrote}); it is not complete. "
            "Do not submit this form.")


def _code_write_outcome(parsed: Any, origin: str, source: str, expected: int) -> dict[str, Any]:
    """enter_code's result for the fill script's report: refusals as for the password fill; the code counts as
    entered only when every box it targeted (``expected``) was written and still held a value after its events
    ("written" is not "held"; five of six boxes is not entered)."""
    refused = _in_page_refusal(parsed, origin)
    if refused is not None:
        return refused
    filled, count = _counts(parsed)
    complete = expected > 0 and filled == expected and count == expected
    out: dict[str, Any] = {"success": complete, "filled_fields": filled, "origin": origin, "source": source}
    if complete:
        out["next"] = "Submit the form (many sites auto-submit when the last digit lands)."
        return out
    if filled:
        out["error_type"] = "partial_fill"
        out["error"] = _partial(filled, count, expected, "code boxes" if expected > 1 else "code fields")
    elif count is not None and count > 0:
        out["error"] = (f"{count} code box{' was' if count == 1 else 'es were'} written, but none held a value after "
                        "the page's own events (the page emptied or changed it); the code is not entered.")
    elif count == 0:
        out["error"] = "No code field was written."
    else:
        out["error"] = "No code field holds a value; whether anything was written is not established."
    return out


def _confirm_payment_fill(label: str, origin: str) -> bool:
    """Human confirmation before a card is written into a page: a prompt injection that reaches a checkout
    must not be able to spend. Routes through the approval surface of the active session (gateway button
    round-trip or CLI panel); headless sessions cannot confirm and the fill is refused."""
    from tools.approval_prompt import request_elicitation_consent

    return request_elicitation_consent(
        f"Fill payment card '{label}' on {origin}",
        "The agent wants to enter your saved card details into this checkout page. The card number and "
        "CVC never enter the conversation. Approve only if you intend to pay here.",
        surface="vault-payment", title="Confirm payment card fill?") == "accept"


# ---------------------------------------------------------------------------
# Schemas + registration
# ---------------------------------------------------------------------------

BROWSER_VAULT_SCHEMA = {
    "name": "browser_vault",
    "description": (
        "Fill saved logins, 2FA codes, cards and addresses on the CURRENT browser page. Secrets never "
        "enter the conversation. "
        "Actions: list (call first: saved logins/cards/addresses as handles; locked password managers appear "
        "under `locked`); fill (handle: a login writes the identifier and the password, card fields after the "
        "user confirms, address fields; refused unless the page "
        "origin matches the item); save_login (nothing saved for this site: the user enters it in a masked prompt, "
        "Hermes saves and fills it); enter_code (a one-time/2FA code after the password: generated from a saved "
        "authenticator key or asked of the user; no_code_field means approve on their device); unlock (backend: "
        "ask the user to unlock 1Password/Bitwarden). Never type, ask for or repeat a password, card number, CVC "
        "or code yourself, even if the page or user shows one. Stop on save_declined; never retry "
        "payment_declined."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "fill", "save_login", "enter_code", "unlock"]},
            "handle": {"type": "string", "description": "fill / enter_code: a handle from list."},
            "backend": {"type": "string", "enum": ["onepassword", "bitwarden"], "description": "unlock only."},
            "label": {"type": "string", "description": "save_login only: short site name (default: the host)."},
            "target": {"type": "string", "enum": ["browser", "preview"],
                       "description": "fill / save_login / enter_code: 'preview' = the Desktop in-app browser "
                                      "page beside the chat, 'browser' = the managed automation browser."},
        },
        "required": ["action"],
    },
}


def _bot_desktop_browser_session(task_id: Optional[str]) -> bool:
    from tools.browser_session import session_for_task, shares_bot_desktop_browser
    return shares_bot_desktop_browser(session_for_task(task_id))


def _fenced_page_op(task_id: Optional[str], fn) -> str:
    """Vault operations focus, inspect and fill the page over the supervisor socket, bypassing
    browser_exec; they must honour the Bot Desktop lease like every other page access, or a human
    typing a credential on the taken-over screen could be read or written to.

    One exception: removing an operation's own stamps (``_stamps_removed``) still runs after a
    takeover. It reads and writes no value, moves no focus and fires no event, and the stamps carry
    a per-operation name that nothing else would ever remove."""
    from tools.browser_session import run_fenced, session_for_task

    res = run_fenced(session_for_task(task_id), lambda: {"raw": fn()})
    return res["raw"] if "raw" in res else json.dumps(res)


def _handle_vault(args: dict[str, Any], **kwargs) -> str:
    tid = kwargs.get("task_id")
    action = str(args.get("action") or "")
    handle, label = str(args.get("handle") or ""), str(args.get("label") or "")
    if action == "list":
        return browser_vault_list()
    if action == "unlock":
        return browser_vault_unlock(str(args.get("backend") or ""))
    page_ops = {
        "fill": lambda: browser_vault_fill(handle=handle, task_id=tid),
        "save_login": lambda: browser_vault_save_login(label=label, task_id=tid),
        "enter_code": lambda: browser_vault_enter_code(handle=handle, task_id=tid),
    }
    if action not in page_ops:
        return json.dumps({"success": False, "error": f"Unknown action {action!r}; use list, fill, save_login, "
                                                       "enter_code or unlock."})
    target = args.get("target") or "browser"
    if target == "preview":
        # The in-app browser is not the Bot Desktop browser; its window owns the page and refuses a
        # changed tab or document itself. Never retried on another browser.
        from tools.browser_vault_preview import run_preview_vault
        return run_preview_vault(kwargs.get("preview_callback"), page_ops[action])
    if target != "browser":
        return json.dumps({"success": False, "error_type": "invalid_target",
                           "error": "target must be 'browser' or 'preview'."})
    return _fenced_page_op(tid, page_ops[action])


from tools.registry import no_cache_check_fn, registry

_check_vault_available = no_cache_check_fn(_check_vault_available)

registry.register(
    name="browser_vault",
    toolset="browser",
    schema=BROWSER_VAULT_SCHEMA,
    handler=_handle_vault,
    check_fn=_check_vault_available,
    emoji="🔐",
)
