"""Crash-left turn recovery for GatewayRunner: what a turn the dead process left marked still owes.

Split out of ``gateway/run_startup.py``; bound onto ``GatewayRunner`` through ``GatewayStartupMixin``.
A marked turn whose final reply is already in the transcript is owed delivery (ledgered, or spooled
while the ledger refuses), never a fresh answer; any other marked turn resumes once.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import nullcontext
from typing import Optional

from gateway.run_shutdown import _log_suppressed

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


class GatewayCrashRecoveryMixin:
    async def _recover_unclean_sessions(self) -> tuple[int, int]:
        """Recover only the turns the dead process left marked: one whose reply is already in the
        transcript is owed delivery, not a new answer; any other resumes once. An unmarked session
        finished its turn (the marker is held until the reply is ledgered), so nothing re-runs it —
        the old 120 s recency sweep re-answered every recently active chat. Returns (resumed,
        ledgered)."""
        from gateway.run import _float_env
        resumed = ledgered = 0
        max_age = max(60 * 60, int(max(1.0, _float_env("HERMES_AGENT_TIMEOUT", 1800)) * 2))
        with _log_suppressed(logging.WARNING, "Crash-left reply recovery on startup failed: %s"):
            ledgered = await self._ledger_crash_left_replies(max_age)
        with _log_suppressed(logging.WARNING, "Exact active-turn recovery on startup failed: %s"):
            resumed = await self.async_session_store.recover_interrupted_turns(max_age_seconds=max_age)
        return resumed, ledgered

    async def _ledger_crash_left_replies(self, max_age_seconds: int) -> int:
        """Settle every marked turn whose final reply was persisted and clear its marker, so
        auto-resume does not regenerate it: a reply live delivery would have suppressed is owed
        nothing, any other goes to the delivery ledger for the boot sweep. Without the ledger a
        presentable reply stays marked and resumes."""
        from gateway.delivery_ledger import (
            compute_obligation_id, ledger_enabled, record_crash_left_reply, spool_owed_reply, spooled_turns)
        ledger_on = await asyncio.to_thread(ledger_enabled)
        try:  # a turn whose reply waits in the owed-reply spool is delivered from there: never re-run it
            spooled = await asyncio.to_thread(spooled_turns)
        except Exception:
            logger.warning("owed-reply spool unreadable during crash recovery", exc_info=True)
            spooled = set()
        cutoff = time.time() - max_age_seconds  # older markers are cleared, never acted on
        with self.session_store._lock:
            self.session_store._ensure_loaded_locked()
            marked = [
                (e.session_key, e.session_id, e.active_turn_token, e.active_turn_started_at, e.origin,
                 e.transport_profile)
                for e in self.session_store._entries.values()
                if e.active_turn_token and e.active_turn_started_at and e.origin and not e.suspended
            ]
        ledgered, spooled_now = 0, False
        for key, session_id, token, started_at, origin, profile in marked:
            started = started_at.timestamp()  # aware UTC marker; a pre-upgrade naive one reads as local
            if started < cutoff:
                continue
            # Only the exact spooled turn (G4-STARTUP-01): an older turn's spooled reply in this session
            # must not suppress recovery of this turn's own reply from the transcript.
            if (key, token) in spooled:
                await self.async_session_store.clear_turn_active(key, token)
                continue
            text = self._crash_left_reply(await self.async_session_store.load_transcript(session_id),
                                          started, origin)
            if text is None or (text and not ledger_on):
                continue  # no final reply to deliver: the turn resumes
            if text:
                row = dict(obligation_id=compute_obligation_id(key, f"crash:{token}", text), session_key=key,
                           platform=str(getattr(origin.platform, "value", origin.platform)), chat_id=origin.chat_id,
                           thread_id=origin.thread_id, content=text, adapter_profile=profile)
                try:
                    await asyncio.to_thread(record_crash_left_reply, **row, since=started)
                except Exception:
                    # The store refused it (one refusal must not keep the others from being ledgered):
                    # spool the exact persisted reply instead, which then owns its delivery, so the
                    # turn is not re-run for a fresh answer. Only if the spool refuses too does the
                    # marker stay, so the turn resumes rather than the reply being dropped.
                    try:
                        await asyncio.to_thread(spool_owed_reply, **row, turn_token=token,
                                                last_error="crash-left reply: the ledger refused it at boot")
                    except Exception:
                        logger.warning("crash-left reply of %s neither ledgered nor spooled; its turn stays "
                                       "marked to resume", key, exc_info=True)
                        continue
                    logger.warning("crash-left reply of %s spooled (the ledger refused it); it is delivered "
                                   "from the spool, the turn is not re-run", key, exc_info=True)
                    spooled_now = True
            if await self.async_session_store.clear_turn_active(key, token) and text:
                ledgered += 1
        if spooled_now:
            await self._adopt_owed_reply_spool()  # into the ledger now or once it accepts writes
        return ledgered

    def _crash_left_reply(self, history: list, started: float, origin) -> Optional[str]:
        """What a crash-left turn owes, judged as live delivery would have: ``None`` when it never
        persisted a final reply after *started*; ``""`` when nothing would have been presented (a
        silence marker on a machinery turn or on a turn the adapter reported as not addressed to the
        bot, a muted diagnostic wake); else the text to send, with any other bare silence marker
        replaced by the same notice the live path sends."""
        from gateway.platforms.base import _strip_media_directives
        from gateway.response_filters import (
            is_intentional_silence_response, is_machinery_display_kind, silence_allowed,
        )
        from gateway.run import _sanitize_gateway_final_response
        from gateway.run_turn import _unexpected_silence_reply
        from gateway.warning_notifications import diagnostic_turn_muted
        from hermes_cli.timefmt import coerce_epoch
        visible = [m for m in history if m.get("role") not in ("session_meta", "system")]
        last = visible[-1] if visible else {}
        if (last.get("role") != "assistant" or last.get("tool_calls") or not isinstance(last.get("content"), str)
                or (coerce_epoch(last.get("timestamp")) or 0) < started):
            return None
        prompt = next((m for m in reversed(visible) if m.get("role") == "user"), {})
        if is_machinery_display_kind(prompt.get("display_kind")):
            try:  # the owning profile's display policy, as the adapter reads it at delivery
                scope = self._media_delivery_scope_for_source(origin)
            except Exception:
                logger.debug("Crash-left reply: no routed scope for %s", origin.chat_id, exc_info=True)
                scope = nullcontext()
            with scope:
                if diagnostic_turn_muted(prompt.get("display_metadata"), origin.platform):
                    return ""
        if is_intentional_silence_response(last["content"]):
            silent_ok = silence_allowed(
                prompt.get("display_kind"), (prompt.get("display_metadata") or {}).get("reply_expected"))
            return "" if silent_ok else _unexpected_silence_reply()
        return _strip_media_directives(_sanitize_gateway_final_response(origin.platform, last["content"])).strip() or None
