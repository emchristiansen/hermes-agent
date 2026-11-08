"""The delivery-ledger bracket of a final reply (``gateway.delivery_ledger``), mixed into
``BasePlatformAdapter``: record the reply as owed before the send, finalize it from the result, and
keep a reply whose row could not be written owed until it is (t_034a540c: every reply is delivered at
least once; a duplicate is acceptable, a lost reply is not).

No imports from ``gateway.platforms.base`` (base imports this module).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Optional

from gateway.platforms.event import MessageEvent
from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter, SendResult

logger = logging.getLogger("gateway.platforms.base")

# A reply whose attachments (MEDIA files, image URLs, bare local files) are still owed is ledgered as the
# committed response itself behind this prefix, with its recipient (``owed_media_content``), not as its text:
# the retry consumer (``send_owed_row``) runs the adapter's own extraction and attachment delivery again, so
# a retry sends the file's bytes, never a literal ``MEDIA:`` path (DS-MEDIA-01). The ledger row and its spool
# file keep their schema; any other row is plain text, sent as before.
OWED_MEDIA_PREFIX = "\x1ehermes-owed-media/v1\x1e"


def owed_media_content(response: str, source) -> str:
    return OWED_MEDIA_PREFIX + json.dumps({"response": response, "source": source.to_dict()}, sort_keys=True)


def owed_media_payload(content: Any) -> Optional[dict]:
    """The owed response and recipient of an owed-media row; None for a text row."""
    if not isinstance(content, str) or not content.startswith(OWED_MEDIA_PREFIX):
        return None
    try:
        payload = json.loads(content[len(OWED_MEDIA_PREFIX):])
    except ValueError:
        logger.error("Owed-media row content is not readable; it is redelivered as text", exc_info=True)
        return None
    if (isinstance(payload, dict) and isinstance(payload.get("response"), str)
            and isinstance(payload.get("source"), dict)):
        return payload
    logger.error("Owed-media row content has no response or recipient; it is redelivered as text")
    return None


def failed_delivery(results: list) -> Optional[SendResult]:
    """The failure a set of send results reports, or None when every one was accepted: a refusal with a
    deadline (``flood_control:<seconds>``, the longest one) wins, so the ledger's retry honours it."""
    from gateway.delivery_ledger import flood_wait_seconds, is_flood_error
    failed = [result for result in results if not getattr(result, "success", False)]
    floods = [result for result in failed if is_flood_error(getattr(result, "error", None))]
    if floods:
        return max(floods, key=lambda result: flood_wait_seconds(result.error))
    return failed[0] if failed else None


async def send_owed_row(adapter: BasePlatformAdapter, row: dict, marker: str,
                        metadata: Optional[dict]) -> SendResult:
    """One redelivery of a claimed ledger row to its exact recipient (the row's chat and thread). A text row
    is sent as text, ``marker`` first. An owed-media row goes through the adapter's extraction and attachment
    delivery (no model or job runs again), the marker leading its text; it succeeds only when its text and
    every attachment were accepted. A raised or refused attachment keeps the row owed under that failure (a
    refusal keeps its deadline); a failure notice is not a delivery. Its text may arrive again: accepted."""
    payload = owed_media_payload(row["content"])
    if payload is None:
        return await adapter.send(chat_id=row["chat_id"], content=marker + row["content"], metadata=metadata)
    from gateway.platforms.base import SendResult
    from gateway.session import SessionSource
    source = replace(SessionSource.from_dict(payload["source"]), chat_id=str(row["chat_id"]),
                     thread_id=row.get("thread_id"))
    event = MessageEvent(text="", source=source)
    extracted = await adapter._extract_response_content(
        payload["response"], event, row.get("session_key") or "", is_ephemeral_response=False)
    if not (extracted.images or extracted.media_files or extracted.local_files):
        logger.error("Owed-media obligation %s: no attachment of its response can be found any more (removed "
                     "or no longer deliverable); only its text is redelivered", row["obligation_id"])
    results: list = []
    text = marker + extracted.text_content if extracted.text_content else marker.rstrip()
    if text:
        results.append(await adapter.send(chat_id=row["chat_id"], content=text, metadata=metadata))
    await adapter._deliver_attachments(event, extracted, metadata, anything_sent=bool(results),
                                       record_delivery=results.append)
    return failed_delivery(results) or (results[-1] if results else SendResult(success=True))


class DeliveryLedgerBracket:
    """The ledger bracket methods of ``BasePlatformAdapter`` (``self`` is the adapter)."""

    # Inline tries of an obligation write before the send goes ahead without it (a ledger failure never
    # blocks a send), and the capped backoff of the background persistence of a reply that is owed.
    _LEDGER_WRITE_RETRY_DELAYS = (0.1, 0.5)
    _LEDGER_PERSIST_BACKOFF_MAX_SECONDS = 60.0

    async def _record_delivery_obligation(
        self, event: MessageEvent, session_key: str, text_content: str,
        delivery_adapter: BasePlatformAdapter, is_ephemeral_response: bool) -> Optional[str]:
        """Ledger the final response BEFORE the send so a crash before platform ACK redelivers on
        next boot; skips slash-command and ephemeral replies. Returns the obligation id, or None
        (not ledgered). A write that still fails after ``_LEDGER_WRITE_RETRY_DELAYS`` never blocks
        the send: it flags ``event._delivery_ledger_failed`` so a failed send of this reply is
        persisted again until it is owed (``_owe_unledgered_reply``), never silently dropped."""
        if self._ledger_skips(event, is_ephemeral_response):
            return None
        try:
            from gateway.delivery_ledger import ledger_enabled, record_obligation
            if not await asyncio.to_thread(ledger_enabled):
                return None  # explicitly disabled by config: nothing is ledgered
            params = self._obligation_params(event, session_key, text_content, delivery_adapter)
        except Exception:
            # The ledger is unavailable, not disabled: the reply is owed like one whose write failed.
            logger.warning("delivery ledger unavailable before the final send; sending without it",
                           exc_info=True)
            event._delivery_ledger_failed = True
            return None
        for delay in (*self._LEDGER_WRITE_RETRY_DELAYS, None):
            try:
                # One write: 'attempting' from the start, so a failed second write can never leave a
                # sent reply looking unsent.
                await asyncio.to_thread(record_obligation, **params, state="attempting")
                return params["obligation_id"]
            except Exception:
                if delay is None:
                    logger.warning("delivery ledger record failed for %s; sending without it",
                                   params["obligation_id"], exc_info=True)
                    event._delivery_ledger_failed = True
                    return None
                await asyncio.sleep(delay)

    def _ledger_skips(self, event: MessageEvent, is_ephemeral_response: bool) -> bool:
        """Slash-command and ephemeral replies are never ledgered."""
        return is_ephemeral_response or str(event.text or "").lstrip().startswith(
            ("/", self.typed_command_prefix or "!"))

    def _may_carry_attachments(self, response: str) -> bool:
        """Whether a committed ``response`` whose extraction did not complete may carry attachments, judged by
        the adapter's own extractors before delivery-time validation. An extractor that raises counts as yes:
        the retry extracts again (``send_owed_row``)."""
        try:
            media, rest = self.extract_media(response)
            images, rest = self.extract_images(rest)
            local, _rest = self.extract_local_files(rest)
        except Exception:
            logger.warning("attachments of an owed reply could not be told apart; owed with them", exc_info=True)
            return True
        return bool(media or images or local)

    async def _owe_response_media(self, event: MessageEvent, session_key: str, response: str, error: str, *,
                                  gated: bool = False) -> None:
        """Owe the committed ``response`` with its attachments to the event's exact recipient
        (``owed_media_content``) through the owed-reply path (``_owe_unledgered_reply``: a ledger row, else
        its spool, then the retry timer; the turn's marker kept until that custody is durable). The caller
        sets ``event._attachments_owed`` first. ``gated``: not while the ledger is disabled by config, as for
        a live final send; a settled reply whose delivery raised is owed regardless, like its text
        (``session_ingress._owe_settled_reply``)."""
        if gated:
            try:
                from gateway.delivery_ledger import ledger_enabled
                if not await asyncio.to_thread(ledger_enabled):
                    return  # explicitly disabled by config: nothing is ledgered
            except Exception:
                logger.warning("delivery ledger unavailable; the owed attachments are recorded anyway",
                               exc_info=True)
        await self._owe_unledgered_reply(event, session_key, owed_media_content(response, event.source),
                                         self._final_delivery_adapter(event.source), error)

    async def _deliver_attachments_owed(
        self, event: MessageEvent, session_key: str, extracted: Any, metadata: dict[str, Any], *,
        anything_sent: bool, record_delivery: Callable, is_ephemeral_response: bool = False) -> None:
        """``_deliver_attachments`` keeping its attachments owed (DS-MEDIA-01): when one raised, or a send
        returned a failed result (a failure notice is no delivery), the whole committed response
        (``extracted.pre_extract``) is owed with them to the same recipient, under that failure: a refusal
        keeps its deadline. The retry resends its text too, a duplicate, which is accepted. Not for replies
        the ledger skips (``_ledger_skips``, or the ledger disabled by config)."""
        attachments: list = []

        def record(result) -> None:
            attachments.append(result)
            record_delivery(result)
        returned = False
        try:
            await self._deliver_attachments(event, extracted, metadata, anything_sent=anything_sent,
                                            record_delivery=record)
            returned = True
        finally:
            failure = failed_delivery(attachments)
            if ((failure is not None or not returned) and not self._ledger_skips(event, is_ephemeral_response)
                    and (extracted.images or extracted.media_files or extracted.local_files)):
                error = str(getattr(failure, "error", "") or "") or "attachment delivery raised"
                event._attachments_owed = True
                owe = self._owe_response_media(event, session_key, extracted.pre_extract, error, gated=True)
                if returned:
                    await owe  # durable before the caller releases the turn's marker
                else:
                    self._spawn_ledger_task(owe)  # may run under cancellation

    @staticmethod
    def _obligation_params(event: MessageEvent, session_key: str, text_content: str,
                           delivery_adapter: BasePlatformAdapter) -> dict:
        """The ledger row of this final reply: its exact recipient (platform, chat, thread, the
        transport bot's profile) and the exact text."""
        from gateway.delivery_ledger import compute_obligation_id
        source = event.source
        # ``ledger_message_id`` wins when set: a queued chain's final answers the last message
        # of the chain, not the event that opened it (see ``MessageEvent.ledger_message_id``).
        _ledger_id = getattr(event, "ledger_message_id", None)
        if _ledger_id is None:
            _ledger_id = getattr(event, "message_id", "")
        return dict(
            obligation_id=compute_obligation_id(session_key, str(_ledger_id or ""), text_content),
            session_key=session_key, platform=str(getattr(source.platform, "value", source.platform)),
            chat_id=source.chat_id, thread_id=getattr(source, "thread_id", None), content=text_content,
            adapter_profile=getattr(delivery_adapter, "_owner_profile", None))

    def _schedule_ledger_retry(self, event: MessageEvent, delivery_adapter: BasePlatformAdapter) -> None:
        """Arm the runner's redelivery timer for this bot identity (synchronous: safe in a ``finally``
        that a cancellation runs). The timer reads ``pending_retries``, failed and stranded rows alike."""
        schedule = getattr(self.gateway_runner, "_schedule_flood_redelivery", None)
        if callable(schedule):
            try:
                schedule(event.source.platform, profile=getattr(delivery_adapter, "_owner_profile", None))
            except Exception:
                logger.warning("delivery ledger retry timer not armed", exc_info=True)

    async def _owe_unledgered_reply(self, event: MessageEvent, session_key: str, text_content: str,
                                    delivery_adapter: BasePlatformAdapter, error: str) -> None:
        """A reply whose row could not be written before the send, and whose send then failed: write
        it now as owed (``failed``) and arm its retry. While the ledger refuses, spool the exact row
        outside ``state.db`` (``delivery_ledger.spool_owed_reply``), which then owns its crash recovery,
        and keep moving it into the ledger in the background. Only when the spool refuses too is the
        reply held in memory alone, with the turn's crash marker kept: reported as NOT durable."""
        event._reply_owed_unledgered = True  # _release_turn_marker keeps the crash marker meanwhile
        try:
            params = self._obligation_params(event, session_key, text_content, delivery_adapter)
        except Exception:
            logger.error("Final reply to %s cannot be recorded as owed (no ledger row could be built; "
                         "send failed: %s); its turn marker stays, so a restart resumes the turn",
                         getattr(event.source, "chat_id", "?"), error, exc_info=True)
            return
        token = (getattr(event, "_gateway_active_turn_token", None)
                 if getattr(event, "_turn_marker_handoff", False) else None)
        turn = getattr(event, "_gateway_active_turn_token", None)  # the producing turn, for the spool
        if await self._persist_owed_reply(params, error):
            await self._after_owed_reply_persisted(event, delivery_adapter, token)
            return
        spooled = await self._spool_owed_reply(params, error, turn)
        if spooled:
            logger.warning("Final reply %s to %s:%s: the ledger refused it (send failed: %s); spooled "
                           "durably, moved into the ledger once it accepts writes", params["obligation_id"],
                           params["platform"], params["chat_id"], error)
            await self._release_owed_marker(event, token)
        else:
            logger.error("Final reply %s to %s:%s is NOT durably owed (send failed: %s): the ledger and the "
                         "owed-reply spool both refused it; held in memory only and retried in the "
                         "background, its turn marker kept", params["obligation_id"], params["platform"],
                         params["chat_id"], error)

        async def _persist_until_owed() -> None:
            nonlocal spooled
            delay = self._LEDGER_WRITE_RETRY_DELAYS[-1]
            while True:
                await asyncio.sleep(delay)
                if spooled and await self._adopt_spooled_replies():
                    logger.warning("Final reply %s is in the ledger now; redelivery armed", params["obligation_id"])
                    return
                if not spooled and await self._persist_owed_reply(params, error):
                    logger.warning("Final reply %s is durably owed now; redelivery armed", params["obligation_id"])
                    await self._after_owed_reply_persisted(event, delivery_adapter, token)
                    return
                if not spooled and await self._spool_owed_reply(params, error, turn):
                    spooled = True
                    logger.warning("Final reply %s spooled durably", params["obligation_id"])
                    await self._release_owed_marker(event, token)
                delay = min(delay * 2, self._LEDGER_PERSIST_BACKOFF_MAX_SECONDS)
        self._spawn_ledger_task(_persist_until_owed())

    def _spawn_ledger_task(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    @staticmethod
    async def _persist_owed_reply(params: dict, error: str) -> bool:
        from gateway.delivery_ledger import record_obligation
        try:
            await asyncio.to_thread(record_obligation, **params, state="failed", last_error=error)
            return True
        except Exception:
            logger.debug("owed reply ledger write failed", exc_info=True)
            return False

    @staticmethod
    async def _spool_owed_reply(params: dict, error: str, turn_token: Optional[str]) -> bool:
        """Spool the row with the producing turn's marker token (``None`` when unknown), so crash recovery
        treats exactly that turn, and no later turn of the session, as delivered from the spool."""
        from gateway.delivery_ledger import spool_owed_reply
        try:
            await asyncio.to_thread(spool_owed_reply, **params, last_error=error,
                                    turn_token=turn_token)
            return True
        except Exception:
            logger.warning("owed reply spool write failed", exc_info=True)
            return False

    async def _adopt_spooled_replies(self) -> bool:
        """Move the spool into the ledger and arm the retry timer of every adopted row's bot; True once
        the whole spool is in. A partial adoption still arms the timers of the rows it moved."""
        from gateway.delivery_ledger import SpoolAdoptionIncomplete, adopt_spooled_replies
        complete = True
        try:
            adopted = await asyncio.to_thread(adopt_spooled_replies)
        except SpoolAdoptionIncomplete as incomplete:
            adopted, complete = incomplete.adopted, False
            logger.debug("owed reply spool only partly adopted", exc_info=True)
        except Exception:
            logger.debug("owed reply spool adoption failed", exc_info=True)
            return False
        schedule = getattr(self.gateway_runner, "_schedule_flood_redelivery", None)
        for platform, profile in {(r["platform"], r["adapter_profile"]) for r in adopted}:
            if callable(schedule):
                try:
                    schedule(platform, profile=profile)
                except Exception:
                    logger.warning("delivery ledger retry timer not armed", exc_info=True)
        return complete

    async def _release_owed_marker(self, event: MessageEvent, token: Optional[str]) -> None:
        """Durable custody of the owed reply exists now (ledger row or spool file): clear the crash
        marker this delivery kept (token-qualified: never a later turn's marker on a reused event), so
        a restart delivers the reply instead of re-running the turn."""
        event._reply_owed_unledgered = False
        if (token is not None and self.gateway_runner is not None
                and getattr(event, "_gateway_active_turn_token", None) == token):
            await self.gateway_runner._clear_durable_active_turn(event)

    async def _after_owed_reply_persisted(self, event: MessageEvent, delivery_adapter: BasePlatformAdapter,
                                          token: Optional[str]) -> None:
        """The ledger owns the reply now: arm its retry and clear the crash marker this delivery kept."""
        self._schedule_ledger_retry(event, delivery_adapter)
        await self._release_owed_marker(event, token)

    async def _finalize_delivery_obligation(
        self, obligation_id: str, result: Any, event: MessageEvent,
        delivery_adapter: BasePlatformAdapter, row: Optional[dict] = None) -> None:
        """Mark the ledger row delivered/failed (best-effort). On ``send_path_degraded`` with a
        replacement adapter live, trigger another redelivery sweep (the watcher's may have run
        before this failure landed; atomic claiming keeps it idempotent). On any other rejection arm
        the runner's timed redelivery, so the reply goes out once the flood penalty or the retry
        backoff has passed instead of waiting for the next restart (#91653). ``row`` is the obligation's
        ledger row (``_obligation_params``): a refusal the ledger cannot record is spooled with it."""
        try:
            from gateway.dead_targets import classify_dead_error
            from gateway.delivery_ledger import is_reconnect_only, mark_delivered, mark_failed
            if getattr(result, "success", False):
                if not await self._ledger_write(mark_delivered, obligation_id):
                    # Delivered, but the row still says 'attempting': keep recording it in the background.
                    # Until it lands the row is resent as stranded (a duplicate, accepted) by the runtime
                    # sweep or the next boot; it is never lost.
                    self._spawn_ledger_task(self._mark_delivered_until_recorded(obligation_id))
                return
            error, refused_at = str(getattr(result, "error", "") or ""), time.time()
            if not await self._ledger_write(mark_failed, obligation_id, error):
                # The row stays 'attempting' under this live process, but the platform's refusal is known:
                # keep its deadline (a flood wait is not lifted by the stranded grace) in this process,
                # spool it so a restart keeps it too, and keep trying to record it; the runtime sweep resends
                # the row once that deadline has passed. Arm the timer that runs that sweep (G4-REFUSAL-01).
                await self._keep_unrecorded_refusal(obligation_id, row, error, refused_at)
                self._schedule_ledger_retry(event, delivery_adapter)
                return
            if is_reconnect_only(error):
                redeliver = getattr(
                    self.gateway_runner, "_redeliver_failed_obligations_for_platform", None)
                live = self._final_delivery_adapter(event.source)
                if live is not delivery_adapter and callable(redeliver):
                    await redeliver(event.source.platform,
                                    profile=getattr(delivery_adapter, "_owner_profile", None))
            elif classify_dead_error(error) is None:  # a dead chat is never retried: no timer to wake
                schedule = getattr(self.gateway_runner, "_schedule_flood_redelivery", None)
                if callable(schedule):
                    schedule(event.source.platform,
                             profile=getattr(delivery_adapter, "_owner_profile", None))
        except Exception:
            # The row stays as it was ('attempting'): the runtime sweep resends it as stranded.
            logger.warning("delivery ledger update failed", exc_info=True)
            self._schedule_ledger_retry(event, delivery_adapter)

    async def _mark_delivered_until_recorded(self, obligation_id: str) -> None:
        from gateway.delivery_ledger import mark_delivered
        delay = self._LEDGER_WRITE_RETRY_DELAYS[-1]
        while not await self._ledger_write(mark_delivered, obligation_id):
            await asyncio.sleep(delay)
            delay = min(delay * 2, self._LEDGER_PERSIST_BACKOFF_MAX_SECONDS)
        logger.warning("delivery ledger: %s recorded delivered after retries", obligation_id)

    async def _keep_unrecorded_refusal(self, obligation_id: str, row: Optional[dict], error: str,
                                       refused_at: float) -> None:
        """Keep a refusal the ledger could not record (``delivery_ledger.keep_unrecorded_refusal``) and keep
        recording it in the background."""
        from gateway.delivery_ledger import (
            keep_unrecorded_refusal, note_unrecorded_refusal, record_refusal_until_recorded)
        if row is None:  # no row to spool: the wait is still kept in this process
            await asyncio.to_thread(note_unrecorded_refusal, obligation_id, error, refused_at)
            logger.error("Final reply %s: the platform refused it (%s) and the ledger did not record that; "
                         "its wait is kept in this process only", obligation_id, error)
            spooled = False
        else:
            spooled = await asyncio.to_thread(keep_unrecorded_refusal, row, error, refused_at)
        self._spawn_ledger_task(record_refusal_until_recorded(
            obligation_id, spooled, first_delay=self._LEDGER_WRITE_RETRY_DELAYS[-1],
            max_delay=self._LEDGER_PERSIST_BACKOFF_MAX_SECONDS, row=row, error=error, refused_at=refused_at))

    async def _ledger_write(self, fn: Callable, *args) -> bool:
        """``fn(*args)`` off-loop with the inline retries of ``_LEDGER_WRITE_RETRY_DELAYS``; False
        (logged) when it still fails."""
        for delay in (*self._LEDGER_WRITE_RETRY_DELAYS, None):
            try:
                await asyncio.to_thread(fn, *args)
                return True
            except Exception:
                if delay is None:
                    logger.warning("delivery ledger %s failed for %s", getattr(fn, "__name__", fn),
                                   args[0] if args else "", exc_info=True)
                    return False
                await asyncio.sleep(delay)

    async def send_final_ledgered(
        self, event: MessageEvent, session_key: str, text_content: str, metadata: dict[str, Any], *,
        reply_to: Optional[str], is_ephemeral_response: bool = False,
    ) -> tuple[SendResult, BasePlatformAdapter]:
        """The delivery-ledger bracket every final text goes through, on the CURRENT transport
        (a reconnect may have replaced this adapter): record the obligation before the send,
        send with retry, finalize from the result — so a refused final (flood control, a dead
        transport) leaves a ledger row the boot sweep / runtime redelivery can act on. ``event``
        supplies the source and the ledger identity (``ledger_message_id`` or ``message_id``).
        Returns the result with the adapter that sent it: that adapter owns ``result.message_id``
        (an ephemeral delete must go to the same transport)."""
        delivery_adapter = self._final_delivery_adapter(event.source)
        logger.info("[%s] Sending response (%d chars) to %s", delivery_adapter.name,
                    len(text_content), event.source.chat_id)
        from gateway.delivery_ledger import in_flight
        event._delivery_ledger_failed = False
        obligation_id = await self._record_delivery_obligation(
            event, session_key, text_content, delivery_adapter, is_ephemeral_response)
        # Custody of this reply from here on (``session_ingress.deliver_settled`` reads it after a raise).
        event._ledgered_obligation_id = obligation_id
        if obligation_id is not None:
            await self._release_turn_marker(event)  # the ledger now owns the crash recovery
        unledgered = obligation_id is None and getattr(event, "_delivery_ledger_failed", False)
        spooled = await self._spool_before_send(event, session_key, text_content, delivery_adapter) \
            if unledgered else None
        event._reply_spooled = spooled is not None
        result = None
        try:
            with in_flight(obligation_id):
                result = await delivery_adapter._send_with_retry(
                    chat_id=event.source.chat_id, content=text_content, reply_to=reply_to, metadata=metadata)
        finally:
            if result is None:
                # The send raised or was cancelled: its outcome is unknown, so the reply is still owed.
                # A ledgered row stays 'attempting' and the timer resends it as stranded; an unledgered
                # one is persisted now (``_owe_unledgered_reply``, spawned: this may run under cancel).
                if obligation_id is not None:
                    self._schedule_ledger_retry(event, delivery_adapter)
                elif unledgered:
                    self._spawn_ledger_task(self._owe_unledgered_reply(
                        event, session_key, text_content, delivery_adapter, "send raised"))
        stop_reply_clock(delivery_adapter, event.source.chat_id, result)
        if obligation_id is not None:
            await self._finalize_delivery_obligation(
                obligation_id, result, event, delivery_adapter,
                self._obligation_params(event, session_key, text_content, delivery_adapter))
        elif unledgered and not getattr(result, "success", False):
            await self._owe_unledgered_reply(event, session_key, text_content, delivery_adapter,
                                             str(getattr(result, "error", "") or "send failed"))
        elif spooled is not None:
            await self._unspool_sent_reply(spooled)
        return result, delivery_adapter

    async def _spool_before_send(self, event: MessageEvent, session_key: str, text_content: str,
                                 delivery_adapter: BasePlatformAdapter) -> Optional[str]:
        """The ledger refused this reply's row: spool the exact row (``delivery_ledger.spool_owed_reply``)
        BEFORE the send, so a process death during the send leaves it durably owed -- the next boot
        redelivers these bytes, never a fresh answer -- and release the turn's crash marker, which the
        spool now replaces. The obligation id, or None when it could not be spooled (the marker then
        stays, as before). A sent reply is unspooled; if that fails it may be sent once more."""
        try:
            params = self._obligation_params(event, session_key, text_content, delivery_adapter)
        except Exception:
            logger.warning("Final reply to %s: no owed-reply row could be built before the send",
                           getattr(event.source, "chat_id", "?"), exc_info=True)
            return None
        if not await self._spool_owed_reply(params, "the ledger refused the row before the send",
                                           getattr(event, "_gateway_active_turn_token", None)):
            return None
        await self._release_turn_marker(event)
        return params["obligation_id"]

    @staticmethod
    async def _unspool_sent_reply(obligation_id: str) -> None:
        from gateway.delivery_ledger import unspool_owed_reply
        try:
            await asyncio.to_thread(unspool_owed_reply, obligation_id)
        except Exception:
            logger.warning("Final reply %s was sent but stays spooled: a restart may send it again",
                           obligation_id, exc_info=True)
