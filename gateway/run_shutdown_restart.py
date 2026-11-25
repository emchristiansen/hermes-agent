"""Restart drain and preserving-stop orchestration for GatewayRunner."""

import asyncio
import logging
import uuid
from contextvars import Context

from gateway.config import Platform
from gateway.run_runtime import managed_turn_count

logger = logging.getLogger("gateway.run")


class GatewayRestartMixin:
    async def _await_active_work_before_restart(self) -> bool:
        """Wait for in-flight work before ``stop()`` so the requesting turn isn't force-interrupted.

        Wedged turns are excluded from waiting but still prevent a preserving restart.
        Restart-safe external cron work may outlive the gateway.
        Return True only when no other work remains; return False on an expired wait.
        """
        active = self._active_work_count()
        if active <= 0:
            return True
        if self._awaitable_work_count() <= 0:
            if active == self._restart_safe_cron_count():
                logger.info("Restart proceeding with only restart-safe external cron work")
                return True
            logger.warning(
                "Restart requested with %d active work unit(s), none awaitable "
                "(%d wedged past the inactivity timeout, %d in restart-safe external cron "
                "workers that outlive this process); drain is incomplete", active,
                self._wedged_agent_count(), self._restart_safe_cron_count(),
            )
            return False
        timeout = float(getattr(self, "_restart_after_turn_timeout", 0.0) or 0.0)
        if timeout <= 0:
            logger.info(
                "Restart requested with %d active work unit(s); "
                "restart_after_turn_timeout=0 — drain is incomplete", active,
            )
            return False
        logger.info(
            "Restart requested with %d active work unit(s); "
            "deferring stop() until they finish (cap=%.0fs) so in-flight "
            "turns are not amputated (#77184)", active, timeout,
        )
        self._scale_to_zero_status("draining", "restart wait: status mark failed")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        last_status_at = 0.0
        while self._awaitable_work_count() > 0:
            now = loop.time()
            if now >= deadline:
                logger.warning(
                    "Restart after-turn wait timed out after %.0fs with %d "
                    "still active; drain is incomplete (#77184)",
                    timeout, self._active_work_count(),
                )
                return False
            if (now - last_status_at) >= 30.0:
                logger.info(
                    "Restart deferred: waiting on %d active work unit(s) "
                    "(%d wedged and excluded, %d restart-safe and excluded; "
                    "%.0fs remaining before the drain deadline): %s",
                    self._awaitable_work_count(), self._wedged_agent_count(),
                    self._restart_safe_cron_count(), deadline - now,
                    self._describe_active_work(),
                )
                self._scale_to_zero_status("draining", "restart wait: status mark failed")
                last_status_at = now
            await asyncio.sleep(0.1)
        active = self._active_work_count()
        if active > 0:
            if active == self._restart_safe_cron_count():
                logger.info("Restart wait complete with only restart-safe external cron work")
                return True
            logger.warning(
                "Restart deferred wait: %d excluded work unit(s) remain "
                "(%d wedged, %d restart-safe external cron); drain is incomplete",
                self._active_work_count(), self._wedged_agent_count(),
                self._restart_safe_cron_count(),
            )
            return False
        logger.info("Restart deferred wait complete — active work drained; proceeding to stop()")
        return True

    def _preserving_restart_fence(self):
        """Acquire the admission fence and fail closed on unreadable work state."""
        retirement = None
        owner = None
        try:
            from cron.scheduler import get_restart_wait_cron_counts
            from gateway.platforms.api_server_runs import api_worker_live_count
            from hermes_cli.backend_retirement import retirement
            owner = retirement.try_quiesce()
            if owner is None:
                return False, retirement, None
            cron_count = self._running_cron_job_count()
            cron = get_restart_wait_cron_counts()
            api = self.adapters.get(Platform.API_SERVER)
            api_count = api.active_agent_work_count_strict() if api is not None else 0
            unsafe = (self._running_agent_count() + managed_turn_count(self)
                      + self._active_deferred_agent_worker_count() + api_count + api_worker_live_count())
            safe = not (unsafe or cron["awaitable"] or cron["wedged"]
                        or cron_count > cron["restart_safe"])
            return safe, retirement, owner
        except Exception:  # health: allow BLE001 -- unreadable state refuses stop and releases any fence
            logger.exception("Restart cancelled: active work state is unavailable")
            return False, retirement, owner

    def _rollback_preserving_restart(self):
        from gateway.drain_control import RESTART_WAIT_REASON, drain_requested
        logger.warning("Restart cancelled: active work did not drain; preserving the current owner")
        self._preserving_restart["state"] = "rolling_back"
        self._restart_requested = False
        self._restart_detached = False
        self._restart_via_service = False
        self._restart_task_started = False
        try:
            try:
                self._api_server_hook("clear_shutdown_requested")
            finally:
                descriptor = getattr(self, "session_runtime_descriptor", None)
                if descriptor is not None and descriptor.get("drain_reason") == RESTART_WAIT_REASON:
                    del descriptor["drain_reason"]
                if self._running:
                    if drain_requested():
                        self._enter_external_drain()
                    self._draining = False
                    if not self._external_drain_active:
                        self._scale_to_zero_status(self._serving_state(), "restart abort: status restore failed")
                        from gateway.session_authorities import serving_authorities
                        for authority in serving_authorities(self):
                            authority.wake_drain_paused()
        except BaseException:
            self._preserving_restart["state"] = "rollback_failed"
            raise
        self._preserving_restart["state"] = "aborted"

    def request_restart(self, *, detached: bool = False, via_service: bool = False,
                        preserve_active: bool = False) -> bool:
        if detached and preserve_active:
            # The existing detached watcher forces a restart after its deadline even if this
            # owner is still alive, so it cannot implement the preserving contract.
            logger.warning("Preserving detached restart is unavailable with the forceful watcher")
            return False
        if self._restart_task_started:
            return False
        if preserve_active:
            self._preserving_restart = {"attempt_id": uuid.uuid4().hex, "state": "waiting"}
        self._restart_requested = True
        self._restart_detached = detached
        self._restart_via_service = via_service
        self._restart_task_started = True
        # Refuse new turns; keep ``_running`` True so the active turn can still deliver its final response.
        self._draining = True
        from gateway.drain_control import open_restart_wait
        startup_error = None
        try:
            open_restart_wait(self)  # clients may still answer a turn parked on approval/clarify (#139041)
        except Exception as exc:  # health: allow BLE001 -- cleanup then re-raise the original error
            if not preserve_active:
                raise
            startup_error = exc
        # The restart's after-turn wait is a drain window too: pollers of GET /v1/runs/{id} must see
        # the boundary from the moment new turns are refused, not only once stop() begins (#115133).
        if preserve_active and startup_error is None:
            try:
                self._api_server_hook("mark_shutdown_requested")
            except Exception as exc:  # health: allow BLE001 -- cleanup then re-raise the original error
                startup_error = exc
        elif not preserve_active:
            self._mark_api_runs_shutdown_requested()

        async def _run_restart() -> None:
            quiesce_owner = None
            retirement = None
            wait_error = None
            try:
                if startup_error is not None:
                    raise startup_error
                drained = await self._await_active_work_before_restart()
                if drained and preserve_active:
                    # Let the initiating control response leave before the final safety check.
                    await asyncio.sleep(0.05)
            except BaseException as exc:
                if not preserve_active:
                    raise
                wait_error = exc
                drained = False
            if drained and preserve_active:
                drained, retirement, quiesce_owner = self._preserving_restart_fence()
            if not drained and preserve_active:
                try:
                    self._rollback_preserving_restart()
                finally:
                    if quiesce_owner is not None:
                        retirement.release_quiesce(quiesce_owner)
                if wait_error is not None:
                    raise wait_error
                return
            if not drained:
                logger.warning("Restart drain did not complete; proceeding under the legacy force-stop policy")
            # Detached helper only AFTER the after-turn wait, or its drain_timeout+5 deadline fires mid-turn.
            if detached:
                from gateway.run_shutdown import _log_suppressed
                with _log_suppressed(logging.ERROR, "Failed to launch detached gateway restart helper: %s"):
                    await self._launch_detached_restart_command()
            if not preserve_active:
                await asyncio.sleep(0.05)
            else:
                self._preserving_restart["state"] = "stopping"
            try:
                await self.stop(restart=True, detached_restart=detached, service_restart=via_service)
            except BaseException:
                if preserve_active:
                    self._preserving_restart["state"] = "stop_failed"
                raise
            finally:
                if quiesce_owner is not None:
                    retirement.release_quiesce(quiesce_owner)

        # NOT in _background_tasks: _stop_impl cancels those, which would cancel _run_restart while it
        # awaits _stop_task and skip _shutdown_event.set() / _exit_code = 75 (#12875). We still hold a strong reference in
        # self._restart_task: a bare asyncio.create_task() keeps only a weak reference, so the event loop
        # may garbage-collect a still-pending task mid-flight. The cancel loop in _stop_impl explicitly
        # skips _restart_task for the same reason it skips _stop_task.
        # Empty Context: /restart is handled inside the requester's profile scope, and a copied context
        # would run the HOST restart as that profile (watcher HERMES_HOME, stop()'s flushes).
        self._restart_task = Context().run(lambda: asyncio.create_task(_run_restart()))
        return True

