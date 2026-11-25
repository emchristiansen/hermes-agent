import asyncio
import subprocess
import threading
import time
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from agent.i18n import t
from gateway.platforms.event import MessageEvent, MessageType
from gateway.restart import (
    DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT,
)
from gateway.session import SessionEntry, build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source


@pytest.mark.asyncio
async def test_restart_abort_releases_drain_even_when_api_marker_rollback_fails(monkeypatch):
    runner, _adapter = make_restart_runner()
    runner._running = True
    runner._restart_after_turn_timeout = 0
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    runner.stop = AsyncMock()
    original = runner._api_server_hook

    def fail_rollback(name, *args):
        if name == "clear_shutdown_requested":
            raise RuntimeError("rollback failed")
        return original(name, *args)

    monkeypatch.setattr(runner, "_api_server_hook", fail_rollback)
    assert runner.request_restart(preserve_active=True)
    with pytest.raises(RuntimeError, match="rollback failed"):
        await runner._restart_task
    assert runner._preserving_restart["state"] == "rollback_failed"
    runner.stop.assert_not_awaited()
    assert runner._running and not runner._draining and not runner._restart_requested


@pytest.mark.asyncio
async def test_restart_command_while_busy_requests_drain_without_interrupt(monkeypatch):
    # Ensure INVOCATION_ID is NOT set — systemd sets this in service mode,
    # which changes the restart call signature.
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.delenv("XPC_SERVICE_NAME", raising=False)
    monkeypatch.delenv("HERMES_S6_SUPERVISED_CHILD", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_EXTERNAL_SUPERVISOR", raising=False)
    # Hermeticity: neutralize the real container probe (see
    # test_restart_service_detection.py) — /.dockerenv on a containerized CI
    # runner would otherwise route via_service=True under this test.
    monkeypatch.setattr(
        "gateway.restart.is_container_restart_context", lambda: False
    )
    runner, _adapter = make_restart_runner()
    runner.request_restart = MagicMock(return_value=True)
    event = MessageEvent(
        text="/restart",
        message_type=MessageType.TEXT,
        source=make_restart_source(),
        message_id="m1",
    )
    session_key = build_session_key(event.source)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    result = await runner._handle_message(event)

    expected = t("gateway.draining", count=1)
    assert result == expected
    # Guard against the silent-degradation regression in #22266: if the i18n
    # catalog cannot be resolved (e.g. workers losing the locales path)
    # then ``t("gateway.draining", count=1)`` returns the bare key
    # ``"gateway.draining"`` instead of the formatted English string, and both
    # sides of the equality above would still match. Assert on the catalog
    # output explicitly so a broken locale resolution fails loudly here.
    assert expected != "gateway.draining"
    assert "Draining" in expected and "1" in expected
    running_agent.interrupt.assert_not_called()
    runner.request_restart.assert_called_once_with(detached=True, via_service=False)


def test_load_busy_text_mode_follows_input_mode_and_honors_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_TEXT_MODE", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_INPUT_MODE", raising=False)

    # No knobs set → follows busy_input_mode, which defaults to interrupt.
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "interrupt"

    # busy_input_mode=queue propagates to text handling (single source of truth).
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: queue\n", encoding="utf-8"
    )
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Legacy explicit busy_text_mode still wins for backward compat.
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: interrupt\n  busy_text_mode: queue\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Legacy env override wins too.
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: interrupt\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_TEXT_MODE", "queue")
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Bogus legacy value is ignored → falls through to busy_input_mode (interrupt).
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_TEXT_MODE", "bogus")
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "interrupt"


def test_load_signal_interrupt_grace_timeout_from_typed_config(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: 0.25\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout() == 0.25

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: 0\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout() == 0.0

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: .inf\n",
        encoding="utf-8",
    )
    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: invalid\n",
        encoding="utf-8",
    )
    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )


@pytest.mark.asyncio
async def test_request_restart_is_idempotent():
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()

    # _run_restart is held on self._restart_task and is intentionally NOT in
    # _background_tasks, so _stop_impl's cancel loop can't abort it mid-await
    # (see #12875).
    assert runner.request_restart(detached=True, via_service=False) is True
    assert runner._restart_task is not None
    assert runner._restart_task not in runner._background_tasks
    assert runner.request_restart(detached=True, via_service=False) is False
    # In-band restart marks draining immediately so new turns are refused
    # while any after-turn wait runs (#77184).
    assert runner._draining is True

    await runner._restart_task

    runner._launch_detached_restart_command.assert_awaited_once_with()
    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=True, service_restart=False
    )


@pytest.mark.asyncio
async def test_request_restart_defers_stop_until_active_turn_finishes():
    """Regression for #77184: requesting turn must not enter the drain set."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    runner._restart_after_turn_timeout = 5.0
    session_key = "agent:main:telegram:dm:123"
    runner._running_agents[session_key] = MagicMock()

    assert runner.request_restart(detached=False, via_service=True) is True
    assert runner._draining is True

    # While the requesting turn is still active, stop() must not run.
    await asyncio.sleep(0.25)
    runner.stop.assert_not_awaited()
    assert session_key in runner._running_agents

    # Turn finishes → restart proceeds immediately (drain set empty).
    del runner._running_agents[session_key]
    await runner._restart_task

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )
    # Detached helper is only for the non-service path.
    runner._launch_detached_restart_command.assert_not_awaited()


def test_restart_wait_distinguishes_safe_external_work_from_wedged_work():
    async def exercise():
        runner, _adapter = make_restart_runner()
        runner._active_work_count = MagicMock(return_value=1)
        runner._awaitable_work_count = MagicMock(return_value=0)
        runner._restart_safe_cron_count = MagicMock(return_value=1)
        assert await runner._await_active_work_before_restart() is True
        runner._restart_safe_cron_count.return_value = 0
        runner._wedged_agent_count = MagicMock(return_value=1)
        assert await runner._await_active_work_before_restart() is False

    asyncio.run(exercise())


def test_aborted_restart_preserves_external_drain_until_released(monkeypatch):
    async def exercise():
        runner, _adapter = make_restart_runner()
        runner._running = True
        runner._external_drain_active = True
        runner._update_runtime_status = MagicMock()
        runner._await_active_work_before_restart = AsyncMock(return_value=False)
        monkeypatch.setattr("gateway.drain_control.drain_requested", lambda: True)
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        assert runner._external_drain_active
        assert not runner._draining
        runner._exit_external_drain()
        assert not runner._external_drain_active
        runner._update_runtime_status.assert_called_with(runner._serving_state())

    asyncio.run(exercise())


def test_restart_expired_drain_preserves_live_work_and_reopens_admission():
    async def exercise():
        runner, _adapter = make_restart_runner()
        runner.stop = AsyncMock()
        runner._launch_detached_restart_command = AsyncMock()
        runner._scale_to_zero_status = MagicMock()
        runner._restart_after_turn_timeout = 0.01
        runner._running_agents["agent:main:telegram:dm:1"] = _live_agent()

        assert runner.request_restart(detached=False, via_service=True, preserve_active=True)
        await runner._restart_task

        runner.stop.assert_not_awaited()
        runner._launch_detached_restart_command.assert_not_awaited()
        assert not runner._draining
        assert not runner._restart_requested
        assert not runner._restart_task_started
        assert runner._running_agents
        assert runner._scale_to_zero_status.call_args.args[0] == runner._serving_state()

    asyncio.run(exercise())


@pytest.mark.asyncio
async def test_preserving_restart_with_zero_wait_does_not_stop_active_work():
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 0
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    assert runner.request_restart(via_service=True, preserve_active=True)
    await runner._restart_task
    runner.stop.assert_not_awaited()
    assert runner._running and not runner._draining


@pytest.mark.asyncio
async def test_preserving_restart_refuses_unreadable_api_work_count():
    from gateway.config import Platform
    runner, _adapter = make_restart_runner()
    broken = MagicMock()
    broken.active_agent_work_count.side_effect = RuntimeError("unavailable")
    broken.active_agent_work_count_strict.side_effect = RuntimeError("unavailable")
    runner.adapters[Platform.API_SERVER] = broken
    runner.stop = AsyncMock()
    assert runner.request_restart(preserve_active=True)
    await runner._restart_task
    runner.stop.assert_not_awaited()
    assert runner._running and not runner._draining


@pytest.mark.asyncio
async def test_preserving_restart_rechecks_work_after_yield_before_stop(monkeypatch):
    from gateway.config import Platform
    runner, _adapter = make_restart_runner()
    api = MagicMock()
    api.active_agent_work_count.return_value = 0
    api.active_agent_work_count_strict.return_value = 0
    runner.adapters[Platform.API_SERVER] = api
    runner.stop = AsyncMock()
    yielded, resume = asyncio.Event(), asyncio.Event()
    real_sleep = asyncio.sleep

    async def hold_stop_delay(delay):
        if delay == 0.05:
            yielded.set()
            await resume.wait()
        else:
            await real_sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", hold_stop_delay)
    assert runner.request_restart(preserve_active=True)
    await asyncio.wait_for(yielded.wait(), 10)
    api.active_agent_work_count_strict.return_value = 1
    resume.set()
    await asyncio.wait_for(runner._restart_task, 10)
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_detached_restart_does_not_arm_forceful_watcher():
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    assert not runner.request_restart(detached=True, preserve_active=True)
    assert not runner._restart_requested and not runner._draining
    runner._launch_detached_restart_command.assert_not_awaited()
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_restart_refuses_unreadable_cron_work_count(monkeypatch):
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    monkeypatch.setattr(runner, "_running_cron_job_count", MagicMock(side_effect=RuntimeError("unavailable")))
    assert runner.request_restart(preserve_active=True)
    await runner._restart_task
    runner.stop.assert_not_awaited()
    assert runner._running and not runner._draining


@pytest.mark.asyncio
async def test_preserving_restart_detects_profile_scoped_cron_after_wait(monkeypatch):
    from cron import scheduler
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    monkeypatch.setattr(runner, "_await_active_work_before_restart", AsyncMock(return_value=True))
    monkeypatch.setattr(runner, "_running_cron_job_count", lambda: 1)
    monkeypatch.setattr(runner, "_restart_safe_cron_count", lambda: 1)
    monkeypatch.setattr(scheduler, "get_restart_wait_cron_counts",
                        lambda: {"awaitable": 1, "wedged": 0, "restart_safe": 1})
    assert runner.request_restart(preserve_active=True)
    await runner._restart_task
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_restart_attempts_have_distinct_outcomes():
    runner, _adapter = make_restart_runner()
    runner._restart_after_turn_timeout = 0
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    runner.stop = AsyncMock()
    assert runner.request_restart(preserve_active=True)
    first_id = runner._preserving_restart["attempt_id"]
    assert not runner.request_restart(preserve_active=True)
    assert runner._preserving_restart["attempt_id"] == first_id
    await runner._restart_task
    assert runner._preserving_restart == {"attempt_id": first_id, "state": "aborted"}
    assert runner.request_restart(preserve_active=True)
    second_id = runner._preserving_restart["attempt_id"]
    assert second_id != first_id
    await runner._restart_task
    assert runner._preserving_restart == {"attempt_id": second_id, "state": "aborted"}
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_restart_refuses_an_admitted_dispatch_in_progress():
    from hermes_cli.backend_retirement import retirement
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    with retirement.work() as admitted:
        assert admitted
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_not_awaited()
    assert not runner._draining


@pytest.mark.asyncio
async def test_preserving_restart_refuses_an_inflight_cron_tick(monkeypatch):
    from cron import scheduler_tick
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    entered, release = threading.Event(), threading.Event()

    def held_tick(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return 0

    monkeypatch.setattr(scheduler_tick, "_tick_admitted", held_tick)
    tick = asyncio.create_task(asyncio.to_thread(scheduler_tick.tick))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_not_awaited()
    finally:
        release.set()
        await tick


@pytest.mark.asyncio
async def test_preserving_stop_fences_new_retirement_admissions():
    from hermes_cli.backend_retirement import retirement
    runner, _adapter = make_restart_runner()
    seen = []

    async def stop(**kwargs):
        admitted = retirement.acquire()
        seen.append(admitted)
        if admitted:
            retirement.release()

    runner.stop = AsyncMock(side_effect=stop)
    assert runner.request_restart(preserve_active=True)
    await runner._restart_task
    assert seen == [False]
    assert retirement.acquire()
    retirement.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("unreadable wait"), asyncio.CancelledError()])
async def test_preserving_wait_exception_aborts_and_releases_drain(error):
    runner, _adapter = make_restart_runner()
    runner._await_active_work_before_restart = AsyncMock(side_effect=error)
    runner.stop = AsyncMock()
    assert runner.request_restart(preserve_active=True)
    with pytest.raises(type(error)):
        await runner._restart_task
    assert runner._preserving_restart["state"] == "aborted"
    assert not runner._draining
    assert not runner._restart_task_started
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_stop_failure_reports_failure_and_releases_fence():
    from hermes_cli.backend_retirement import retirement
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock(side_effect=OSError("stop failed"))
    assert runner.request_restart(preserve_active=True)
    with pytest.raises(OSError, match="stop failed"):
        await runner._restart_task
    assert runner._preserving_restart["state"] == "stop_failed"
    assert retirement.acquire()
    retirement.release()


@pytest.mark.asyncio
async def test_preserving_marker_failure_aborts_and_attempts_cleanup():
    runner, _adapter = make_restart_runner()
    hooks = []

    def hook(name, *args):
        hooks.append(name)
        if name == "mark_shutdown_requested":
            raise OSError("cannot publish marker")
        return 0

    runner._api_server_hook = hook
    runner.stop = AsyncMock()
    assert runner.request_restart(preserve_active=True)
    with pytest.raises(OSError, match="cannot publish marker"):
        await runner._restart_task
    assert hooks == ["mark_shutdown_requested", "clear_shutdown_requested"]
    assert runner._preserving_restart["state"] == "aborted"
    assert not runner._draining
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserving_open_wait_failure_aborts_and_restores_admission(monkeypatch):
    from gateway import drain_control
    runner, _adapter = make_restart_runner()

    def fail_open(_runner):
        raise OSError("cannot open restart wait")

    monkeypatch.setattr(drain_control, "open_restart_wait", fail_open)
    runner.stop = AsyncMock()
    assert runner.request_restart(preserve_active=True)
    with pytest.raises(OSError, match="cannot open restart wait"):
        await runner._restart_task
    assert runner._preserving_restart["state"] == "aborted"
    assert not runner._draining
    runner.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_restart_after_turn_timeout_zero_enters_stop_immediately():
    """restart_after_turn_timeout=0 preserves legacy immediate drain."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 0.0
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()

    assert runner.request_restart(detached=False, via_service=True) is True
    await runner._restart_task

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )


@pytest.mark.asyncio
async def test_request_restart_after_turn_cap_elapsed_still_calls_stop():
    """Safety valve: wedged turns cannot pin the gateway forever."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 0.2
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()

    assert runner.request_restart(detached=False, via_service=True) is True
    await runner._restart_task

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )
    # Agent was still present — stop() owns the interrupt path from here.
    assert runner._running_agents


@pytest.mark.asyncio
async def test_run_restart_excluded_from_stop_cancel_loop():
    """Regression for #12875: _run_restart is held on self._restart_task and
    kept OUT of _background_tasks, and the _stop_impl cancel loop explicitly
    skips it. If it were in _background_tasks, the cancel loop (which fires
    while _run_restart is awaiting _stop_task) would propagate CancelledError
    into _stop_impl and skip _shutdown_event.set() / _exit_code = 75."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()

    # A decoy background task that SHOULD be cancelled, plus the restart task
    # that must NOT be.
    async def _decoy():
        await asyncio.sleep(0.2)

    decoy = asyncio.create_task(_decoy())
    runner._background_tasks.add(decoy)
    decoy.add_done_callback(runner._background_tasks.discard)

    assert runner.request_restart(detached=False, via_service=True) is True
    restart_task = runner._restart_task
    assert restart_task is not None
    assert restart_task not in runner._background_tasks

    # Run the real cancel loop body in isolation (mirrors _stop_impl:7234).
    runner._stop_task = None
    for _task in list(runner._background_tasks):
        if _task is runner._stop_task:
            continue
        if _task is runner._restart_task:
            continue
        _task.cancel()

    await asyncio.sleep(0)  # let cancellation settle
    assert decoy.cancelled()
    assert not restart_task.cancelled()

    await restart_task
    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("disposable_checkout_manifest")
async def test_restart_from_served_profile_chat_restarts_the_host_gateway(monkeypatch):
    """A /restart handled inside a served profile's runtime scope restarts the HOST gateway: the
    detached watcher relaunches `hermes gateway restart` under the launch home (under a named
    profile's home it exits 78 and nothing comes back), and stop() - which flushes pending
    messages under get_hermes_home() - runs outside the requester's profile scope."""
    from agent.secret_scope import current_secret_scope
    from hermes_constants import get_hermes_home

    launch_home = get_hermes_home()
    profile_home = launch_home / "profiles" / "research"
    profile_home.mkdir(parents=True)
    (profile_home / ".env").write_text("RESEARCH_ONLY_TOKEN=x\n", encoding="utf-8")

    runner, _adapter = make_restart_runner()
    seen = {}

    async def _recording_stop(**_kwargs):
        seen["stop_home"] = get_hermes_home()
        seen["stop_secret_scope"] = current_secret_scope()

    runner.stop = _recording_stop
    watcher_envs = []
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(
        subprocess, "Popen", lambda _argv, **kwargs: watcher_envs.append(kwargs["env"]) or MagicMock()
    )

    async with gateway_run._async_profile_runtime_scope(profile_home):
        assert get_hermes_home() == profile_home
        assert runner.request_restart(detached=True, via_service=False) is True
    await runner._restart_task

    assert [env.get("HERMES_HOME") for env in watcher_envs] == [str(launch_home)]
    assert seen == {"stop_home": launch_home, "stop_secret_scope": None}


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_windows_detached_restart_scrubs_gateway_marker(monkeypatch, tmp_path):
    """Faking sys.platform="win32" on Linux could not reach the real Windows
    detach branch (msvcrt/creationflags spawn, Lib/site-packages venv layout);
    this runs on the Windows CI job instead."""
    runner, _adapter = make_restart_runner()
    popen_calls = []

    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(gateway_run.os, "getpid", lambda: 321)
    monkeypatch.setenv("_HERMES_GATEWAY", "1")

    import hermes_cli._subprocess_compat as subprocess_compat

    monkeypatch.setattr(
        subprocess_compat,
        "windows_detach_popen_kwargs",
        dict,
    )

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return MagicMock()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    await runner._launch_detached_restart_command()

    assert len(popen_calls) == 1
    cmd, kwargs = popen_calls[0]
    assert cmd[-3:] == ["hermes", "gateway", "restart"]
    assert kwargs["env"].get("_HERMES_GATEWAY") is None
    # The watcher is an installation-bound command: PM's bootstrap selects the
    # dependency generation at child start, no venv is captured in its env.
    from hermes_cli._launchers import runtime_command
    from pathlib import Path
    assert cmd[:3] == runtime_command(Path(gateway_run.__file__).resolve().parent.parent)[:3]
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_windows_detached_restart_watcher_keeps_console_python(monkeypatch, tmp_path):
    """The restart watcher must run sys.executable (console python) under the
    hidden-console detach kwargs — NOT swap in GUI-subsystem pythonw.exe,
    which would leave the watcher console-less and make its descendants
    flash visible conhosts (#54220/#56747).

    Faking sys.platform on Linux could not enter the Windows-only watcher
    spawn branch this asserts on, so it runs on the Windows CI job.
    """
    runner, _adapter = make_restart_runner()
    popen_calls = []
    venv_dir = tmp_path / "venv"
    site_packages = venv_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True)

    monkeypatch.setattr(gateway_run.sys, "executable", r"C:\venv\Scripts\python.exe")
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(gateway_run.os, "getpid", lambda: 321)
    monkeypatch.setenv("VIRTUAL_ENV", str(venv_dir))

    import hermes_cli._subprocess_compat as subprocess_compat

    monkeypatch.setattr(
        subprocess_compat,
        "windows_detach_popen_kwargs",
        lambda: {"creationflags": 0x08000200},
    )

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return MagicMock()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    await runner._launch_detached_restart_command()

    assert len(popen_calls) == 1
    cmd, kwargs = popen_calls[0]
    assert cmd[0] == r"C:\venv\Scripts\python.exe"
    assert cmd[-3:] == ["hermes", "gateway", "restart"]
    assert kwargs["creationflags"] == 0x08000200


# ── Shutdown notification tests ──────────────────────────────────────


@pytest.mark.asyncio
async def test_shutdown_notification_uses_persisted_origin_for_colon_ids():
    """Shutdown notifications should route from persisted origin, not reparsed keys."""
    runner, adapter = make_restart_runner()
    adapter.send = AsyncMock()
    source = make_restart_source(chat_id="!room123:example.org", chat_type="group")
    source.platform = gateway_run.Platform.MATRIX
    session_key = build_session_key(source)
    runner._running_agents[session_key] = MagicMock()
    runner.session_store._entries = {
        session_key: SessionEntry(
            session_key=session_key,
            session_id="sess-1",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            origin=source,
            platform=source.platform,
            chat_type=source.chat_type,
        )
    }
    runner.adapters = {gateway_run.Platform.MATRIX: adapter}

    await runner._notify_active_sessions_of_shutdown()

    assert adapter.send.await_count == 1


@pytest.mark.asyncio
async def test_drain_suppress_skips_home_channel_keeps_session_ping(tmp_path, monkeypatch):
    """A suppress_notification drain marker mutes ONLY the home-channel broadcast.

    The per-active-session interrupt ping MUST still fire (it carries the
    "your task was interrupted, message me to resume" hint). This is the core
    drain-notification-suppression contract.
    """
    from gateway.config import HomeChannel, Platform
    import gateway.drain_control as dc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    runner, adapter = make_restart_runner()
    # A home channel distinct from the active session's chat.
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-42",
        name="Ops Home",
    )
    # One active session in a different chat.
    runner._running_agents["agent:main:telegram:dm:999"] = MagicMock()

    # NAS auto-update drain: marker present with suppress_notification=True.
    dc.write_drain_request(principal="nas", suppress_notification=True)

    await runner._notify_active_sessions_of_shutdown()

    # Exactly one send — the active-session ping to chat 999. The home-channel
    # broadcast to home-42 was suppressed.
    assert len(adapter.sent_calls) == 1
    sent_chat_ids = {chat_id for chat_id, _content, _meta in adapter.sent_calls}
    assert "999" in sent_chat_ids
    assert "home-42" not in sent_chat_ids
    assert "shutting down" in adapter.sent[0]




def _wedged_agent(idle_seconds: float = 4000.0) -> MagicMock:
    """Agent double whose activity summary reports it idle past the timeout."""
    agent = MagicMock()
    agent.get_activity_summary = MagicMock(
        return_value={"seconds_since_activity": idle_seconds}
    )
    return agent


def _live_agent(idle_seconds: float = 1.0) -> MagicMock:
    agent = MagicMock()
    agent.get_activity_summary = MagicMock(
        return_value={"seconds_since_activity": idle_seconds}
    )
    return agent


@pytest.mark.asyncio
async def test_request_restart_skips_wait_when_only_wedged_turns(monkeypatch):
    """A turn idle past agent.gateway_timeout must not defer the restart.

    Regression: a WhatsApp turn wedged for 30+ min pinned `hermes update`
    in "draining" for the full restart_after_turn_timeout cap — the
    after-turn wait counted the wedged agent as active work even though
    the inactivity watchdog had already declared it dead (Aug 2026).
    """
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    # A cap long enough that the test would hang without the wedge bypass.
    runner._restart_after_turn_timeout = 300.0
    runner._running_agents["agent:main:whatsapp:dm:1"] = _wedged_agent()

    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.wait_for(runner._restart_task, timeout=5.0)

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )
    # Wedged agent stays in the map — stop() owns the interrupt from here.
    assert runner._running_agents


@pytest.mark.asyncio
async def test_request_restart_still_waits_for_live_turn_alongside_wedged(monkeypatch):
    """Mixed live + wedged: the live turn is honored, the wedged one ignored."""
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    runner._restart_after_turn_timeout = 300.0
    live_key = "agent:main:telegram:dm:2"
    runner._running_agents["agent:main:whatsapp:dm:1"] = _wedged_agent()
    runner._running_agents[live_key] = _live_agent()

    assert runner.request_restart(detached=False, via_service=True) is True

    # Live turn active → stop() must not run yet, wedged turn notwithstanding.
    await asyncio.sleep(0.25)
    runner.stop.assert_not_awaited()

    # Live turn finishes → restart proceeds without waiting on the wedged one.
    del runner._running_agents[live_key]
    await asyncio.wait_for(runner._restart_task, timeout=5.0)
    runner.stop.assert_awaited_once()


def test_wedged_agent_count_disabled_timeout_counts_nothing(monkeypatch):
    """gateway_timeout=0 (unbounded turns) disables wedge detection."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0")
    runner, _adapter = make_restart_runner()
    runner._running_agents["agent:main:telegram:dm:1"] = _wedged_agent(10**6)
    assert runner._wedged_agent_count() == 0


def test_wedged_agent_count_ignores_sentinels_and_bad_summaries(monkeypatch):
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    broken = MagicMock()
    broken.get_activity_summary = MagicMock(side_effect=RuntimeError("boom"))
    non_dict = MagicMock()  # auto-attr summary returns a MagicMock, not a dict
    runner._running_agents.update(
        {
            "pending": gateway_run._AGENT_PENDING_SENTINEL,
            "broken": broken,
            "non_dict": non_dict,
            "wedged": _wedged_agent(),
            "live": _live_agent(),
        }
    )
    assert runner._wedged_agent_count() == 1


@pytest.mark.asyncio
async def test_request_restart_skips_wait_for_cron_run_past_inflight_allowance(monkeypatch, tmp_path):
    """A cron run older than the scheduler's stale-inflight allowance is wedged: the restart proceeds.

    #115469 Defect B: a no-agent job whose delivery hung pinned ``hermes update`` in "draining" for the
    full ``restart_after_turn_timeout`` because ``_wedged_agent_count`` only ever looked at chat agents,
    so the cron unit was structurally un-skippable ("0 wedged and excluded").
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0  # would hang the test without the wedge bypass
    assert sched.try_register_running_job("hung-delivery-job")
    try:
        with sched._running_lock:
            sched._running_since[sched._inflight_key("hung-delivery-job")] = time.time() - 702 * 60
        assert runner._wedged_agent_count() == 1 and runner._awaitable_work_count() == 0
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["job_id"] == "hung-delivery-job" and cron_units[0]["wedged"] is True

        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=5.0)
        runner.stop.assert_awaited_once()
    finally:
        sched.release_running_job("hung-delivery-job")


def test_wedged_cron_allowance_honours_young_runs_and_job_interval(monkeypatch, tmp_path):
    """Control: a run inside ``max(2 * interval, cron.inflight_max_minutes)`` is live work, not wedged."""
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: [{"id": "six-hourly-job", "schedule": {"kind": "interval", "minutes": 360}}])
    runner, _adapter = make_restart_runner()
    assert sched.try_register_running_job("six-hourly-job")
    try:
        assert runner._wedged_agent_count() == 0 and runner._awaitable_work_count() == 1
        with sched._running_lock:
            sched._running_since[sched._inflight_key("six-hourly-job")] = time.time() - 11 * 3600  # past the 30m floor, inside 2 * 6h
        assert runner._wedged_agent_count() == 0
        with sched._running_lock:
            sched._running_since[sched._inflight_key("six-hourly-job")] = time.time() - 13 * 3600
        assert runner._wedged_agent_count() == 1 and runner._awaitable_work_count() == 0
    finally:
        sched.release_running_job("six-hourly-job")


def test_wedged_cron_check_parses_jobs_once_per_run(monkeypatch, tmp_path):
    """The restart drain polls the wedged count every 0.1 s on the event loop; the job interval
    must be resolved once per in-flight run, not by a full jobs.json parse per job per tick."""
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    loads = []
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: loads.append(1) or [
        {"id": jid, "schedule": {"kind": "interval", "minutes": 360}} for jid in ("job-a", "job-b", "job-c")])
    for jid in ("job-a", "job-b", "job-c"):
        assert sched.try_register_running_job(jid)
    try:
        for _ in range(50):
            assert sched.get_wedged_job_ids() == frozenset()
        assert len(loads) == 1
        with sched._running_lock:
            sched._running_since[sched._inflight_key("job-b")] = time.time() - 13 * 3600
        assert sched.get_wedged_job_ids() == frozenset({"job-b"})
        assert len(loads) == 1
    finally:
        for jid in ("job-a", "job-b", "job-c"):
            sched.release_running_job(jid)
    assert not sched._running_allowance_s


@pytest.mark.asyncio
async def test_request_restart_skips_wait_for_scope_isolated_cron_worker(monkeypatch, tmp_path):
    """A cron run in its own restart-safe systemd scope outlives the restart: the wait must skip it.

    Its worker lives outside the gateway cgroup, so the shutdown drain deliberately leaves it
    unmarked (``mark_running_jobs_interrupted``) and its final send rides the durable delivery queue
    for the next gateway. Holding the after-turn wait for it therefore only kept the gateway in
    "draining" — refusing new turns for up to the whole ``agent.restart_after_turn_timeout`` — while
    the worker kept running (observed live: a 100-minute job held the gateway ~30 minutes).
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0  # would hang the test without the scope bypass
    assert sched.try_register_running_job("scoped-screening-job")
    try:
        sched._record_external_cron_worker("scoped-screening-job", 4321, scope_isolated=True)
        # Counted as work (the drain still sees it), but not awaited.
        assert runner._active_work_count() == 1
        assert runner._restart_safe_cron_count() == 1
        assert runner._awaitable_work_count() == 0
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["job_id"] == "scoped-screening-job"
        assert cron_units[0]["external"] is True and cron_units[0]["restart_safe"] is True

        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=5.0)
        runner.stop.assert_awaited_once()
    finally:
        sched.release_running_job("scoped-screening-job")
        assert sched.get_restart_wait_cron_counts()["restart_safe"] == 0


@pytest.mark.asyncio
async def test_request_restart_still_waits_for_worker_without_its_own_scope(monkeypatch, tmp_path):
    """Control: an external worker WITHOUT its own scope dies with the gateway, so the wait holds.

    A ``degraded`` dispatch (no reachable user D-Bus) is still an external subprocess but stays in
    the gateway cgroup — a systemd stop kills it mid-run. The fix must not degrade into "never wait
    for a cron worker".
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner._restart_after_turn_timeout = 300.0
    runner._scale_to_zero_status = MagicMock()
    assert sched.try_register_running_job("degraded-job")
    try:
        sched._record_external_cron_worker("degraded-job", 4322, scope_isolated=False)
        assert runner._restart_safe_cron_count() == 0
        assert runner._awaitable_work_count() == 1
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["external"] is True and cron_units[0]["restart_safe"] is False
        # Still awaited: the wait does not return while this run is in flight.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(runner._await_active_work_before_restart(), timeout=0.5)
    finally:
        sched.release_running_job("degraded-job")


def _register_in_profile(monkeypatch, sched, home, job_id):
    """Claim ``job_id`` in-flight under profile ``home`` (the multiplexed ticker binds it per tick)."""
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert sched.try_register_running_job(job_id)


def test_same_job_id_scoped_in_one_profile_does_not_hide_degraded_in_another(monkeypatch, tmp_path):
    """One gateway ticks every profile, so two profiles can run ``daily-brief`` at once.

    Profile A's run is in its own scope (outlives the restart); profile B's is degraded (shares the
    gateway cgroup, dies with a systemd stop). The wait must still hold for B: counting by bare job
    ID let A's exclusion cancel the single collapsed ``daily-brief`` and restart killed B mid-run.
    """
    import cron.scheduler as sched

    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    home_a, home_b = tmp_path / "profile-a", tmp_path / "profile-b"
    try:
        _register_in_profile(monkeypatch, sched, home_a, "daily-brief")
        sched._record_external_cron_worker("daily-brief", 4321, scope_isolated=True)
        _register_in_profile(monkeypatch, sched, home_b, "daily-brief")
        sched._record_external_cron_worker("daily-brief", 4322, scope_isolated=False)

        assert runner._restart_safe_cron_count() == 1
        assert runner._awaitable_work_count() == 1
        flags = sorted(u["restart_safe"] for u in runner._describe_active_work() if u["kind"] == "cron")
        assert flags == [False, True]

        # B finishes: only the scoped run is left, and it no longer holds the wait.
        sched.release_running_job("daily-brief", home_b)
        assert runner._awaitable_work_count() == 0
    finally:
        sched.release_running_job("daily-brief", home_a)
        sched.release_running_job("daily-brief", home_b)


def test_same_job_id_wedged_in_one_profile_does_not_hide_live_run_in_another(monkeypatch, tmp_path):
    """Sibling of the scoped case for the wedged exclusion: profile A's ``daily-brief`` is past its
    in-flight allowance, profile B's is a young live run. Only A may be skipped.
    """
    import cron.scheduler as sched

    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    home_a, home_b = tmp_path / "profile-a", tmp_path / "profile-b"
    try:
        _register_in_profile(monkeypatch, sched, home_a, "daily-brief")
        with sched._running_lock:
            sched._running_since[sched._inflight_key("daily-brief")] = time.time() - 702 * 60
        _register_in_profile(monkeypatch, sched, home_b, "daily-brief")

        assert runner._wedged_agent_count() == 1
        assert runner._awaitable_work_count() == 1
    finally:
        sched.release_running_job("daily-brief", home_a)
        sched.release_running_job("daily-brief", home_b)
