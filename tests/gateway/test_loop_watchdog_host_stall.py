"""Loop-liveness watchdog: a loop the host starves is not killed; a wedged loop still is.

On 2026-12-05 a gateway whose loop was blocked behind a state.db commit under host I/O pressure
missed three probes and was hard-exited, losing five Kanban runs' settlement. A miss now counts as
a strike only when the gateway had the opportunity to answer (``gateway.loop_stall``). Stalls are
simulated with a meter whose counters each test scripts.
"""

from __future__ import annotations

import threading
from typing import Optional
from unittest.mock import patch

import pytest

from gateway.loop_stall import (
    MissVerdict,
    StallCounters,
    StallMeter,
    StallResource,
    assess_miss,
)
from gateway.shutdown_watchdog import start_loop_liveness_watchdog

PROBE_TIMEOUT_S = 0.02  # Accelerated simulated stall windows keep the strike tests short.
JOIN_TIMEOUT_S = 60.0
_US = 1_000_000
_NS = 1_000_000_000


def _counters(io_s: float, loop_cpu_s: Optional[float] = 0.0) -> StallCounters:
    return StallCounters(stall_us={StallResource.IO: int(io_s * _US)},
                         loop_cpu_ns=None if loop_cpu_s is None else int(loop_cpu_s * _NS))


# --- the judgement --------------------------------------------------------------------------------

def test_a_window_mostly_lost_to_host_stall_is_not_a_strike():
    miss = assess_miss(_counters(0.0), _counters(9.0), window_s=10.0, required_s=5.0)
    assert miss.verdict is MissVerdict.HOST_STALL
    assert miss.opportunity_s == pytest.approx(1.0)


def test_a_blocked_loop_on_a_quiet_host_is_a_strike():
    miss = assess_miss(_counters(0.0), _counters(0.6), window_s=10.0, required_s=5.0)
    assert miss.verdict is MissVerdict.STRIKE


def test_a_loop_thread_that_ran_is_a_strike_however_stalled_the_host():
    miss = assess_miss(_counters(0.0, 0.0), _counters(10.0, 6.0), window_s=10.0, required_s=5.0)
    assert miss.verdict is MissVerdict.STRIKE
    assert miss.opportunity_s == pytest.approx(6.0)


def test_unmeasured_stall_counts_as_none():
    nothing = StallCounters(stall_us={}, loop_cpu_ns=None)
    miss = assess_miss(nothing, nothing, window_s=10.0, required_s=5.0)
    assert miss.verdict is MissVerdict.STRIKE
    assert miss.loop_cpu_s is None


def test_stalls_on_several_resources_add_up():
    before = StallCounters(stall_us={StallResource.MEMORY: 0, StallResource.IO: 0}, loop_cpu_ns=0)
    after = StallCounters(stall_us={StallResource.MEMORY: 3 * _US, StallResource.IO: 3 * _US},
                          loop_cpu_ns=0)
    assert assess_miss(before, after, window_s=10.0, required_s=5.0).verdict is MissVerdict.HOST_STALL


# --- the watchdog ---------------------------------------------------------------------------------

class _NeverAnsweringLoop:
    """Swallows every probe. ``stop_after`` probes in, it stops the watchdog."""

    def __init__(self, stop_after: int):
        self.probes = 0
        self.stop_after = stop_after
        self.handle = None
        self.ready = threading.Event()

    def call_soon_threadsafe(self, _callback) -> None:
        self.probes += 1
        if self.probes > self.stop_after:
            assert self.ready.wait(timeout=5.0)
            self.handle.stop()


class _ScriptedMeter:
    """Each probe window's stall and loop CPU, in seconds, from a script; one entry per miss."""

    def __init__(self, windows: list[tuple[float, float]]):
        self._windows = iter(windows)
        self._io_s = 0.0
        self._cpu_s = 0.0
        self._at_start = True

    def __call__(self, _loop_thread_ident) -> _ScriptedMeter:
        return self

    def sample(self) -> StallCounters:
        if not self._at_start:  # the end of a window: advance by that window's script
            stall_s, cpu_s = next(self._windows, (0.0, 0.0))
            self._io_s += stall_s
            self._cpu_s += cpu_s
        self._at_start = not self._at_start
        return _counters(self._io_s, self._cpu_s)


def _run(monkeypatch, meter: _ScriptedMeter, *, probes: int, max_strikes: int):
    """Run the real watchdog thread against a loop that never answers; return (exit codes,
    probes issued when each exit fired, warnings logged)."""
    monkeypatch.setattr("gateway.shutdown_watchdog.StallMeter", meter)
    loop = _NeverAnsweringLoop(stop_after=probes)
    exits: list[tuple[int, int]] = []

    def record_exit(code: int) -> None:
        exits.append((code, loop.probes))
        loop.handle.stop()

    with (
        patch("gateway.shutdown_watchdog._run_liveness_forensics", return_value=True),
        patch("gateway.shutdown_watchdog._hard_exit", side_effect=record_exit),
        patch("gateway.shutdown_watchdog.logger.warning") as warning,
    ):
        loop.handle = start_loop_liveness_watchdog(
            # Accelerated test cadence advances the scripted counters once per probe.
            loop, probe_interval=0.001, probe_timeout=PROBE_TIMEOUT_S, max_strikes=max_strikes)
        assert loop.handle is not None
        loop.ready.set()
        try:
            loop.handle.join(timeout=JOIN_TIMEOUT_S)
            assert not loop.handle.is_alive()
        finally:
            loop.handle.stop()
            loop.handle.join()
    return exits, [call.args[0] for call in warning.call_args_list]


def test_a_starved_but_healthy_loop_is_not_killed(monkeypatch):
    # Every window is wholly lost to I/O stall and the loop thread never gets the CPU.
    meter = _ScriptedMeter([(1.0, 0.0)] * 50)
    exits, warnings = _run(monkeypatch, meter, probes=8, max_strikes=3)
    assert exits == []
    assert sum("not a strike" in line for line in warnings) == 8


def test_a_wedged_loop_that_keeps_running_is_killed_after_its_strikes(monkeypatch):
    # The host is stalled too, but the loop thread runs every window and never answers.
    meter = _ScriptedMeter([(1.0, 1.0)] * 50)
    exits, _ = _run(monkeypatch, meter, probes=20, max_strikes=3)
    assert exits == [(75, 3)]


def test_a_blocked_loop_on_a_quiet_host_is_killed_after_its_strikes(monkeypatch):
    meter = _ScriptedMeter([(0.0, 0.0)] * 50)
    exits, _ = _run(monkeypatch, meter, probes=20, max_strikes=3)
    assert exits == [(75, 3)]


def test_progress_on_the_mutex_the_loop_needs_has_bounded_grace(monkeypatch):
    from gateway.shutdown_watchdog import DEFAULT_LOOP_WATCHDOG_WRITER_BUSY_MAX_MISSES

    from itertools import count
    attempt, releases = object(), count()
    monkeypatch.setattr("gateway.shutdown_watchdog.writer_wait_progress", lambda tid: (attempt, next(releases)))
    misses = DEFAULT_LOOP_WATCHDOG_WRITER_BUSY_MAX_MISSES + 3
    exits, _ = _run(monkeypatch, _ScriptedMeter([]), probes=misses + 1, max_strikes=3)
    assert exits == [(75, misses)]


def test_a_host_stall_between_strikes_neither_counts_nor_clears_them(monkeypatch):
    meter = _ScriptedMeter([(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)])
    exits, _ = _run(monkeypatch, meter, probes=20, max_strikes=2)
    assert exits == [(75, 4)]


# --- the real counters ----------------------------------------------------------------------------

@pytest.mark.platforms("linux")
def test_the_meter_reads_the_loop_threads_own_cpu_time():
    meter = StallMeter(threading.get_ident())
    before = meter.sample().loop_cpu_ns
    assert before is not None
    total = 0
    for _ in range(200):  # schedstat advances as this thread runs; bounded, not timed
        total += sum(range(100_000))
        if meter.sample().loop_cpu_ns > before:
            break
    assert meter.sample().loop_cpu_ns > before
