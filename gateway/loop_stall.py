"""Whether a missed loop-liveness probe was a wedge, or the host stalling the gateway.

The liveness watchdog (``gateway.shutdown_watchdog``) restarts a gateway whose event loop stops
answering probes. A loop the host starves (CPU contention, memory reclaim, slow I/O, directly or
through a lock held by a gateway thread stuck in such a stall) misses probes too, and a restart
fixes nothing: the next gateway is starved the same way, and the kill loses in-flight work. So a
miss is a strike only when the gateway had the opportunity to answer it.

The opportunity is the larger of two measures over the probe's window:

- the window less the time the gateway's own cgroup spent stalled on CPU, memory or I/O (Linux
  pressure stall information, the ``some`` totals of ``cpu.pressure``, ``memory.pressure`` and
  ``io.pressure``; the root cgroup's are ``/proc/pressure/*``);
- the CPU time the loop thread itself used in the window (``/proc/self/task/<tid>/schedstat``):
  a loop thread that ran and still did not answer is spinning, whatever else stalled.

A counter that cannot be read (no PSI, no schedstat, not Linux) measures nothing: unmeasured stall
is none, so there every miss is a strike, as before. A loop blocked forever on a lock or a socket
while the gateway is not stalled has the whole window as opportunity, and is still a strike.
"""

from __future__ import annotations

import enum
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from gateway.cgroup_cleanup import _own_cgroup_path

_CGROUP_ROOT = Path("/sys/fs/cgroup")
_ROOT_PRESSURE_DIR = Path("/proc/pressure")
_NS_PER_S = 1_000_000_000
_US_PER_S = 1_000_000


class StallResource(enum.Enum):
    """A resource the kernel's pressure stall information accounts."""

    CPU = "cpu"
    MEMORY = "memory"
    IO = "io"


class MissVerdict(enum.Enum):
    """What one unanswered probe counts as."""

    STRIKE = "strike"  # the gateway had the opportunity to answer and did not
    HOST_STALL = "host_stall"  # the host stalled the gateway for too much of the window


@dataclass(frozen=True)
class StallCounters:
    """Cumulative counters read at one instant. A counter that could not be read is absent."""

    stall_us: Mapping[StallResource, int]  # PSI ``some`` total of the gateway's cgroup, microseconds
    loop_cpu_ns: Optional[int]  # schedstat run time of the loop thread, nanoseconds


@dataclass(frozen=True)
class MissAssessment:
    """One unanswered probe, judged from the counters around its window."""

    verdict: MissVerdict
    window_s: float
    stall_s: Mapping[StallResource, float]  # only resources measured at both ends
    loop_cpu_s: Optional[float]  # None when schedstat was not readable at both ends
    opportunity_s: float
    required_s: float

    def as_record(self) -> dict[str, Any]:
        """Plain values for the watchdog dump and log lines."""
        return {
            "verdict": self.verdict.value,
            "window_s": round(self.window_s, 3),
            "stall_s": {resource.value: round(s, 3) for resource, s in self.stall_s.items()},
            "loop_cpu_s": None if self.loop_cpu_s is None else round(self.loop_cpu_s, 3),
            "opportunity_s": round(self.opportunity_s, 3),
            "required_s": round(self.required_s, 3),
        }


def assess_miss(before: StallCounters, after: StallCounters, *, window_s: float,
                required_s: float) -> MissAssessment:
    """Judge one unanswered probe: a strike when the gateway's opportunity to answer over
    ``window_s`` reached ``required_s``, a host stall otherwise."""
    stall_s = {resource: max(0, after.stall_us[resource] - start) / _US_PER_S
               for resource, start in before.stall_us.items() if resource in after.stall_us}
    # Stalls on different resources may overlap: their sum is the most the gateway can have lost.
    stalled_s = min(window_s, sum(stall_s.values()))
    loop_cpu_s = (None if before.loop_cpu_ns is None or after.loop_cpu_ns is None
                  else max(0, after.loop_cpu_ns - before.loop_cpu_ns) / _NS_PER_S)
    opportunity_s = max(window_s - stalled_s, loop_cpu_s or 0.0)
    verdict = MissVerdict.STRIKE if opportunity_s >= required_s else MissVerdict.HOST_STALL
    return MissAssessment(verdict=verdict, window_s=window_s, stall_s=stall_s,
                          loop_cpu_s=loop_cpu_s, opportunity_s=opportunity_s,
                          required_s=required_s)


def _pressure_files() -> dict[StallResource, Path]:
    """This process's cgroup v2 pressure files; empty without a unified-hierarchy entry. The root
    cgroup keeps its pressure in ``/proc/pressure``."""
    own = _own_cgroup_path()
    if own is None:
        return {}
    if own == "/":
        return {resource: _ROOT_PRESSURE_DIR / resource.value for resource in StallResource}
    cgroup = _CGROUP_ROOT / own.lstrip("/")
    return {resource: cgroup / f"{resource.value}.pressure" for resource in StallResource}


def _read_some_total_us(path: Path) -> Optional[int]:
    """The ``total`` of a PSI file's ``some`` line, whose form is
    ``some avg10=0.00 avg60=0.00 avg300=0.00 total=0``."""
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for line in fh:
                kind, *pairs = line.split() or [""]
                if kind != "some":
                    continue
                for key, _, value in (pair.partition("=") for pair in pairs):
                    if key == "total":
                        return int(value)
    except (OSError, ValueError):
        return None
    return None


def _read_run_time_ns(path: Path) -> Optional[int]:
    """The first field of a ``schedstat`` file: time spent on a CPU, nanoseconds."""
    try:
        return int(path.read_text(encoding="utf-8-sig").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _native_id_of(thread_ident: int) -> Optional[int]:
    """The kernel thread id of the live Python thread whose ``ident`` is *thread_ident*."""
    for thread in threading.enumerate():
        if thread.ident == thread_ident:
            return thread.native_id
    return None


class StallMeter:
    """Reads the counters :func:`assess_miss` compares. Paths are resolved once: a supervised
    gateway is not moved between cgroups, and its loop thread does not change."""

    def __init__(self, loop_thread_ident: int) -> None:
        self._pressure = _pressure_files()
        native_id = _native_id_of(loop_thread_ident)
        self._schedstat = (None if native_id is None
                           else Path(f"/proc/self/task/{native_id}/schedstat"))

    def sample(self) -> StallCounters:
        """The counters now. Never raises: an unreadable counter is left out."""
        stall_us = {}
        for resource, path in self._pressure.items():
            total = _read_some_total_us(path)
            if total is not None:
                stall_us[resource] = total
        loop_cpu_ns = None if self._schedstat is None else _read_run_time_ns(self._schedstat)
        return StallCounters(stall_us=stall_us, loop_cpu_ns=loop_cpu_ns)
