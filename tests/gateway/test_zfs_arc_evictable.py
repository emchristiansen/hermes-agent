"""Evictable ZFS ARC data refines only the Kanban dispatcher's elevated tier (review t_b3be8ac8)."""

from gateway import lifecycle_ledger
from gateway.memory_status import classify_pressure
from hermes_cli.kanban_db_dispatch import _memory_pressure_level

GIB = 1024 * 1024  # KiB per GiB
TOTAL = 791141672  # lealwit-workstation MemTotal, KiB (754 GiB)


def arcstats(tmp_path, **fields):
    lines = ["13 1 0x01 123 33456 1234 5678", "name                            type data"]
    lines += [f"{name:<32}4    {value}" for name, value in fields.items()]
    path = tmp_path / "arcstats"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return str(path)


def test_credits_evictable_data_not_metadata(tmp_path):
    path = arcstats(tmp_path, size=332 * 2**30, c_min=24 * 2**30,
                    mru_evictable_data=24 * 2**30, mfu_evictable_data=59 * 2**30,
                    mru_evictable_metadata=7 * 2**30, mfu_evictable_metadata=7 * 2**30)
    assert lifecycle_ledger._zfs_arc_evictable_kib(path) == 83 * GIB


def test_bounded_by_size_above_floor(tmp_path):
    path = arcstats(tmp_path, size=30 * 2**30, c_min=24 * 2**30,
                    mru_evictable_data=20 * 2**30, mfu_evictable_data=20 * 2**30)
    assert lifecycle_ledger._zfs_arc_evictable_kib(path) == 6 * GIB


def test_missing_or_invalid_fields_credit_nothing(tmp_path):
    assert lifecycle_ledger._zfs_arc_evictable_kib(arcstats(tmp_path, size=200 * 2**30)) == 0
    assert lifecycle_ledger._zfs_arc_evictable_kib(str(tmp_path / "missing")) == 0
    bad = tmp_path / "bad"
    bad.write_text("size 4 x\nc_min 4 1\nmru_evictable_data 4 1\nmfu_evictable_data 4 1\n", encoding="ascii")
    assert lifecycle_ledger._zfs_arc_evictable_kib(str(bad)) == 0


def test_sample_keeps_raw_mem_available(monkeypatch):
    monkeypatch.setattr(lifecycle_ledger, "_zfs_arc_evictable_kib", lambda: 500 * GIB)
    raw = lifecycle_ledger._proc_fields("/proc/meminfo", {"MemAvailable": "mem_available_kib"})
    sample = lifecycle_ledger.sample_memory()
    if "mem_available_kib" in sample:
        assert sample["zfs_arc_evictable_kib"] == 500 * GIB
        assert abs(sample["mem_available_kib"] - raw["mem_available_kib"]) < 4 * GIB


def test_dispatch_lifts_throttle_at_87_of_754_only_with_enough_evictable_data():
    raw = {"mem_total_kib": TOTAL, "mem_available_kib": 87 * GIB}
    assert _memory_pressure_level(dict(raw)) == "elevated"
    assert _memory_pressure_level(dict(raw, zfs_arc_evictable_kib=83 * GIB)) == "ok"
    assert _memory_pressure_level(dict(raw, zfs_arc_evictable_kib=10 * GIB)) == "elevated"


def test_critical_keeps_its_warning_and_oom_signal():
    critical = {"mem_total_kib": TOTAL, "mem_available_kib": 20 * GIB, "zfs_arc_evictable_kib": 400 * GIB}
    assert _memory_pressure_level(critical) == "critical"
    assert classify_pressure(critical["mem_available_kib"], critical["mem_total_kib"]) == "critical"


def _sample(monkeypatch, available_gib, evictable_gib):
    """A heartbeat sample as sample_memory builds it, from a synthetic /proc and ARC."""
    def fake_fields(path, wanted):
        if path == "/proc/meminfo":
            return {"mem_total_kib": TOTAL, "mem_available_kib": available_gib * GIB}
        return {"rss_kib": 1024}
    monkeypatch.setattr(lifecycle_ledger, "_proc_fields", fake_fields)
    monkeypatch.setattr(lifecycle_ledger, "_zfs_arc_evictable_kib", lambda: evictable_gib * GIB)
    return lifecycle_ledger.sample_memory()


def test_postmortem_oom_signal_ignores_the_arc(monkeypatch):
    sample = _sample(monkeypatch, available_gib=20, evictable_gib=400)
    assert sample["mem_available_kib"] == 20 * GIB
    assert lifecycle_ledger._suspected_oom(sample) is True


def test_dashboard_pressure_stays_critical(monkeypatch):
    from datetime import datetime, timezone
    from gateway import memory_status
    sample = _sample(monkeypatch, available_gib=20, evictable_gib=400)
    now = datetime.now(timezone.utc)
    heartbeat = {"updated_at": now.isoformat(), "mem": sample}
    monkeypatch.setattr(memory_status, "_read_state_files", lambda home: (heartbeat, None))
    assert memory_status.collect_memory_status(now=now)["pressure"] == "critical"


def test_dispatch_budget_at_87_of_754(monkeypatch):
    from hermes_cli import kanban_db_dispatch as dispatch
    budget = lambda: dispatch._tick_spawn_budget(None, dispatch.DispatchResult(),
                                                 max_spawn=None, max_in_progress=None, board=None)
    monkeypatch.setattr(dispatch, "_system_memory_sample", lambda: _sample(monkeypatch, 87, 0))
    assert budget() == (True, 1)
    monkeypatch.setattr(dispatch, "_system_memory_sample", lambda: _sample(monkeypatch, 87, 83))
    assert budget() == (True, None)
    monkeypatch.setattr(dispatch, "_system_memory_sample", lambda: _sample(monkeypatch, 20, 400))
    assert budget()[0] is False
