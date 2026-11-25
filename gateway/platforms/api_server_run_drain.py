"""API-owned work and durable admission debt for gateway drain decisions."""


def active_agent_work_count(adapter, *, strict: bool = False) -> int:
    pending = adapter._pending_agent_requests if strict else getattr(adapter, "_pending_agent_requests", 0)
    return (int(pending) + int(adapter._inflight_agent_runs)
            + sum(not task.done() for task in adapter._active_run_tasks.values()))


def active_agent_work_count_strict(adapter) -> int:
    """Count work and durability debt without treating unreadable state as idle."""
    return active_agent_work_count(adapter, strict=True) + adapter._run_idempotency_store.outstanding_recovery_count()


def active_agent_work_count_legacy(adapter) -> int:
    """Legacy best-effort count for existing non-preserving shutdown paths."""
    try:
        return active_agent_work_count(adapter)
    except Exception:  # health: allow BLE001 -- preserve the established best-effort count contract
        return 0
