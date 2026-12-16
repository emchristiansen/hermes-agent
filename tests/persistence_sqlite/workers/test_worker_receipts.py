"""The worker receipt transaction: the revision bump only when rows changed, and the retired operations, which no handler
takes and no verb sends."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from persistence import ExecutionGeneration, SessionId
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._runtime import refused
from persistence.sqlite.workers import _gateway, executions
from persistence.sqlite.workers._receipt import mutate_worker_execution
from persistence.workers.compaction import WorkerCompaction, WorkerCompressionPublication
from persistence.workers.executions import WorkerTurnLease
from tests.persistence_sqlite.authority._support import dump
from tests.persistence_sqlite.workers._support import (
    EXECUTION, SESSION, frozen, ident, revision, seed_store, store_path,
)

__all__ = ["frozen"]


# ── a compression publication ────────────────────────────────────────────────

CHILD = "sess-worker-child"
LOCK = "pid=1:compress"
PUBLICATION = WorkerCompressionPublication(child_session_id=SessionId(CHILD), source="cli",
                                           messages=[{"role": "user", "content": "carried"}], compression_lock_holder=LOCK)


# ── revision ─────────────────────────────────────────────────────────────────


def test_the_revision_moves_only_when_the_operation_wrote(backend, scope_a, frozen):
    path = store_path(scope_a)
    store = backend.open(scope_a)
    epoch = seed_store(store)
    workers = store.worker_executions
    start = revision(path)
    sequence = iter(range(1, 100))

    def idn() -> dict[str, Any]:
        return ident(epoch, next(sequence))

    assert workers.compression_watermark(**idn()) == 0
    assert workers.compression_lock_holder(**idn()) is None
    assert workers.latest_conversation_role(**idn()) is None
    assert workers.renew_compression_lock(**idn(), lease=WorkerTurnLease(holder="nobody")) is False
    assert revision(path) == start
    workers.set_compression_fallback_streak(**idn(), streak=0)  # matches the row though the value stays 0
    assert revision(path) == start + 1
    workers.set_compression_fallback_streak(**idn(), streak=2)
    assert revision(path) == start + 2
    workers.finish(**idn())
    assert revision(path) == start + 3


# ── retired operations ───────────────────────────────────────────────────────

RETIRED = ("session.context", "turn.release", "compression.lock.release")


@pytest.mark.parametrize("operation", RETIRED)
def test_a_retired_operation_has_no_handler(backend, scope_a, frozen, operation):
    path = store_path(scope_a)
    epoch = seed_store(backend.open(scope_a))
    payload = {"holder": "h"} if operation != "session.context" else {}
    holder = backend.open(scope_a).holder()
    with pytest.raises(AuthorityRefusal) as caught, refused():
        mutate_worker_execution(holder, **ident(epoch, 1), operation=operation, payload=payload)
    assert caught.value.reason == "invalid_params"
    with pytest.raises(AuthorityRefusal) as caught:
        backend.open(scope_a).worker_executions.persist_operation(**ident(epoch, 1), operation=operation, payload=payload)
    assert caught.value.reason == "invalid_params"
    assert dump(path, ("worker_receipts",))["worker_receipts"] == []


class _Sent(Exception):
    pass


def test_no_verb_sends_a_retired_operation(backend, scope_a, monkeypatch):
    sent: list[str] = []

    def record(*args: Any, operation: str = "child.reserve", **kwargs: Any) -> Any:
        sent.append(operation)
        raise _Sent

    monkeypatch.setattr(executions, "mutate_worker_execution", record)
    monkeypatch.setattr(_gateway, "persist_worker_delegation", record)
    monkeypatch.setattr(_gateway, "reserve_child", record)
    workers = backend.open(scope_a).worker_executions
    receipted = [name for name, fn in inspect.getmembers(type(workers), inspect.isfunction)
                 if not name.startswith("_") and name not in ("publication_target", "persist_operation")
                 and "sequence" in inspect.signature(fn).parameters]
    for name in receipted:
        kwargs = {key: _dummy(key, param) for key, param in inspect.signature(getattr(type(workers), name)).parameters.items()
                  if key != "self" and param.kind is param.KEYWORD_ONLY and param.default is param.empty}
        if name == "create_session":
            kwargs["source"] = "cli"
        with pytest.raises(_Sent):
            getattr(workers, name)(**kwargs)
    # Every receipted verb sends its own operation, and none sends a retired one.
    assert len(receipted) == len(sent) == len(set(sent)) == 54
    assert not set(sent) & set(RETIRED)


def _dummy(name: str, param: inspect.Parameter) -> Any:
    from persistence.conversation.messages import ConversationPeer
    from persistence.workers.compression import WorkerCooldown, WorkerCooldownSnapshot
    from persistence.workers.delegations import (
        WorkerDelegationChild, WorkerDelegationClaim, WorkerDelegationCompletion, WorkerDelegationDispatch,
    )
    from persistence.workers.sessions import WorkerActivity, WorkerBillingRoute

    values = {
        "epoch": 1, "execution_id": EXECUTION, "session_id": SESSION, "generation": ExecutionGeneration(0), "sequence": 1,
        "lease": WorkerTurnLease(holder="h"), "target_session_id": SESSION, "holder": "h", "title": "t", "source": "user",
        "base_title": "t", "activity": WorkerActivity(ts=None, description=None, provenance=None),
        "route": WorkerBillingRoute(provider=None, base_url=None, billing_mode=None), "content": "c", "api_content": "a",
        "row_id": 1, "end_reason": "r", "system_prompt": None, "patch": {}, "tool_pin": None, "messages": [],
        "cooldown": WorkerCooldown(cooldown_until=1.0), "snapshot": WorkerCooldownSnapshot(session_exists=True),
        "streak": 0, "count": 0, "deadline": None, "peer": ConversationPeer(session_key="k", source="cli"),
        "include_ancestors": False, "include_inactive": False, "repair_alternation": False, "include_row_ids": False,
        "include_compacted": False, "compaction": WorkerCompaction(messages=[]), "publication": PUBLICATION,
        "compression_lock_holder": None, "turn_lease_holder": None, "turn_lease_ttl_seconds": 300.0,
        "secret": "s" * 16, "profile_id": "p", "pid": 1, "birth": 1.0, "principal": "p", "max_concurrent_children": 1,
        "max_spawn_depth": 1, "task": "t", "worker_pid": 1, "worker_birth": 1.0, "owner_started_at": None, "delegation_id": "d",
        "dispatch": WorkerDelegationDispatch(delegation_id="d", task={}, dispatched_at=1.0, session_key="",
                                             parent_session_id=SESSION, origin_ui_session_id="", origin_session_id=""),
        "completion": WorkerDelegationCompletion(event={}, result={}),
        "child": WorkerDelegationChild(delegation_id="d", entry={}), "claim": WorkerDelegationClaim(delegation_id="d", claim_id="c"),
    }
    return values[name]


def test_slow_receipt_attributes_the_transaction_and_payload(backend, scope_a, frozen, monkeypatch, caplog):
    from persistence.sqlite._holder import StoreHolder

    store = backend.open(scope_a)
    epoch = seed_store(store)
    monkeypatch.setattr(StoreHolder, "_SLOW_WRITE_LOG_S", 0, raising=False)
    assert store.worker_executions.compression_watermark(**ident(epoch, 1)) == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any("slow write held the writer mutex" in line and "begin " in line
               and "callback " in line and "commit " in line for line in messages)
    assert any("worker receipt compression.watermark (2 payload bytes" in line
               and "sequence 1" in line for line in messages)
    caplog.clear()
    with pytest.raises(AuthorityRefusal):
        store.worker_executions.compression_watermark(**ident(epoch, 4))
    assert any("slow write held the writer mutex" in record.getMessage()
               and "(failed)" in record.getMessage() for record in caplog.records)


def test_history_projection_leaves_the_writer_available(backend, scope_a, monkeypatch):
    from threading import Event
    from concurrent.futures import ThreadPoolExecutor
    from persistence.sqlite.conversation._store import messages
    from tests.fixtures.storage_seed import seed_messages

    store = backend.open(scope_a)
    epoch = seed_store(store)
    entered, resume = Event(), Event()
    project = messages._rows_to_conversation

    def pause_projection(*args, **kwargs):
        entered.set()
        assert resume.wait(60)
        return project(*args, **kwargs)

    monkeypatch.setattr(messages, "_rows_to_conversation", pause_projection)
    with ThreadPoolExecutor() as pool:
        history = pool.submit(store.worker_executions.compression_history, **ident(epoch),
                              target_session_id=SESSION, include_ancestors=False, include_inactive=False,
                              repair_alternation=False, include_row_ids=True, include_compacted=False)
        try:
            assert entered.wait(60)
            # The 5-second assertion is shorter than the simulated stall so the base fails deterministically.
            pool.submit(seed_messages, store, SESSION, {"role": "user", "content": "during projection"}).result(timeout=5)
        finally:
            resume.set()
        assert [row["content"] for row in history.result(timeout=60)] == ["during projection"]


def test_committed_history_replay_needs_no_reader(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    epoch = seed_store(store)
    kwargs = dict(ident(epoch), target_session_id=SESSION, include_ancestors=False, include_inactive=False,
                  repair_alternation=False, include_row_ids=True, include_compacted=False)
    result = store.worker_executions.compression_history(**kwargs)
    def no_reader(**kwargs):
        pytest.fail("exact replay attempted to borrow a reader")
    monkeypatch.setattr(store.holder(), "_read_ctx", no_reader)
    assert store.worker_executions.compression_history(**kwargs) == result


def test_claim_origin_skips_history_and_keeps_first_parent(backend, scope_a):
    from dataclasses import replace

    store = backend.open(scope_a)
    epoch = seed_store(store)
    workers = store.worker_executions
    for sequence in (1, 2):
        workers.compression_history(**ident(epoch, sequence), target_session_id=SESSION,
                                    include_ancestors=False, include_inactive=False, repair_alternation=False,
                                    include_row_ids=True, include_compacted=False)
    assert workers.claim_origin(execution_id=EXECUTION, session_id=SESSION) == SESSION
    parent = SESSION
    for sequence, child in enumerate((CHILD, "grandchild"), start=3):
        assert store.coordination.try_acquire_compression_lock(session_id=parent, holder=LOCK, ttl_seconds=600)
        workers.publish_compression_child(**ident(epoch, sequence, session_id=parent),
                                          publication=replace(PUBLICATION, child_session_id=SessionId(child)))
        assert workers.claim_origin(execution_id=EXECUTION, session_id=child) == SESSION
        parent = child


@pytest.mark.asyncio
async def test_committed_history_replay_leaves_peer_mutations_available(backend, scope_a, scope_b, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    store, peer = backend.open(scope_a), backend.open(scope_b)
    epoch, peer_epoch = seed_store(store), seed_store(peer)
    kwargs = dict(ident(epoch), target_session_id=SESSION, include_ancestors=False, include_inactive=False,
                  repair_alternation=False, include_row_ids=True, include_compacted=False)
    history = store.worker_executions.compression_history
    expected = history(**kwargs)
    entered, release = Event(), Event()

    def slow_replay(**params):
        result = history(**params)
        entered.set()
        assert release.wait(60)
        return result

    monkeypatch.setattr(store.worker_executions, "compression_history", slow_replay)
    with ThreadPoolExecutor(1) as mutations:
        monkeypatch.setattr(store, "executor", mutations)
        monkeypatch.setattr(peer, "executor", mutations)
        retry = asyncio.create_task(store.aio.worker_executions.compression_history(**kwargs))
        try:
            assert await asyncio.to_thread(entered.wait, 60)
            # Five-second exception distinguishes peer progress from the simulated 60-second stall.
            await asyncio.wait_for(peer.aio.worker_executions.finish(**ident(peer_epoch)), 5)
        finally:
            release.set()
            assert await retry == expected


@pytest.mark.parametrize("change_on_last_read", [False, True])
def test_history_progresses_despite_concurrent_commits(backend, scope_a, monkeypatch, change_on_last_read):
    from persistence.sqlite.conversation._store import messages
    from tests.fixtures.storage_seed import seed_messages

    store = backend.open(scope_a)
    epoch = seed_store(store)
    history = store.worker_executions.compression_history
    params = dict(ident(epoch), target_session_id=SESSION, include_ancestors=False, include_inactive=False,
                  repair_alternation=False, include_row_ids=True, include_compacted=False)
    project = messages._rows_to_conversation
    calls = []

    def concurrent_commit(*args, **kwargs):
        calls.append(True)
        assert len(calls) <= 4, "unrelated writes kept restarting the history read"
        if len(calls) == 1:
            seed_messages(store, SESSION, {"role": "user", "content": "new"})
        elif len(calls) == 3 and change_on_last_read:
            seed_messages(store, SESSION, {"role": "user", "content": "last"})
        elif not change_on_last_read or len(calls) <= 3:
            store.holder()._execute_write(lambda c: c.execute(
                "UPDATE worker_executions SET status=status WHERE execution_id=?", (EXECUTION,)))
        return project(*args, **kwargs)

    monkeypatch.setattr(messages, "_rows_to_conversation", concurrent_commit)
    answer = history(**params)
    expected = ["new", "last"] if change_on_last_read else ["new"]
    assert [row["content"] for row in answer] == expected
    count = len(calls)
    assert history(**params) == answer
    assert len(calls) == count


def test_context_releases_reader_before_decoding_session(backend, scope_a, monkeypatch):
    from persistence.sqlite.conversation._store import core

    store = backend.open(scope_a)
    epoch = seed_store(store)
    decode = core._session_row_dict

    def decode_after_release(row):
        assert getattr(store.holder()._snapshot_pins, "borrowed", None) is None
        return decode(row)

    monkeypatch.setattr(core, "_session_row_dict", decode_after_release)
    context = store.worker_executions.compression_session_context(**ident(epoch), target_session_id=SESSION)
    assert context["id"] == SESSION
