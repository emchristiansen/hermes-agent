"""Single-row routing save fast path.

Metadata-only per-turn writes (get_or_create_session's healthy-path
``updated_at`` bump, ``update_session``) persist through a single-row
UPSERT instead of rewriting the whole routing index. These tests prove
the write-skipping never loses a NEEDED write: changed values always
land in state.db, and restart rebinding works even when the legacy
sessions.json mirror lagged behind (or never existed).
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from persistence.core.errors import StoreUnavailable


def _source(user_id: str = "user-1") -> SessionSource:
    return SessionSource(
        platform=Platform.LOCAL,
        chat_id="cli",
        chat_name="CLI",
        chat_type="dm",
        user_id=user_id,
    )


def _make_store(tmp_path, monkeypatch, **config_kwargs) -> SessionStore:
    # The routing index is pinned to HERMES_HOME's store (#66887 recovery
    # fix); point it at the test tmp so the ambient and routing stores are
    # the same file, matching the store this harness inspects.
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    return SessionStore(
        sessions_dir=tmp_path / "sessions",
        config=GatewayConfig(**config_kwargs),
    )


def _routing_row(store: SessionStore, session_key: str) -> dict:
    rows = store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
    return json.loads(rows[session_key])


def test_mirror_write_does_not_exclude_fast_upserts(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch, write_sessions_json=True)
    try:
        entry = store.get_or_create_session(_source())
        write = store._save_sessions_json

        def mirror(data):
            assert not store._save_lock.locked()
            store.update_session(entry.session_key, last_prompt_tokens=37)
            write(data)

        monkeypatch.setattr(store, "_save_sessions_json", mirror)
        store._save_entries()
        assert _routing_row(store, entry.session_key)["last_prompt_tokens"] == 37
    finally:
        store.close_all_db_handles()


def test_older_upsert_cannot_shadow_file_fallback_on_restart(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    key = store.get_or_create_session(_source()).session_key
    routing = store._routing_persistence.routing
    # Model a new route with no existing database row.
    routing.replace_routing_entries({}, routing_scope=store._routing_scope())
    with store._lock:
        older = store._next_routing_generation_locked()
        snapshot, generation = store._snapshot_routing_locked()
    stale = dict(snapshot[key], last_prompt_tokens=1)
    snapshot[key]["last_prompt_tokens"] = 2
    write = store._save_sessions_json
    checked = threading.Event()
    lock = store._save_lock

    class ObservedLock:
        def __enter__(self):
            return lock.__enter__()

        def __exit__(self, *exc):
            lock.__exit__(*exc)
            checked.set()

    def unavailable(*args, **kwargs):
        raise OSError("injected SQLite replacement failure")

    def fallback(data):
        checked.clear()
        delayed.append(pool.submit(store._save_entry, key, entry_data=stale, revision=older))
        # The older writer has either committed or released the lock to wait for this fallback.
        assert checked.wait(timeout=60)
        write(data)

    delayed = []
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:
            patch.setattr(store, "_save_lock", ObservedLock())
            patch.setattr(routing, "replace_routing_entries", unavailable)
            patch.setattr(store, "_save_sessions_json", fallback)
            store._persist_routing_data(snapshot, generation)
            delayed[0].result(timeout=60)
    finally:
        store.close_all_db_handles()
    restarted = _make_store(tmp_path, monkeypatch)
    try:
        restarted._ensure_loaded()
        assert restarted._entries[key].last_prompt_tokens == 2
    finally:
        restarted.close_all_db_handles()


class TestChangedValuesAlwaysPersist:
    def test_update_session_persists_last_prompt_tokens_to_db(
        self, tmp_path, monkeypatch
    ):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        store.update_session(entry.session_key, last_prompt_tokens=54321)

        durable = _routing_row(store, entry.session_key)
        assert durable["last_prompt_tokens"] == 54321
        store.close_all_db_handles()

    def test_healthy_path_bump_persists_updated_at_to_db(
        self, tmp_path, monkeypatch
    ):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        before = _routing_row(store, entry.session_key)["updated_at"]

        # Second lookup takes the healthy-path metadata-only save.
        again = store.get_or_create_session(_source())
        assert again.session_id == entry.session_id

        after = _routing_row(store, entry.session_key)["updated_at"]
        assert after >= before
        # The row reflects the in-memory bump, not a stale copy.
        assert after == again.updated_at.isoformat()
        store.close_all_db_handles()

    def test_fast_path_survives_restart_across_stores(
        self, tmp_path, monkeypatch
    ):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        store.update_session(entry.session_key, last_prompt_tokens=777)
        store.close_all_db_handles()

        restarted = _make_store(tmp_path, monkeypatch)
        rebound = restarted.get_or_create_session(_source())
        assert rebound.session_id == entry.session_id
        assert rebound.last_prompt_tokens == 777
        restarted.close_all_db_handles()


class TestRestartRebindWithoutMirror:
    def test_rebind_works_when_mirror_lagged_fast_path_writes(
        self, tmp_path, monkeypatch
    ):
        """The fast path skips sessions.json; state.db alone must rebind."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        sessions_json = tmp_path / "sessions" / "sessions.json"
        assert sessions_json.exists()  # structural save wrote the mirror

        # Remove the mirror, then do fast-path-only writes: they must NOT
        # recreate it (proves the fast path ran) and must not need it.
        sessions_json.unlink()
        store.update_session(entry.session_key, last_prompt_tokens=42)
        again = store.get_or_create_session(_source())
        assert again.session_id == entry.session_id
        assert not sessions_json.exists()
        store.close_all_db_handles()

        restarted = _make_store(tmp_path, monkeypatch)
        rebound = restarted.get_or_create_session(_source())
        assert rebound.session_id == entry.session_id
        assert rebound.last_prompt_tokens == 42
        restarted.close_all_db_handles()

    def test_compression_heal_takes_full_path_and_updates_mirror(
        self, tmp_path, monkeypatch
    ):
        """A heal rewrites session_id, so it must bypass the fast path.

        The fast path persists state.db only; if a heal took it, the
        sessions.json mirror would keep the ended parent id until the
        next structural save (indefinitely on a healthy key).
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        healed_id = entry.session_id + "_child"
        monkeypatch.setattr(
            store,
            "_compression_tip_for_session_id",
            lambda sid: healed_id if sid == entry.session_id else sid,
        )

        again = store.get_or_create_session(_source())
        assert again.session_id == healed_id

        assert _routing_row(store, entry.session_key)["session_id"] == healed_id
        sessions_json = tmp_path / "sessions" / "sessions.json"
        data = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert data[entry.session_key]["session_id"] == healed_id
        store.close_all_db_handles()

    def test_structural_save_still_rewrites_mirror(self, tmp_path, monkeypatch):
        store = _make_store(tmp_path, monkeypatch)
        first = store.get_or_create_session(_source())
        fresh = store.get_or_create_session(_source(), force_new=True)
        assert fresh.session_id != first.session_id

        sessions_json = tmp_path / "sessions" / "sessions.json"
        data = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert data[fresh.session_key]["session_id"] == fresh.session_id
        store.close_all_db_handles()


class TestFallbacks:
    def test_no_db_falls_back_to_full_rewrite(self, tmp_path, monkeypatch):
        """DB-less installs keep sessions.json durable every turn."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        store.close_all_db_handles()
        store._db = None

        store.update_session(entry.session_key, last_prompt_tokens=99)

        sessions_json = tmp_path / "sessions" / "sessions.json"
        data = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert data[entry.session_key]["last_prompt_tokens"] == 99

    def test_failed_upsert_falls_back_to_full_rewrite(
        self, tmp_path, monkeypatch
    ):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        def boom(*args, **kwargs):
            raise StoreUnavailable("disk on fire")

        monkeypatch.setattr(store._routing_persistence.routing, "upsert_routing_entry", boom)
        store.update_session(entry.session_key, last_prompt_tokens=1234)

        # The full rewrite carried the change to both stores.
        sessions_json = tmp_path / "sessions" / "sessions.json"
        data = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert data[entry.session_key]["last_prompt_tokens"] == 1234
        assert _routing_row(store, entry.session_key)["last_prompt_tokens"] == 1234
        store.close_all_db_handles()


class TestPeerRecordConsistency:
    def test_update_session_records_peer_fields_snapshotted_under_lock(
        self, tmp_path, monkeypatch
    ):
        """Peer fields must come from one lock-held snapshot, not late reads.

        The peer record runs outside ``_lock``; a concurrent reset that
        rewrites the entry in that window must not produce a torn
        old/new field mix in the recorded row.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        original_id = entry.session_id

        recorded = []
        monkeypatch.setattr(
            store,
            "_record_gateway_session_peer",
            lambda sid, key, origin, display_name=None, **_kw: recorded.append(
                (sid, key, display_name)
            ),
        )
        orig_save_entry = store._save_entry

        def swap_then_save(key):
            # Simulate a concurrent reset landing after update_session
            # released _lock but before the peer record runs.
            with store._lock:
                store._entries[key].session_id = "reset-rewrote-me"
            orig_save_entry(key)

        monkeypatch.setattr(store, "_save_entry", swap_then_save)
        store.update_session(entry.session_key, last_prompt_tokens=5)

        assert recorded == [
            (original_id, entry.session_key, entry.display_name)
        ]
        store.close_all_db_handles()


class TestGenerationOrdering:
    def test_upsert_skipped_when_newer_full_snapshot_persisted(
        self, tmp_path, monkeypatch
    ):
        """A full snapshot taken after our serialize point must win.

        Its copy of the key is same-or-newer, so writing ours would
        regress it. Simulated by advancing _persisted_routing_generation
        past the generation captured at serialize time.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        calls = []
        monkeypatch.setattr(
            store._routing_persistence.routing,
            "upsert_routing_entry",
            lambda *a, **k: calls.append((a, k)),
        )
        store._persisted_routing_generation = store._routing_generation + 1

        store._save_entry(entry.session_key)

        assert calls == []
        store.close_all_db_handles()

    def test_restart_rebind_after_skipped_idempotent_write(
        self, tmp_path, monkeypatch
    ):
        """A skipped fast-path write never orphans the session on restart.

        The skip only fires when a newer FULL snapshot — which contains
        this key — already persisted, so state.db can always rebind.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        calls = []
        monkeypatch.setattr(
            store._routing_persistence.routing,
            "upsert_routing_entry",
            lambda *a, **k: calls.append(a),
        )
        store._persisted_routing_generation = store._routing_generation + 1
        store._save_entry(entry.session_key)
        assert calls == []  # the idempotent write was skipped
        store.close_all_db_handles()

        restarted = _make_store(tmp_path, monkeypatch)
        rebound = restarted.get_or_create_session(_source())
        assert rebound.session_id == entry.session_id
        restarted.close_all_db_handles()

    def test_upsert_proceeds_at_current_generation(self, tmp_path, monkeypatch):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        calls = []
        monkeypatch.setattr(
            store._routing_persistence.routing,
            "upsert_routing_entry",
            lambda key, entry_json, **k: calls.append((key, entry_json, k)),
        )

        store._save_entry(entry.session_key)

        assert len(calls) == 1
        key, entry_json, kwargs = calls[0]
        assert key == entry.session_key
        assert json.loads(entry_json)["session_id"] == entry.session_id
        assert kwargs["routing_scope"] == store._routing_scope()
        store.close_all_db_handles()

    def test_missing_key_is_a_noop(self, tmp_path, monkeypatch):
        store = _make_store(tmp_path, monkeypatch)
        store._ensure_loaded()

        calls = []
        monkeypatch.setattr(
            store._routing_persistence.routing,
            "upsert_routing_entry",
            lambda *a, **k: calls.append(a),
        )

        store._save_entry("agent:main:local:nope")

        assert calls == []
        store.close_all_db_handles()


class _GatedSaveLock:
    """``_save_lock`` wrapper that parks one thread at lock entry.

    The parked thread has already serialized its entry (and taken its
    revision) under ``_lock``, so this deterministically reproduces a
    delayed write: the writer sits between its serialize point and the
    durable-write section while other writers run to completion.
    """

    def __init__(self, inner: threading.Lock) -> None:
        self._inner = inner
        self.gated_thread: threading.Thread | None = None
        self.reached = threading.Event()
        self.release = threading.Event()

    def __enter__(self):
        if threading.current_thread() is self.gated_thread:
            self.reached.set()
            assert self.release.wait(timeout=5), "gated writer never released"
        return self._inner.__enter__()

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)


class TestDelayedWriteOrdering:
    def test_reverse_completion_fast_saves_keep_newer_entry(
        self, tmp_path, monkeypatch
    ):
        """Two same-key fast saves completing in reverse order.

        The older save serializes first but its UPSERT is delayed past
        the newer save's. Its revision is below the newer one recorded
        in ``_fast_persisted_entries``, so it must skip — the newer
        entry_json stays in state.db.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        gate = _GatedSaveLock(store._save_lock)
        store._save_lock = gate
        older = threading.Thread(
            target=store.update_session,
            args=(entry.session_key,),
            kwargs={"last_prompt_tokens": 1},
        )
        gate.gated_thread = older
        older.start()
        # The older save has serialized last_prompt_tokens=1 and parked
        # before its UPSERT; the newer save now runs to completion.
        assert gate.reached.wait(timeout=5)
        store.update_session(entry.session_key, last_prompt_tokens=2)

        gate.release.set()
        older.join(timeout=5)
        assert not older.is_alive()

        assert _routing_row(store, entry.session_key)["last_prompt_tokens"] == 2
        store.close_all_db_handles()

    def test_delayed_full_rewrite_folds_in_newer_fast_save(
        self, tmp_path, monkeypatch
    ):
        """A full rewrite landing after a later-serialized fast save.

        The rewrite's snapshot predates the fast save, so replaying it
        verbatim would regress the key. ``_persist_routing_data`` must
        fold the newer fast record into the rewrite — in state.db and in
        the sessions.json mirror.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        with store._lock:
            data, generation = store._snapshot_routing_locked()
        store.update_session(entry.session_key, last_prompt_tokens=7)

        # The delayed full rewrite lands last.
        store._persist_routing_data(data, generation)

        assert _routing_row(store, entry.session_key)["last_prompt_tokens"] == 7
        sessions_json = tmp_path / "sessions" / "sessions.json"
        mirror = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert mirror[entry.session_key]["last_prompt_tokens"] == 7
        store.close_all_db_handles()

    def test_delayed_fast_save_skips_after_newer_full_rewrite(
        self, tmp_path, monkeypatch
    ):
        """A fast save delayed past a full rewrite serialized after it.

        The rewrite's snapshot contains a newer copy of the key, so the
        parked UPSERT must skip instead of regressing it.
        """
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())

        upserts = []
        real_saver = store._routing_persistence.routing.upsert_routing_entry

        def counting_saver(session_key, entry_json, **kwargs):
            upserts.append(session_key)
            real_saver(session_key, entry_json, **kwargs)

        monkeypatch.setattr(
            store._routing_persistence.routing, "upsert_routing_entry", counting_saver
        )
        gate = _GatedSaveLock(store._save_lock)
        store._save_lock = gate
        older = threading.Thread(
            target=store.update_session,
            args=(entry.session_key,),
            kwargs={"last_prompt_tokens": 1},
        )
        gate.gated_thread = older
        older.start()
        assert gate.reached.wait(timeout=5)

        # A full rewrite serialized after the parked save persists first.
        with store._lock:
            store._entries[entry.session_key].last_prompt_tokens = 2
        store._save_entries()

        gate.release.set()
        older.join(timeout=5)
        assert not older.is_alive()

        assert upserts == []  # the delayed UPSERT was skipped
        assert _routing_row(store, entry.session_key)["last_prompt_tokens"] == 2
        store.close_all_db_handles()


def test_session_field_writes_leave_the_index_available_and_the_mirror_alone(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source())
    key = entry.session_key
    mirror = (store.sessions_dir / "sessions.json").read_bytes()
    routing = store._routing_persistence.routing
    original = routing.upsert_routing_entry
    writes = []

    def upsert(key, data, **kwargs):
        assert store._lock.acquire(blocking=False)
        store._lock.release()
        writes.append(key)
        return original(key, data, **kwargs)

    monkeypatch.setattr(routing, "upsert_routing_entry", upsert)
    assert store.set_session_metadata(key, "cwd", "/work")
    store.set_model_override(key, {"model": "test-model"})
    assert store.set_prompt_pin(key, {"version": 1, "context_key": "key", "context_prompt": "text",
                                      "redact_pii": False})
    first = store.mark_turn_active(key)
    assert first and store.clear_turn_active(key, first)
    assert store.mark_turn_active(key) and store.discard_active_turn_markers() == 1
    assert store.mark_turn_active(key) and store.recover_interrupted_turns() == 1
    assert writes == [key] * 9
    assert (store.sessions_dir / "sessions.json").read_bytes() == mirror
    row = _routing_row(store, key)
    assert row["metadata"]["cwd"] == "/work"
    assert row["model_override"]["model"] == "test-model"
    assert row["prompt_pin"]["context_key"] == "key"
    assert row["active_turn_token"] is None and row["resume_pending"]
    store.close_all_db_handles()


def test_structural_commits_release_the_session_lock(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from gateway.session import SessionEntry

    store = _make_store(tmp_path, monkeypatch)
    origin = SessionSource(platform=Platform.TELEGRAM, chat_id="123")
    entry = store.get_or_create_session(origin)
    key = entry.session_key
    original = store._save_sessions_json
    snapshots = []

    def mirror(data):
        assert store._lock.acquire(blocking=False)
        store._lock.release()
        snapshots.append({k: v["session_id"] for k, v in data.items()})
        original(data)

    monkeypatch.setattr(store, "_save_sessions_json", mirror)
    child = store.advance_compression_session(key, entry.session_id, "child")
    assert child and snapshots[-1][key] == "child"
    store._publish_transcript_reroute("child", "next")
    assert snapshots[-1][key] == "next"
    replacement = store.reset_session(key)
    assert snapshots[-1][key] == replacement.session_id
    assert store.restore_route(child, expected_session_id=replacement.session_id)
    assert snapshots[-1][key] == "next"
    assert store.release_route(key, "next") and key not in snapshots[-1]
    aged = datetime.now() - timedelta(days=20)
    for name in ("old", "drop", "idle"):
        k = f"agent:{name}:telegram:dm:1"
        store._entries[k] = SessionEntry(k, name, aged, aged)
    assert store.rekey_profile_routing("old", "new") == 1
    assert snapshots[-1]["agent:new:telegram:dm:1"] == "old"
    assert store.purge_profile_routing("new") == 1
    assert "agent:new:telegram:dm:1" not in snapshots[-1]
    assert store.remove_by_session_id("drop") == 1
    assert store.prune_old_entries(5) == 1 and snapshots[-1] == {}
    assert len(snapshots) == 9
    store.close_all_db_handles()


def test_reader_sees_only_durable_marker_while_a_second_field_changes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source())
    key = entry.session_key
    writing, proceed = threading.Event(), threading.Event()
    routing = store._routing_persistence.routing
    original = routing.upsert_routing_entry

    def park(key, data, **kwargs):
        writing.set()
        assert proceed.wait(10)
        return original(key, data, **kwargs)

    monkeypatch.setattr(routing, "upsert_routing_entry", park)
    with ThreadPoolExecutor(3) as pool:
        marker = pool.submit(store.mark_turn_active, key)
        try:
            assert writing.wait(10)
            update = pool.submit(store.set_session_metadata, key, "cwd", "/new")
            read = pool.submit(store.lookup_by_session_key, key)
            assert read.result(timeout=10).active_turn_token is None
        finally:
            proceed.set()
        assert update.result()
        token = marker.result()
    assert token and _routing_row(store, key)["active_turn_token"] == token
    assert _routing_row(store, key)["metadata"]["cwd"] == "/new"
    store.close_all_db_handles()


def test_discard_commits_only_changed_routes_as_one_batch(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    entries = [store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id=str(n)))
               for n in range(3)]
    keys = {entry.session_key for entry in entries[:2]}
    for key in keys:
        assert store.mark_turn_active(key)
    routing = store._routing_persistence.routing
    original = routing.upsert_routing_entries
    batches = []

    def batch(rows, *, routing_scope):
        assert store._lock.acquire(blocking=False)
        store._lock.release()
        batches.append(set(rows))
        return original(rows, routing_scope=routing_scope)

    monkeypatch.setattr(routing, "upsert_routing_entries", batch)
    assert store.discard_active_turn_markers() == 2
    assert batches == [keys]
    assert all(_routing_row(store, key)["active_turn_token"] is None for key in keys)
    store.close_all_db_handles()


def test_overlapping_compression_advance_is_durable_on_return(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id="first"))
    key, parent = entry.session_key, entry.session_id
    gate = _GatedSaveLock(store._mirror_lock)
    store._mirror_lock = gate

    def first():
        gate.gated_thread = threading.current_thread()
        return store.advance_compression_session(key, parent, "child")

    with ThreadPoolExecutor() as pool:
        pending = pool.submit(first)
        try:
            assert gate.reached.wait(5)
            assert store.advance_compression_session(key, parent, "child").session_id == "child"
            restarted = _make_store(tmp_path, monkeypatch)
            try:
                assert restarted.peek_session_id(key) == "child"
            finally:
                restarted.close_all_db_handles()
        finally:
            gate.release.set()
        assert pending.result().session_id == "child"
    store.close_all_db_handles()


def test_reset_orders_replacement_after_turn_marker_publication(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id="first"))
    key = entry.session_key
    writing, proceed = threading.Event(), threading.Event()
    routing = store._routing_persistence.routing
    original = routing.upsert_routing_entry
    gate = _GatedSaveLock(store._candidate_gate)
    store._candidate_write_lock = gate

    def paused_upsert(*args, **kwargs):
        writing.set()
        assert proceed.wait(10)
        return original(*args, **kwargs)

    def reset():
        gate.gated_thread = threading.current_thread()
        return store.reset_session(key)

    monkeypatch.setattr(routing, "upsert_routing_entry", paused_upsert)
    with ThreadPoolExecutor() as pool:
        marker = pool.submit(store.mark_turn_active, key)
        try:
            assert writing.wait(5)
            replacement = pool.submit(reset)
            assert gate.reached.wait(5)
            proceed.set()
            token = marker.result(timeout=5)
            restarted = _make_store(tmp_path, monkeypatch)
            try:
                durable = restarted.lookup_by_session_key(key)
                assert durable.session_id == entry.session_id
                assert durable.active_turn_token == token and token is not None
            finally:
                restarted.close_all_db_handles()
        finally:
            proceed.set()
            gate.release.set()
        new_entry = replacement.result()
    assert new_entry.session_id != entry.session_id
    store.close_all_db_handles()
    restarted = _make_store(tmp_path, monkeypatch)
    assert restarted.lookup_by_session_key(key).active_turn_token is None
    assert restarted.peek_session_id(key) == new_entry.session_id
    restarted.close_all_db_handles()


@pytest.mark.parametrize("failure", [StoreUnavailable, TypeError])
def test_batch_upsert_only_falls_back_for_store_failures(tmp_path, monkeypatch, failure):
    store = _make_store(tmp_path, monkeypatch)
    entries = [store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id=chat))
               for chat in ("first", "second")]
    tokens = [store.mark_turn_active(entry.session_key) for entry in entries]

    def broken(*args, **kwargs):
        raise failure("routing batch failed")

    monkeypatch.setattr(store._routing_persistence.routing, "upsert_routing_entries", broken)
    if failure is StoreUnavailable:
        assert store.discard_active_turn_markers() == len(entries)
        mirror = json.loads((store.sessions_dir / "sessions.json").read_text())
        assert all(mirror[e.session_key]["active_turn_token"] is None for e in entries)
        expected = [None] * len(entries)
    else:
        with pytest.raises(TypeError, match="routing batch failed"):
            store.discard_active_turn_markers()
        expected = tokens
    assert [_routing_row(store, e.session_key)["active_turn_token"] for e in entries] == expected
    store.close_all_db_handles()


def test_loop_lookup_completes_while_turn_marker_waits_for_sqlite(tmp_path, monkeypatch):
    import asyncio
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    from persistence_assembly import store_location

    # Bound the rendezvous so a reader regression releases the fixture writer on failure.
    rendezvous_seconds = 10
    store = _make_store(tmp_path, monkeypatch)
    try:
        entry = store.get_or_create_session(_source())
        key = entry.session_key
        writing = threading.Event()
        routing = store._routing_persistence.routing
        upsert = routing.upsert_routing_entry

        def observe_write(*args, **kwargs):
            writing.set()
            return upsert(*args, **kwargs)

        async def lookup():
            return store.lookup_by_session_key(key).active_turn_token

        monkeypatch.setattr(routing, "upsert_routing_entry", observe_write)
        path = store_location(store.persistence.scope)
        assert path.is_relative_to(tmp_path)
        with ThreadPoolExecutor(2) as pool, closing(sqlite3.connect(path)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            marker = pool.submit(store.mark_turn_active, key)
            try:
                assert writing.wait(rendezvous_seconds)
                assert pool.submit(asyncio.run, lookup()).result(timeout=rendezvous_seconds) is None
                assert not marker.done()
            finally:
                writer.rollback()
            token = marker.result(timeout=rendezvous_seconds)
        assert token and _routing_row(store, key)["active_turn_token"] == token
    finally:
        store.close_all_db_handles()

def test_shutdown_retries_failed_deferred_save_and_strips_retired_mirror(tmp_path, monkeypatch):
    import asyncio
    import pytest
    from gateway.session_persistence import register_gateway_loop

    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source())
    key, sid = entry.session_key, entry.session_id
    assert sid in store.persistence.sessions.delete(sid, media_root=str(tmp_path / "media"))
    store.close_all_db_handles()

    store = _make_store(tmp_path, monkeypatch)
    store._write_sessions_json = False
    mirror = store.sessions_dir / "sessions.json"
    assert key in json.loads(mirror.read_text())

    writing, release = threading.Event(), threading.Event()

    def unavailable(*args, **kwargs):
        writing.set()
        assert release.wait(60)
        raise OSError("injected routing write failure")

    async def scenario():
        register_gateway_loop(asyncio.get_running_loop())
        try:
            with monkeypatch.context() as patch:
                patch.setattr(type(store.persistence.routing), "replace_routing_entries", unavailable)
                patch.setattr(store, "_save_sessions_json", unavailable)
                store._ensure_loaded()
                try:
                    assert await asyncio.to_thread(writing.wait, 60)
                    with store._lock:
                        newer = store._snapshot_routing_locked()
                        store._pending_routing_save = newer
                finally:
                    release.set()
                with pytest.raises(OSError, match="injected"):
                    await store._routing_flush_future
                assert store._pending_routing_save is newer
                assert store._pending_strip_retired_mirror
            await store.finish_routing_saves()
            assert store._pending_routing_save is None
            assert not store._pending_strip_retired_mirror
        finally:
            register_gateway_loop(None)
            store.close_all_db_handles()

    asyncio.run(scenario())
    assert key not in json.loads(mirror.read_text())
    restarted = _make_store(tmp_path, monkeypatch)
    try:
        assert restarted.lookup_by_session_key(key) is None
    finally:
        restarted.close_all_db_handles()
