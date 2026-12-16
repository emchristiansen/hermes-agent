"""SessionStore storage plumbing: per-profile storage interface handle resolution and the routing-index
load/save paths (state.db gateway_routing primary, sessions.json legacy mirror). Mixin split out of
``gateway/session.py``; bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import contextlib
import contextvars
import functools
import logging
import json
import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from utils import atomic_json_write

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")

# A store serializes writes, but independent profiles and lookups can make progress in parallel.
# Workers start on demand and belong to the process, not to any one gateway loop.
_ROUTING_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gateway-routing")


def submit_routing(func, /, *args, **kwargs) -> asyncio.Future:
    """Keep the caller's profile scope without queuing behind unrelated default-pool work."""
    call = functools.partial(func, *args, **kwargs)
    return asyncio.get_running_loop().run_in_executor(_ROUTING_POOL, contextvars.copy_context().run, call)

# "Nothing pinned" sentinel: lets the resolvers tell "resolve from the active scope" from a deliberate
# ``store._db = x`` (a store handle the readers use as is, or None for the JSONL fallback).
_DB_UNPINNED = object()

# Self-documenting sentinel written first into sessions.json; "_" keys are skipped on load.
_SESSIONS_JSON_README = (
    "LEGACY MIRROR of the gateway routing index (the primary copy lives in the gateway_routing "
    "table in ~/.hermes/state.db). Maps messaging session keys (agent:main:<platform>:...) to "
    "active session IDs. This is NOT the session list. ALL sessions (CLI, TUI, and gateway) live "
    "in ~/.hermes/state.db and are shown by `hermes sessions list` and `/sessions`. Disable this "
    "file with `gateway.write_sessions_json: false` in config.yaml."
)


class GatewayLoopRoutingWrite(RuntimeError):
    """Synchronous routing persistence was requested on the gateway owner loop."""


def require_routing_worker(owner):
    if owner is None:
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        return
    if running is owner:
        raise GatewayLoopRoutingWrite("synchronous routing persistence on the gateway loop")


async def initialize_routing(store):
    """Complete the one cold index load before the owner exposes synchronous routing readers."""
    store._routing_owner_loop = asyncio.get_running_loop()
    await submit_routing(store._ensure_loaded)


async def clear_routing_yolo(store, session_key):
    """Release the store lock with the toggle cleared so live revocation can follow without yielding."""
    while not (store._loaded and store._lock.acquire(blocking=False)):
        await submit_routing(store._ensure_loaded)
    try:
        entry = store._entry_locked(session_key)
        if entry is None or entry.yolo is None:
            return False
        entry.yolo = None
        return True
    finally:
        store._lock.release()


_gateway_loop = None


def register_gateway_loop(loop):
    global _gateway_loop
    _gateway_loop = weakref.ref(loop) if loop is not None else None


def _on_gateway_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return _gateway_loop is not None and _gateway_loop() is loop


@contextlib.contextmanager
def routing_lock(store):
    """Drain any rewrite queued by a first routing lookup once the caller releases the index."""
    try:
        with store._lock:
            yield
    finally:
        if (getattr(store, "_pending_routing_save", None) is not None
                or getattr(store, "_pending_strip_retired_mirror", False)):
            store._flush_pending_save()


def authority_persistence(authority):
    """*authority*'s storage interface handle, the one it was built with."""
    return authority.persistence


def owner_snapshot(store):
    """Reject an ownership decision if its profile read crossed durable versions."""
    from gateway.session_route_retry import OwnerReadAdvanced
    return store.messages.read_snapshot(on_change=OwnerReadAdvanced)


def compression_owner(store, session_id):
    """The verified logical owner in this profile, or None if the transcript is unknown."""
    if not isinstance(session_id, str) or not session_id:
        return None
    with owner_snapshot(store):
        lineage = store.lineage.lineage(session_id)
    return lineage[0] if lineage else None


def same_compression_owner(store, left, right):
    """An exact transcript pin or two verified members of the same compression lineage."""
    if not isinstance(left, str) or not left or not isinstance(right, str) or not right:
        return False
    if left == right:
        return True
    with owner_snapshot(store):
        owner = compression_owner(store, left)
        return owner is not None and owner == compression_owner(store, right)


def same_delivery_owner(store, fifo, target, pin, *, admitted_fifo=None):
    """Compare the producer pin to the bound route in a single ownership snapshot."""
    if admitted_fifo is not None:
        if fifo != admitted_fifo:
            return False
        # An already verified FIFO and exact transcript retain both parts of the producer pin.
        if pin == target and isinstance(pin, str) and pin:
            return True
    with owner_snapshot(store):
        members = store.lineage.lineage(target)
        if target not in members or pin not in members:
            return False
        marks = store.bindings.binding_marks(fifo, lineage_of=target)
        if not (marks.policy or marks.legacy):
            return fifo == members[0]
        if marks.lineage_owner != fifo:
            return False
        if pin == target or store.bindings.lineage_owner(pin) == fifo:
            return True
        # Legacy adoption can bind a tip whose older compression ancestors predate the receipt.
        return fifo in members and members.index(pin) < members.index(fifo)


def owner_rule():
    """The host data the store's owner rule reads (``OwnerRule``): this machine's owner subject, the dashboard
    sign-in providers whose stamps name that owner (a plugin-registered provider counts too), and every shipped
    messaging platform's label."""
    from gateway.owner_identity import _BUNDLED_LOGINS, host_owner_subject
    from hermes_cli.dashboard_auth.registry import list_session_providers
    from persistence.authority.vocabulary import OwnerRule
    return OwnerRule(host_subject=host_owner_subject(),
                     login_providers=_BUNDLED_LOGINS | {provider.name for provider in list_session_providers()},
                     messaging_labels=_messaging_labels())


@functools.lru_cache(maxsize=1)
def _messaging_labels():
    """Every platform Hermes ships: the enum and the bundled platform plugins. A runtime-registered catalog plugin
    (hermes-mobile's ``mobile``) is not in it: its rows are routed, which excludes them."""
    from gateway.config import Platform
    bundled, aliases = Platform._scan_bundled_plugin_platforms()
    return frozenset({platform.value for platform in Platform} | set(bundled) | set(aliases))


def _is_live_system_guard(exc: BaseException) -> bool:
    """Test-isolation guard: must stay a loud failure and is never cached."""
    return isinstance(exc, RuntimeError) and "live-system guard" in str(exc)


def _fails_only_on_platform(data: dict) -> bool:
    """*data* names a platform ``Platform()`` cannot resolve yet and parses once that name is a known one."""
    from gateway.config import Platform
    from gateway.session import SessionEntry
    origin = data.get("origin")
    name = origin.get("platform") if isinstance(origin, dict) else None
    try:
        Platform(name)
        return False  # resolvable (or missing): the row is broken some other way
    except (ValueError, TypeError):
        pass
    try:
        SessionEntry.from_dict(_with_platform(data, "local"))
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _with_platform(data: dict, name: str) -> dict:
    """*data* (a routing row) with its platform fields set to *name*."""
    return {**data, "platform": name, "origin": {**data["origin"], "platform": name}}


def _held_row_entry(data: dict):
    """A held row as a ``SessionEntry`` under a stand-in platform, for platform-independent checks."""
    from gateway.session import SessionEntry
    return SessionEntry.from_dict(_with_platform(data, "local"))


def _apply_to_held_row(data: dict, mutate) -> Optional[dict]:
    """Run a platform-independent whole-index verdict (turn-marker recovery or discard) on a held row now,
    through a stand-in platform, so it reaches the row on disk even if the process exits before the
    plugin registers. The new row, or None when *mutate* left it unchanged."""
    entry = _held_row_entry(data)
    if not mutate(entry):
        return None
    return _with_platform({**data, **entry.to_dict()}, data["origin"]["platform"])


@contextlib.asynccontextmanager
async def candidate_turn(store):
    """Wait in a worker, then claim the gate for one synchronous owner-loop publication."""
    gate = store._candidate_gate

    def wait():
        with gate:
            pass

    while not gate.acquire(blocking=False):
        await asyncio.to_thread(wait)
    try:
        yield
    finally:
        gate.release()


class SessionPersistenceMixin:
    """SessionStore storage plumbing: storage interface handle resolution and routing-index load/save."""

    def retire_runtime_sessions(self, session_ids):
        """Publish committed retirement; durable fences reject delayed saves."""
        with self._lock:
            targets = set(session_ids)
            self._drop_routes_locked(self._route_keys_for_sessions_locked(targets))
            for sid in targets:
                self._session_owner_hints.pop(sid, None)

    def _route_keys_for_sessions_locked(self, session_ids) -> list[str]:
        """Every key routing to one of *session_ids*, live or held (platform not registered yet), once
        each. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        live = [key for key, entry in self._entries.items() if entry.session_id in session_ids]
        return list(dict.fromkeys(live + [key for key, data in held.items() if data["session_id"] in session_ids]))

    def _drop_routes_locked(self, keys) -> None:
        """Drop *keys* from the live index AND the held rows: a held copy left behind is written back by
        the next full save, so the route outlives its removal. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        for key in keys:
            self._entries.pop(key, None)
            held.pop(key, None)

    def fence_retired_routes(self, session_ids, *, namespace, expiring=()) -> None:
        """Durably retire *session_ids* in the routing index's own database (fences + route
        drop in one transaction). A delete committed in another profile's store fences only that
        store; the shared index lives in the launch home, so its saves need the fence here too,
        keyed by the deleting profile's routing *namespace* (``retire_gateway_routes``).
        Raises when the routing store cannot take the fence: the delete must not report success."""
        store = self._routing_persistence
        if store is None:
            raise RuntimeError("routing store unavailable for deletion fence")
        store.routing.fence_retired_routes(session_ids, namespace=namespace, expiring=expiring)

    def strip_retired_mirror_routes(self, session_ids=None) -> None:
        """Drop from an existing sessions.json every route a routing save now skips as retired
        (``route_retired``, the check ``replace_gateway_routing_entries`` applies), only those naming
        *session_ids* when given. Runs whatever ``write_sessions_json`` says and never creates the
        file: the mirror is derived, and a retired route left in it would come back through the
        next start's legacy import once a prune's fence ages out."""
        store = self._routing_persistence
        sessions_file = self.sessions_dir / "sessions.json"
        if store is None or not sessions_file.exists():
            return
        targets = None if session_ids is None else set(session_ids)
        with self._lazy("_mirror_lock", threading.Lock):
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            kept = {}
            for key, entry in data.items():
                sid = entry.get("session_id") if isinstance(entry, dict) else None
                if (key.startswith("_") or not isinstance(sid, str) or (targets is not None and sid not in targets)
                        or not store.routing.route_retired(key, json.dumps({"session_id": sid}))):
                    kept[key] = entry
            if len(kept) < len(data):
                atomic_json_write(sessions_file, kept, mode=0o600)

    def _open_persistence_for_active_scope(self, home: Optional[Path] = None):
        """Storage interface handle for the active profile scope's store. ``home`` pins the profile;
        otherwise the scope follows the context-local HERMES_HOME (resolved per call so multiplexed
        profiles reach their own store). Handles are cached per profile folder; failed opens enter
        a bounded backoff during which callers get None and keep using the JSONL fallback.

        Resolving here rather than once in ``__init__`` is the whole fix for #88532: it lets the scoping
        that the multiplexed inbound path already performs actually reach session storage.
        """
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence, profile_scope

        scope = profile_scope(home=Path(home) if home is not None else Path(get_hermes_home()))

        def _open():
            try:
                return open_persistence(scope, eager=True)
            except Exception as e:
                if not _is_live_system_guard(e):
                    print(f"[gateway] Warning: SQLite session store unavailable, falling back to JSONL: {e}")
                raise

        return self._db_handle_cache.get(scope.profile_dir, _open, non_cacheable=_is_live_system_guard)

    def _pinned_db(self):
        """Return the explicitly pinned DB (``store._db = x``), else ``_DB_UNPINNED``."""
        return getattr(self, "_db_pinned", _DB_UNPINNED)

    @property
    def _db(self):
        """The store pinned with ``store._db = x``, else None. A pin holds for every later read (tests install
        one, or disable storage with ``store._db = None``): the readers use a pinned store handle as is, and any
        other pin gives them no handle; unpinned it is None, and readers resolve the scope's handle per call so a
        multiplexed profile's writes reach its own store."""
        pinned = self._pinned_db()
        return None if pinned is _DB_UNPINNED else pinned

    @_db.setter
    def _db(self, value) -> None:
        self._db_pinned = value

    def _scoped_persistence(self):
        """The storage interface handle for the active scope: a pinned store's own, else the cached handle on
        the scope's ``state.db`` (None while its open fails)."""
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        return self._open_persistence_for_active_scope()

    @property
    def _routing_persistence(self):
        """The storage interface handle on the one store that owns the routing index, whatever scope is
        active. ``_entries`` is one flat dict holding every profile's keys, so it must persist to ONE file
        (``_routing_home``), not whichever profile is scoped — otherwise a mid-turn rewrite and the unscoped
        startup load see different copies and crash markers under a secondary profile go unrecovered. A
        pinned store still wins; bare test instances lacking the handle cache report none.

        Resolving it from the active scope made that file whichever profile happened to be scoped at the
        time: a whole-index rewrite during one profile's turn copied every other profile's routing rows into
        that profile's store, and startup — which runs unscoped — then loaded a different copy than the one
        the last writer produced. See #66887.
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        home = getattr(self, "_routing_home", None)
        try:
            if home is None:
                return self._open_persistence_for_active_scope()
            return self._open_persistence_for_active_scope(home=home)
        except (AttributeError, RuntimeError):  # a bare instance without the cache, or the live-system guard
            return None

    def _named_profile_for_key(self, session_key: Optional[str]) -> Optional[str]:
        """The non-default profile that owns *session_key*, or None (ambient store is authoritative:
        multiplexing off, or legacy ``agent:main``). Deliberately does NOT cover "that profile has
        no directory" — ownership and resolvability are separate questions for ``_persistence_for_key``."""
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        profile = self._profile_from_session_key(session_key)
        return None if not profile or profile == "default" else profile

    def _profile_home_for_key(self, session_key: Optional[str]) -> Optional[Path]:
        """HERMES_HOME of the profile owning *session_key*, or None (no named owner or
        unresolvable)."""
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            return None
        cache = self._profile_home_cache
        if profile in cache:
            return cache[profile]
        home: Optional[Path] = None
        try:
            from hermes_cli.profiles import get_profile_dir, profile_exists
            if profile_exists(profile):
                home = Path(get_profile_dir(profile))
        except Exception as exc:
            logger.debug("Could not resolve profile home for %r: %s", session_key, exc)
            home = None
        # Only hits are memoized: a profile directory can be provisioned *after* startup (enrollment
        # bridge), and a cached miss would pin that profile's rows to the ambient store for life.
        if home is not None:
            cache[profile] = home
        return home

    def _persistence_for_key(self, session_key: Optional[str]):
        """The storage interface handle on the store holding *session_key*'s rows, whatever scope is
        active (the owning profile is encoded in the key). The active scope follows the ambient
        HERMES_HOME that only the inbound message path installs; unscoped background work (expiry
        watcher) would otherwise write profile rows into the ROOT store until the stale-route self-heal
        drops a live conversation.

        Background work runs unscoped while operating on every profile's keys out of the single process-wide
        ``_entries`` dict — ``_session_housekeeping_watcher`` is the clearest case — so it reads and writes the
        ROOT store for rows that actually live under ``profiles/<name>/state.db``. The two writers then
        drift apart on the same logical session until the routing index disagrees with the row and the
        #54878 self-heal drops a live conversation (#66887).
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            # Default-profile (``agent:main``) rows belong to the launch home, not to whichever
            # profile's scope happens to be active: a scoped drain tick or cron mirror touching a
            # default chat used to write its rows into the secondary's store (#102157's picture).
            routing_home = getattr(self, "_routing_home", None)
            if routing_home is None or not getattr(self.config, "multiplex_profiles", False):
                return self._open_persistence_for_active_scope()
            try:
                return self._open_persistence_for_active_scope(home=routing_home)
            except (AttributeError, RuntimeError):
                return None
        home = self._profile_home_for_key(session_key)
        if home is None:
            # Falling back to the ambient store would split ONE session identity across two
            # physical stores — fail closed; callers already handle a missing store.
            logger.warning(
                "gateway.session: profile %r has no resolvable home (key %r); refusing to fall "
                "back to the ambient store", profile, session_key)
            return None
        try:
            return self._open_persistence_for_active_scope(home=home)
        except (AttributeError, RuntimeError):
            return None  # degrades to the JSONL fallback, as a failed open does

    def _owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]:
        """The routing key that owns *session_id*, or None. The published index is authoritative;
        ``_session_owner_hints`` covers the window where ownership is proven but routing not yet
        published. Deliberately lock-free: several callers already hold ``_lock``."""
        if not session_id:
            return None
        try:
            for entry in list(self._entries.values()):
                if entry.session_id == session_id:
                    return entry.session_key
        except Exception:
            pass  # bare stores / foreign entry objects in suites
        return (getattr(self, "_session_owner_hints", None) or {}).get(session_id)

    def _persistence_for_session_id(self, session_id: Optional[str]):
        """The storage interface handle on the store holding *session_id*'s row (owner from the index or a
        pre-published hint; unknown ids fall back to the ambient store)."""
        if not session_id:
            return self._scoped_persistence()
        return self._persistence_for_key(self._owner_key_for_session_id(session_id))

    @property
    def persistence(self):
        """The storage interface handle for the active profile scope, one per profile, opened on first
        use and closed by ``close_all_db_handles``; None while ``_db`` is pinned or while the handle cannot open
        (the cache's backoff decides when the next read tries again)."""
        if self._pinned_db() is not _DB_UNPINNED:
            return None
        return self._open_persistence_for_active_scope()

    def _persistence_beside(self, db):
        """The storage interface handle of *db* (a pinned store): *db* itself when it is one, else None."""
        from persistence_assembly import Persistence
        return db if isinstance(db, Persistence) else None

    def close_all_db_handles(self) -> None:
        """Close every storage interface handle this store opened (one per profile). Closing only the active scope's
        would strand secondary profiles' stores with their WAL lock held ('database is locked' on restart). A pinned
        store is the pinner's."""

        def _close(handle) -> None:
            try:
                handle.close()
            except Exception as exc:
                logger.debug("Storage handle close error during handle sweep: %s", exc)

        self._db_handle_cache.close_all(_close)

    def _ensure_loaded(self) -> None:
        """Load sessions index from disk if not already loaded."""
        with routing_lock(self):
            self._ensure_loaded_locked()

    def _flush_pending_save(self) -> None:
        """Persist any snapshot queued during a locked load/prune AFTER releasing ``_lock``.
        When called on the registered gateway event loop, offloads the state.db write to the
        routing executor so event-loop lookups never block behind a busy writer."""
        if not _on_gateway_loop():
            self._drain_routing_saves()
            return

        future = getattr(self, "_routing_flush_future", None)
        if future is not None and not future.done():
            return
        future = submit_routing(self._drain_routing_saves)
        self._routing_flush_future = future

        def finished(done):
            try:
                done.result()
            except Exception:
                logger.exception("Deferred routing save failed; the next flush will retry")
                return
            if self._routing_flush_future is done and (getattr(self, "_pending_routing_save", None)
                                                       or getattr(self, "_pending_strip_retired_mirror", False)):
                self._flush_pending_save()

        future.add_done_callback(finished)

    def _drain_routing_saves(self):
        with self._lock:
            flush_lock = getattr(self, "_routing_flush_lock", None)
            if flush_lock is None:
                if not (getattr(self, "_pending_routing_save", None)
                        or getattr(self, "_pending_strip_retired_mirror", False)):
                    return
                flush_lock = self._routing_flush_lock = threading.Lock()
        with flush_lock:
            while True:
                with self._lock:
                    pending = getattr(self, "_pending_routing_save", None)
                    strip = getattr(self, "_pending_strip_retired_mirror", False)
                    if pending is None and not strip:
                        return
                    self._pending_routing_save = None
                    self._pending_strip_retired_mirror = False
                try:
                    if pending is not None:
                        self._persist_routing_data(*pending)
                    if strip:
                        self.strip_retired_mirror_routes()
                except BaseException:
                    with self._lock:
                        if self._pending_routing_save is None:
                            self._pending_routing_save = pending
                        self._pending_strip_retired_mirror |= strip
                    raise

    async def finish_routing_saves(self):
        """Join the deferred flush and retry pending work before the stores close."""
        future = getattr(self, "_routing_flush_future", None)
        if future is not None:
            try:
                await asyncio.shield(future)
            except Exception:
                pass  # The failed worker restored its pending snapshot.
        if (getattr(self, "_routing_flush_lock", None) is not None
                or getattr(self, "_pending_routing_save", None)
                or getattr(self, "_pending_strip_retired_mirror", False)):
            await submit_routing(self._drain_routing_saves)

    def _entry_locked(self, session_key: str) -> Optional[SessionEntry]:
        """Load the index and return the entry for *session_key*. Lock held."""
        self._ensure_loaded_locked()
        return self._entries.get(session_key)

    def _routing_scope(self) -> str:
        """Namespace for this store's gateway_routing rows: the resolved sessions_dir, so stores
        with different dirs never share entries."""
        try:
            return str(Path(self.sessions_dir).resolve())
        except Exception:
            return str(self.sessions_dir)

    @staticmethod
    def _chat_labels_meta_key(platform, scope_id, chat_id) -> str:
        return f"gateway_chat_labels:{getattr(platform, 'value', platform)}:{scope_id or ''}:{chat_id}"

    def record_chat_labels(self, source: SessionSource) -> bool:
        """Persist *source*'s ``chat_name`` / ``chat_topic`` as the chat's current labels, at the
        moment they are observed; True once written. A session origin cannot answer "what is this
        chat called now": it is written when its session is created, which can be after a newer
        observation (a delayed first turn), and a reset inherits it under a fresh ``created_at``.

        False when there is no database handle right now (open failed, backoff, JSONL fallback):
        nothing was written, so the caller must not treat these labels as recorded."""
        store = self._routing_persistence
        if store is None:
            return False
        store.state_meta.set(self._chat_labels_meta_key(source.platform, source.scope_id, source.chat_id),
                             json.dumps([source.chat_name, source.chat_topic]))
        return True

    def chat_labels(self, platform, scope_id, chat_id) -> Optional[tuple]:
        """The ``(chat_name, chat_topic)`` last recorded for a chat, or None when none was. Raises
        when the store cannot be read, including when there is no database handle right now:
        "unreadable now" is not "never labelled"."""
        store = self._routing_persistence
        if store is None:
            raise LookupError("session database unavailable")
        raw = store.state_meta.get(self._chat_labels_meta_key(platform, scope_id, chat_id))
        if not raw:
            return None
        chat_name, chat_topic = json.loads(raw)
        return chat_name, chat_topic

    def _load_routing_rows_locked(self) -> bool:
        """Load state.db routing entries into ``_entries``; False when there is no loader or the
        load failed (warned). Lock held."""
        store = self._routing_persistence
        if store is None:
            return False
        try:
            for key, entry_json in store.routing.load_routing_entries(routing_scope=self._routing_scope()).items():
                entry = self._routing_entry_from_json(key, entry_json)
                if entry is not None:
                    self._entries[key] = entry
                else:
                    self._keep_unparsed_route(key, entry_json)
            return True
        except Exception as e:
            logger.warning("gateway.session: state.db routing load failed: %s", e)
            return False

    def _keep_unparsed_route(self, key: str, entry_json: str) -> None:
        """Hold a row that fails to parse ONLY because its platform's plugin is not registered (installed
        after boot, a secondary profile's, not installed yet), so the next full save writes it back instead
        of deleting it and a later start that has the plugin loads it. A row broken any other way is not
        held: it stays skipped and a valid sessions.json copy can still replace it. Lock held."""
        with contextlib.suppress(ValueError):
            data = json.loads(entry_json)
            if isinstance(data, dict) and data.get("session_id") and _fails_only_on_platform(data):
                self._lazy("_unparsed_routes", dict)[key] = data

    def _promote_held_routes_locked(self) -> None:
        """Move a held row into the live index once its platform resolves (a multiplexed profile's plugin
        registers after the index loaded), so its own state (/stop's ``suspended``, ``resume_pending``) applies
        on the next lookup instead of a recovered entry replacing it; drop a held copy whose key the live
        index already owns, so a later prune or delete of that entry cannot restore it. A promoted row already
        carries every whole-index verdict given while it was held (``_update_all_entries_locked``). Lock held."""
        from gateway.config import Platform
        held = getattr(self, "_unparsed_routes", None) or {}
        for key, data in list(held.items()):
            if key not in self._entries:
                if data["origin"].get("platform") not in Platform._value2member_map_:
                    continue  # still unregistered: no registry lookup per call
                entry = self._routing_entry_from_json(key, json.dumps(data))
                if entry is None:
                    continue
                self._entries[key] = entry
            del held[key]

    @staticmethod
    def _routing_entry_from_json(key: str, entry_json: str) -> Optional[SessionEntry]:
        """Parse one gateway_routing row; None (with a warning) when invalid."""
        from gateway.session import SessionEntry
        try:
            entry_data = json.loads(entry_json)
            if isinstance(entry_data, dict):
                return SessionEntry.from_dict(entry_data)
        except (ValueError, KeyError, TypeError) as e:
            logger.warning("Skipping invalid routing entry %r: %s", key, e)
        return None

    def _refresh_loaded_routing_locked(self):
        """Refresh the in-memory index from recovered rows and newly registered platforms."""
        self._reconcile_recovered_routing_locked()
        self._promote_held_routes_locked()

    def _ensure_loaded_locked(self) -> None:
        """Load the routing index (lock held). state.db ``gateway_routing`` is primary;
        sessions.json is the legacy import for keys the DB lacks (persisted on the next _save).

        Read order (#9006 follow-up): the ``gateway_routing`` table in state.db is the primary source;
        sessions.json is the legacy import path for pre-migration installs (its entries are folded in for
        keys the DB doesn't have, then persisted to the DB on the next _save).
        """
        if self._loaded:
            self._refresh_loaded_routing_locked()
            return
        self._load_cold_routing_locked()

    def _load_cold_routing_locked(self):
        require_routing_worker(getattr(self, "_routing_owner_loop", None))
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        db_load_succeeded = self._load_routing_rows_locked()
        db_had_entries = db_load_succeeded and bool(self._entries)
        mirror_retired = self._import_legacy_sessions_json(db_had_entries)
        self._loaded = True
        self._routing_db_loaded = db_load_succeeded
        # Heal before the fallback baseline: a heal after it reads as a caller edit, and recovery
        # would then keep the stale mirror entry over the newer DB row.
        self._heal_missing_origins(self._entries.values())
        self._routing_fallback_baseline = None if db_load_succeeded else self._routing_data_locked()
        if mirror_retired and db_load_succeeded:
            # Queue the rewrite to run after ``_lock`` is released so state.db writes never block
            # event-loop lookups on ``_lock``.
            self._pending_routing_save = self._snapshot_routing_locked()
            if not getattr(self, "_write_sessions_json", True):
                self._pending_strip_retired_mirror = True
        # A hard crash skips graceful shutdown and leaves sessions.json pointing at ended sessions.
        self._prune_stale_sessions_locked()

    def _heal_missing_origins(self, entries) -> None:
        for entry in entries:
            if entry.origin is None:
                entry.origin = self._stored_origin(entry)

    def _stored_origin(self, entry: SessionEntry) -> Optional[SessionSource]:
        """*entry*'s messaging source rebuilt from its conversation row, if it still routes to the
        entry's key. A routing entry persisted without an origin (#146696) otherwise leaves restart
        resume, route recovery and wakes nothing to route by until the chat speaks again. Local and
        API routes are left alone: their receipts, not the row, name their owner."""
        import sqlite3

        from gateway.session_route_recovery import _messaging_platform, _row_source
        from persistence.core.errors import STORE_FAILURES
        store = self._persistence_for_key(entry.session_key)
        try:
            row = store.sessions.get(entry.session_id) if store is not None else None
        except (sqlite3.Error, *STORE_FAILURES):
            return None
        platform = row and _messaging_platform(entry.platform.value if entry.platform else row.source)
        source = _row_source(row, platform, self._named_profile_for_key(entry.session_key)) if platform else None
        if source is None or source.platform != platform:
            return None
        return source if self._generate_session_key(source) == entry.session_key else None

    def _import_legacy_sessions_json(self, db_had_entries: bool) -> int:
        """Legacy import: sessions.json fills only keys the DB lacks. Lock held. Returns how many
        mirror entries it skipped as retired routes."""
        from gateway.session import SessionEntry
        sessions_file = self.sessions_dir / "sessions.json"
        retired = 0
        if not sessions_file.exists():
            return retired
        try:
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            imported = 0
            for key, entry_data in data.items():
                # "_"-prefixed keys are sentinels (e.g. "_README"), not entries.
                # A held unparsed DB row is the newer copy too (state.db first).
                if key.startswith("_") or key in self._entries or key in (getattr(self, "_unparsed_routes", None) or {}):
                    continue
                if not isinstance(entry_data, dict):  # corrupt file must not abort the whole load
                    logger.warning(
                        "Skipping invalid session entry %r: expected dict, got %s", key,
                        type(entry_data).__name__)
                    continue
                try:
                    store = self._routing_persistence
                    if store is not None and store.routing.route_retired(key, json.dumps(
                            {'session_id': entry_data['session_id']})):
                        retired += 1
                        continue
                    self._entries[key] = SessionEntry.from_dict(entry_data)
                    imported += 1
                except (ValueError, KeyError, TypeError) as e:
                    logger.warning("Skipping invalid session entry %r: %s", key, e)
                    self._keep_unparsed_route(key, json.dumps(entry_data))
            if imported and db_had_entries:
                logger.info(
                    "gateway.session: imported %d legacy sessions.json entr%s missing from "
                    "state.db routing table", imported, "y" if imported == 1 else "ies")
        except Exception as e:
            print(f"[gateway] Warning: Failed to load sessions: {e}")
        return retired

    def _prune_stale_sessions_locked(self) -> None:
        """Remove routing entries whose session has ended in state.db (startup, lock held). Stale ==
        ``end_reason IS NOT NULL``; rows absent from the DB are kept; a ``None`` DB handle is a
        no-op; DB errors are non-fatal."""
        if not self._entries:
            return
        stale_keys: list = []
        recovered_keys = 0
        # A routing snapshot can hold thousands of keys for the same home.
        # Resolve the profile and its storage scope once per owner for this locked sweep.
        stores = {}
        try:
            for key, entry in self._entries.items():
                # Ask the store that owns the key, not the ambient handle, or a live
                # secondary-profile session gets pruned on the root copy.
                owner = self._named_profile_for_key(key)
                if owner not in stores:
                    stores[owner] = self._persistence_for_key(key)
                store = stores[owner]
                if store is None:
                    continue
                row = store.sessions.get(entry.session_id)
                if row is None or row.end_reason is None:
                    continue
                verdict = self._stale_entry_verdict(key, entry, row)
                if verdict == "prune":
                    stale_keys.append(key)
                elif verdict is not None:
                    self._entries[key] = verdict
                    recovered_keys += 1
        except Exception as exc:
            logger.warning("gateway.session: stale-entry pruning skipped due to DB error: %s", exc)
            return
        self._drop_routes_locked(stale_keys)
        if stale_keys or recovered_keys:
            self._pending_routing_save = self._snapshot_routing_locked()

    def _stale_entry_verdict(self, key: str, entry, row):
        """For a routing entry whose row has ended: ``"prune"``, a replacement entry (repoint), or
        None (keep as-is)."""
        from gateway.session_lifecycle import _now
        local_target = self._local_receipt_target(entry)
        if local_target is not None:
            # The authority's receipt names the route's target (a compression child after a
            # split); its first admitted turn reopens a stamped row. A peer-row recovery here
            # adopted an empty, never-admitted replacement instead (#140642).
            if local_target == entry.session_id:
                return None
            import copy
            repointed = copy.copy(entry)
            repointed.session_id = local_target
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to its local receipt target %s", key, entry.session_id,
                row.end_reason, local_target)
            return repointed
        recovered_entry = None
        if entry.origin is not None:
            try:
                recovered_entry = self._recover_session_from_db(
                    session_key=key, source=entry.origin, now=_now(), raise_on_lookup_error=True)
            except Exception as exc:
                # Indeterminate: keep the only routing handle.
                logger.debug(
                    "gateway.session: recovery lookup failed for stale sessions.json entry %r -> "
                    "%s: %s", key, entry.session_id, exc)
                return None
        # Compression-ended parent with a newer live child for the same peer: repoint instead of
        # dropping, or queued/resume-pending work vanishes until the next message.
        if recovered_entry is not None and recovered_entry.session_id != entry.session_id:
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to recovered %s", key, entry.session_id, row.end_reason,
                recovered_entry.session_id)
            if entry.prompt_pin and (
                self._compression_tip_for_session_id(entry.session_id) == recovered_entry.session_id
            ):
                # The compression child continues this conversation: its internal turns keep the
                # pinned system bytes (the rebuilt entry is minimal and would drop them).
                recovered_entry.prompt_pin = entry.prompt_pin
            return recovered_entry
        # Same-id recovery == successful resume: keep the ORIGINAL entry object (the recovered one
        # is rebuilt minimal and would drop counters, model_override, resume markers, metadata).
        # A non-None recovery with the SAME session id is a successful resume (all recovery gates passed,
        # row reopened): keep the routing entry — it is proven valid, not a dead route (#95957). Nothing in
        # sessions.json changes, so no save is needed for this branch.
        if recovered_entry is not None:
            logger.info(
                "gateway.session: reopened ended session %s for sessions.json entry %r "
                "(end_reason=%r); keeping route", entry.session_id, key, row.end_reason)
            return None
        logger.warning(
            "gateway.session: pruning stale sessions.json entry %r -> %s (end_reason=%r); left by "
            "a crashed gateway", key, entry.session_id, row.end_reason)
        return "prune"

    def _entries_as_dicts(self) -> dict[str, Any]:
        """Serializable snapshot of ``_entries``. Lock held."""
        return {key: entry.to_dict() for key, entry in self._entries.items()}

    def _save(self) -> None:
        """Persist a snapshot when the caller already holds the routing lock."""
        require_routing_worker(getattr(self, "_routing_owner_loop", None))
        self._persist_routing_data(*self._snapshot_routing_locked())

    def _next_routing_generation_locked(self) -> int:
        """Bump and return the shared routing counter (lock held). Full snapshots AND single-entry
        fast saves MUST allocate from this one counter: the stale-write protection is a total order
        over serialization times and silently breaks otherwise."""
        self._routing_generation = getattr(self, "_routing_generation", 0) + 1
        return self._routing_generation

    def _reconcile_recovered_routing_locked(self) -> None:
        """Merge authoritative rows after a fallback-only startup load."""
        baseline = getattr(self, "_routing_fallback_baseline", None)
        if getattr(self, "_routing_db_loaded", False) or baseline is None:
            return
        store = self._routing_persistence
        if store is None:
            return
        try:
            durable = store.routing.load_routing_entries(routing_scope=self._routing_scope())
        except Exception as exc:
            logger.warning("gateway.session: recovered state.db routing load failed: %s", exc)
            return
        current = self._routing_data_locked()  # a held row counts as loaded too (its plugin may register meanwhile)
        held = self._lazy("_unparsed_routes", dict)
        for key, entry_json in durable.items():
            durable_entry = self._routing_entry_from_json(key, entry_json)
            if durable_entry is None:
                if key not in self._entries and (
                        key not in baseline or (key in held and held[key] == baseline[key])):
                    # A DB-only row is held; an unchanged held mirror copy yields to the DB copy, a changed
                    # one (a boot marker verdict) or a removed one stays as it is.
                    self._keep_unparsed_route(key, entry_json)
                continue
            if key not in baseline:
                # A key created while on fallback wins over a DB-only key; otherwise restore the
                # authoritative row that fallback never saw.
                self._entries.setdefault(key, durable_entry)
            elif key not in current:
                continue  # loaded from fallback and deliberately removed
            elif current[key] == baseline[key]:
                self._entries[key] = durable_entry  # unchanged fallback data yields to the DB copy
                held.pop(key, None)
        self._heal_missing_origins(self._entries.values())
        self._routing_db_loaded = True
        self._routing_fallback_baseline = None

    def _snapshot_routing_locked(self) -> tuple[dict[str, Any], int]:
        """Capture immutable routing data and a monotonic generation."""
        self._reconcile_recovered_routing_locked()
        return self._routing_data_locked(), self._next_routing_generation_locked()

    def _routing_data_locked(self) -> dict[str, Any]:
        """Every row a full write persists: held unparsed rows, then live entries (a live entry under the
        same key wins). Lock held."""
        return {**(getattr(self, "_unparsed_routes", None) or {}), **self._entries_as_dicts()}

    def _persist_routing_data(self, data: dict[str, Any], generation: int) -> None:
        """Order full writes with mirror cleanup, leaving fast upserts free during mirror I/O."""
        require_routing_worker(getattr(self, "_routing_owner_loop", None))
        store = self._routing_persistence
        scope = self._routing_scope() if store is not None else None
        encoded = {k: json.dumps(v) for k, v in data.items()} if store is not None else {}
        with self._lazy("_mirror_lock", threading.Lock):
            save_lock = self._lazy("_save_lock", threading.Lock)
            retired: set[str] = set()
            failure: Exception | None = None
            with save_lock:
                if generation <= getattr(self, "_persisted_routing_generation", 0):
                    return
                # A delayed snapshot must include any later single-row writes that beat it here.
                fast = self._lazy("_fast_persisted_entries", dict)
                newer = {key: row for key, (rev, row) in fast.items() if rev > generation}
                encoded.update(newer)
                if store is not None:
                    try:
                        retired = store.routing.replace_routing_entries(encoded, routing_scope=scope)
                    except Exception as exc:
                        failure = exc
                    else:
                        self._record_full_write(generation)
                db_saved = store is not None and failure is None
                if not db_saved:
                    self._fallback_generation = generation
            if db_saved:
                if getattr(self, "_write_sessions_json", True):
                    try:
                        self._write_routing_mirror(data, newer, retired)
                    except Exception as exc:
                        logger.warning("gateway.session: sessions.json mirror save failed after state.db commit: %s", exc)
                return
            # The file is primary until this write finishes. Do not acknowledge a failed fallback.
            try:
                if failure is not None:
                    logger.warning("gateway.session: state.db routing save failed: %s", failure)
                self._write_routing_mirror(data, newer, retired)
                with save_lock:
                    self._record_full_write(generation)
            finally:
                with save_lock:
                    self._fallback_generation = 0

    def _write_routing_mirror(self, data, newer, retired):
        mirror = data.copy()
        mirror.update({key: json.loads(row) for key, row in newer.items()})
        for key in retired or ():
            mirror.pop(key, None)
        self._save_sessions_json(mirror)

    @contextlib.contextmanager
    def _upsert_lock(self, revision):
        """Wait outside the write lock if a newer file fallback can supersede this row."""
        while True:
            with self._lazy("_save_lock", threading.Lock):
                if revision > getattr(self, "_fallback_generation", 0):
                    yield
                    return
            # The full writer owns the mirror lock until it publishes success or clears the fence.
            with self._mirror_lock:
                pass

    def _record_full_write(self, generation: int) -> None:
        """Under _save_lock, retain fast writes newer than this snapshot."""
        self._persisted_routing_generation = generation
        fast = self._fast_persisted_entries
        for key in [key for key, (rev, _) in fast.items() if rev <= generation]:
            del fast[key]

    def _save_sessions_json(self, data: dict[str, Any]) -> None:
        """Write the legacy sessions.json mirror of the routing index (atomic + fsync)."""
        atomic_json_write(self.sessions_dir / "sessions.json", {"_README": _SESSIONS_JSON_README, **data}, mode=0o600)

    def _save_entries(self) -> None:
        """Snapshot latest state under ``_lock`` and persist after releasing it."""
        with self._candidate_gate, self._lock:
            data, generation = self._snapshot_routing_locked()
        self._persist_routing_data(data, generation)

    @property
    def _candidate_gate(self):
        # Route replacement, candidate publication, and delegate adoption take this gate before _lock.
        # Snapshot writers must see a failure-atomic field update either before it starts
        # or after it has been durably written and published in memory.
        return self._lazy("_candidate_write_lock", threading.RLock)

    def _commit_entry_fields(self, session_key, changes_for, *, expected_session_id=None):
        """Persist a candidate before exposing its fields to readers.
        Retry against the current entry when a concurrent routing snapshot overtakes the write.
        """
        with self._candidate_gate:
            while True:
                with routing_lock(self):
                    entry = self._entry_locked(session_key)
                    if entry is None or (expected_session_id is not None and entry.session_id != expected_session_id):
                        return False
                    expected_session_id = entry.session_id
                    changes = changes_for(entry)
                    if changes is None:
                        return False
                    if not changes:
                        return True
                    candidate = replace(entry, **changes).to_dict()
                    revision = self._next_routing_generation_locked()
                self._save_entry(session_key, entry_data=candidate, revision=revision)
                with self._lock:
                    if (self._entries.get(session_key) is entry and entry.session_id == expected_session_id
                            and self._routing_generation == revision):
                        for name, value in changes.items():
                            setattr(entry, name, value)
                        return True

    def _save_entry(self, session_key: str, *, entry_data=None, revision=None) -> None:
        """Upsert one routing entry at the revision reserved when its contents were captured."""
        require_routing_worker(getattr(self, "_routing_owner_loop", None))
        if revision is None:
            with self._candidate_gate, self._lock:
                entry = self._entries.get(session_key)
                if entry is None:
                    return
                entry_data = entry.to_dict()
                revision = self._next_routing_generation_locked()
        self._save_routing_rows({session_key: entry_data}, revision)

    def _save_routing_rows(self, rows, revision):
        """Order changed rows against full snapshots and later upserts."""
        from persistence.core.errors import STORE_FAILURES
        require_routing_worker(getattr(self, "_routing_owner_loop", None))
        store = self._routing_persistence
        if store is not None:
            encoded = {key: json.dumps(row) for key, row in rows.items()}
            scope = self._routing_scope()
            with self._upsert_lock(revision):
                if getattr(self, "_persisted_routing_generation", 0) >= revision:
                    return
                fast = self._lazy("_fast_persisted_entries", dict)
                pending = {key: value for key, value in encoded.items()
                           if key not in fast or fast[key][0] < revision}
                if not pending:
                    return
                try:
                    if len(pending) == 1:
                        key, value = next(iter(pending.items()))
                        store.routing.upsert_routing_entry(key, value, routing_scope=scope)
                    else:
                        store.routing.upsert_routing_entries(pending, routing_scope=scope)
                except STORE_FAILURES as exc:
                    logger.warning("Routing upsert failed (%s), falling back to full index rewrite", exc)
                else:
                    fast.update({key: (revision, value) for key, value in pending.items()})
                    return
        with self._lock:
            fallback = self._routing_data_locked()
        fallback.update(rows)
        self._persist_routing_data(fallback, revision)
