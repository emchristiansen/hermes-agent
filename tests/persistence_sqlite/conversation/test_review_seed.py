"""``sessions.seed_review_continuity``: one owner write transaction seeds a Kanban review session from the review
conversation it continues and records the outcome once in the session's creation receipt (``review_seed``).

Covered here at the store: the epoch fence, a session without a receipt, the recorded-once outcome (a retry copies
nothing and returns the record), and the unavailable outcomes decided before any row is copied. The whole run through
the owner (an inherited copy, the reviewer's first-turn note) is ``tests/gateway/test_kanban_review_continuity.py``.
"""
import json

import pytest

from persistence import AuthorityRefusal
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages
from persistence.sqlite.conversation._store.sessions import create_session

DEST = "review-dest"
SOURCE = "review-source"
OWNER_DB = "/owner/state.db"


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    create_session(holder, DEST, "kanban")
    holder.set_meta(POLICY_PREFIX + DEST, json.dumps({"session_id": DEST}))
    return store


def _intent(**overrides):
    return {"db": OWNER_DB, "session_id": SOURCE, "task_id": "t-1", "run_id": 7, "run_ended": True, **overrides}


def _receipt(store):
    return json.loads(store.holder().get_meta(POLICY_PREFIX + DEST))


def test_a_stale_epoch_and_a_missing_receipt_refuse_and_record_nothing(store):
    epoch = begin_runtime_epoch(store.holder(), instance_id="owner")
    with pytest.raises(AuthorityRefusal, match="stale_epoch"):
        store.sessions.seed_review_continuity(DEST, _intent(), epoch=epoch + 1, owner_db=OWNER_DB)
    assert "review_seed" not in _receipt(store)
    create_session(store.holder(), "no-receipt", "kanban")
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        store.sessions.seed_review_continuity("no-receipt", _intent(), epoch=epoch, owner_db=OWNER_DB)


@pytest.mark.parametrize(("intent", "reason"), [
    (_intent(unavailable="no_predecessor"), "no_predecessor"),
    (_intent(db="/elsewhere/state.db"), "different_owner_store"),
    (_intent(), "source_session_missing"),
])
def test_an_unavailable_source_is_recorded_once_and_copies_nothing(store, intent, reason):
    epoch = begin_runtime_epoch(store.holder(), instance_id="owner")
    seed = store.sessions.seed_review_continuity(DEST, intent, epoch=epoch, owner_db=OWNER_DB)
    assert seed == {"outcome": "unavailable", "reason": reason}
    assert _receipt(store)["review_seed"] == seed and get_messages(store.holder(), DEST) == []
    # A retry, even with another intent, returns the recorded seed.
    again = store.sessions.seed_review_continuity(DEST, _intent(unavailable="other"), epoch=epoch, owner_db=OWNER_DB)
    assert again == seed


def test_a_source_whose_receipt_does_not_validate_is_unavailable(store):
    holder = store.holder()
    create_session(holder, SOURCE, "kanban")
    holder.set_meta(POLICY_PREFIX + SOURCE, json.dumps({"session_id": SOURCE}))
    epoch = begin_runtime_epoch(holder, instance_id="owner")
    seed = store.sessions.seed_review_continuity(DEST, _intent(), epoch=epoch, owner_db=OWNER_DB)
    assert seed == {"outcome": "unavailable", "reason": "source_lineage_invalid"}


def test_a_destination_that_already_holds_rows_is_never_seeded(store, monkeypatch):
    from persistence.sqlite.conversation._store import review_seed
    holder = store.holder()
    append_messages_batch(holder, DEST, [{"role": "user", "content": "already here"}])
    monkeypatch.setattr(review_seed, "_source_target", lambda conn, intent, owner_db: (SOURCE, None))
    epoch = begin_runtime_epoch(holder, instance_id="owner")
    seed = store.sessions.seed_review_continuity(DEST, _intent(), epoch=epoch, owner_db=OWNER_DB)
    assert seed == {"outcome": "unavailable", "reason": "destination_not_empty"}
    assert [m["content"] for m in get_messages(holder, DEST)] == ["already here"]


def test_an_inherited_copy_is_the_source_snapshot(store, monkeypatch):
    """The copy step itself (the source's lineage check stubbed to name its transcript): the source's active rows
    land in the empty destination, counters set, and the record names the boundary."""
    from persistence.sqlite.conversation._store import review_seed
    holder = store.holder()
    create_session(holder, SOURCE, "kanban")
    append_messages_batch(holder, SOURCE, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    monkeypatch.setattr(review_seed, "_source_target", lambda conn, intent, owner_db: (SOURCE, None))
    epoch = begin_runtime_epoch(holder, instance_id="owner")
    seed = store.sessions.seed_review_continuity(DEST, _intent(), epoch=epoch, owner_db=OWNER_DB)
    boundary = max(m["id"] for m in get_messages(holder, SOURCE))
    assert {k: seed[k] for k in ("outcome", "count", "boundary", "source_busy", "source_physical")} == {
        "outcome": "inherited", "count": 2, "boundary": boundary, "source_busy": False, "source_physical": SOURCE}
    assert [(m["role"], m["content"]) for m in get_messages(holder, DEST)] == [("user", "q"), ("assistant", "a")]
    assert seed["dest_last_row"] == max(m["id"] for m in get_messages(holder, DEST))
