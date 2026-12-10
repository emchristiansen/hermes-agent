"""The dashboard/runtime restore keeps a CLI foreign import's boundary (review22815 AGENT-02).

The documented restore endpoint (``hermes_cli/web_routers/sessions.py``) imports an exported session through the
runtime ``import`` mutation (``persistence.sqlite.authority._mutation.mutate_runtime_session``), not the maintenance
``import_sessions``. That runtime import must keep the exported ``foreign_import`` record with its boundary remapped
to the destination's own rows, inside the receipt's own transaction: a fresh import keeps its first-Hermes-turn
decision, an import continued here stays continued, an identical-request retry returns the same receipt and writes
nothing new, and a failed import leaves neither the rows nor the record. Real SQLite backend stores, real runtime
mutation, export and home-guidance readers; the original import is the real CLI import mutation (``imported_from``).
"""
import json

import pytest

from agent.home_guidance import continues_without_prompt, foreign_import_view, stored_messages
from hermes_cli.session_export import to_legacy_export_dict
from persistence.housekeeping.maintenance import FOREIGN_IMPORT_EXPORT_FIELD, FOREIGN_IMPORT_META_PREFIX, FOREIGN_IMPORT_THROUGH
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, get_session

SID = "runtime-cli-import"
ORIGIN = {"tool": "claude", "path": "transcript.json", "foreign_session_id": "foreign-1"}


@pytest.fixture
def stores(backend, scope_a, scope_b):
    """``(source, target)``: two profiles' stores, each as the storage interface handle an agent holds."""
    from persistence_assembly import Persistence

    def handle(scope):
        store = backend.open(scope)
        return Persistence(scope, read_only=False, bind=lambda: store, release=lambda: None)
    return handle(scope_a), handle(scope_b)


def _holder(store):
    """The SQLite holder of the backend store behind *store*."""
    return store._bound_store().holder()


def _continuing(store):
    row = store.sessions.get(SID).as_session_row()
    return continues_without_prompt(foreign_import_view(store, row), stored_messages(store, SID))


def _record(store):
    value = store.state_meta.get(FOREIGN_IMPORT_META_PREFIX + SID)
    return json.loads(value) if value else None


def _import(store, sessions, request_id):
    epoch = begin_runtime_epoch(_holder(store), instance_id=f"test-{request_id}")
    return dict(epoch=epoch, principal_id="tester", session_id=SID, request_id=request_id, expected_revision=0,
                operation="import", payload={"sessions": sessions})


def _mutate(store, args):
    result, _gone, _replayed = mutate_runtime_session(_holder(store), **args)
    return result


def _cli_import(source, *, continued):
    """The real CLI import of a foreign transcript, through the runtime mutation (``imported_from``)."""
    raw = {"id": SID, "source": "cli", "imported_from": ORIGIN, "messages": [
        {"role": "user", "content": "foreign question"}, {"role": "assistant", "content": "foreign reply"}]}
    assert _mutate(source, _import(source, [raw], "cli-import"))["imported_ids"] == [SID]
    if continued:
        append_message(_holder(source), SID, "user", "a question asked here")
        append_message(_holder(source), SID, "assistant", "a Hermes reply")
    return to_legacy_export_dict(source.maintenance.export_session(SID, include_inactive=True))


def _occupy(store, rows=5):
    holder = _holder(store)
    create_session(holder, "resident", "cli")
    for index in range(rows):
        append_message(holder, "resident", "user", f"resident {index}")


@pytest.mark.parametrize("continued", [False, True], ids=["fresh", "continued-here"])
@pytest.mark.parametrize("occupied", [False, True], ids=["empty-target", "nonempty-target"])
def test_the_runtime_restore_keeps_the_remapped_boundary(stores, continued, occupied):
    source, target = stores
    exported = _cli_import(source, continued=continued)
    before = _continuing(source)
    assert before is continued
    assert FOREIGN_IMPORT_EXPORT_FIELD in exported
    if occupied:
        _occupy(target)
    args = _import(target, [exported], "dashboard-restore")
    receipt = _mutate(target, args)
    assert receipt["imported_ids"] == [SID]
    rows = [m["_row_id"] for m in stored_messages(target, SID)]
    record = _record(target)
    assert record is not None and record[FOREIGN_IMPORT_THROUGH] == rows[1]  # the destination's own row
    assert {k: record[k] for k in ORIGIN} == ORIGIN
    assert _continuing(target) is before
    # An identical-request retry returns the same receipt and leaves the record as it was.
    assert _mutate(target, args) == receipt
    assert _record(target) == record
    row = get_session(_holder(target), SID)
    assert row["source"] == "cli" and not row.get("origin_json")


def test_a_failed_runtime_restore_leaves_neither_rows_nor_record(stores, monkeypatch):
    from persistence.sqlite.housekeeping import _portability
    source, target = stores
    exported = _cli_import(source, continued=False)

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic failure after the rows and record were written")

    monkeypatch.setattr(_portability, "_attach_import_parents", fail)
    with pytest.raises(Exception):
        _mutate(target, _import(target, [exported], "dashboard-restore"))
    assert get_session(_holder(target), SID) is None
    assert target.state_meta.get(FOREIGN_IMPORT_META_PREFIX + SID) is None
    monkeypatch.undo()
    assert _mutate(target, _import(target, [exported], "dashboard-restore-again"))["imported_ids"] == [SID]
    assert _record(target) is not None and _continuing(target) is False


def test_an_ordinary_restored_session_gets_no_record(stores):
    source, target = stores
    create_session(_holder(source), SID, "cli")
    append_message(_holder(source), SID, "user", "hello")
    exported = to_legacy_export_dict(source.maintenance.export_session(SID, include_inactive=True))
    assert _mutate(target, _import(target, [exported], "plain"))["imported_ids"] == [SID]
    assert target.state_meta.get(FOREIGN_IMPORT_META_PREFIX + SID) is None
