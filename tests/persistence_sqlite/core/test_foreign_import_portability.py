"""A CLI foreign import's boundary survives native backup/restore and the cross-store move (review t_42a8d5e2 AGENT-02).

A CLI import of a foreign transcript is an ordinary ``cli`` row with no ``origin_json``; its ``imported_from`` record and
boundary (``through_message_id``) are kept in ``state_meta`` (``persistence.housekeeping.maintenance.FOREIGN_IMPORT_META_PREFIX``).
Home guidance reads that boundary to tell imported replies from replies written here
(``agent/home_guidance.py::foreign_import_view`` / ``continues_without_prompt``). An export carries the record beside the
session and the import remaps its boundary to the destination's own row ids: the restored history keeps its
first-turn decision, an import already continued here stays continued, and the row stays a writable CLI row (no
``origin_json``). Real SQLite backend stores; real export, import, move and guidance readers.
"""
import json

import pytest

from agent.home_guidance import continues_without_prompt, foreign_import_view, stored_messages
from hermes_cli.session_export import to_legacy_export_dict
from persistence.housekeeping.maintenance import FOREIGN_IMPORT_EXPORT_FIELD, FOREIGN_IMPORT_META_PREFIX, FOREIGN_IMPORT_THROUGH
from persistence.sqlite.admin import SQLiteProfileRepairAdmin
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence.sqlite.housekeeping._portability import record_foreign_import_meta

SID = "cli-foreign-import"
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


def _cli_import(store, *, continued=False):
    """A CLI import of a foreign user/assistant exchange (the runtime import's record), optionally continued
    by a real Hermes exchange after it."""
    holder = _holder(store)
    create_session(holder, SID, "cli")
    append_message(holder, SID, "user", "imported question")
    append_message(holder, SID, "assistant", "imported answer, not a Hermes turn")
    holder._execute_write(lambda conn: record_foreign_import_meta(conn, SID, ORIGIN))
    if continued:
        append_message(holder, SID, "user", "a question asked here")
        append_message(holder, SID, "assistant", "a Hermes reply")


def _continuing(store):
    row = store.sessions.get(SID).as_session_row()
    return continues_without_prompt(foreign_import_view(store, row), stored_messages(store, SID))


def _through(store):
    record = store.state_meta.get(FOREIGN_IMPORT_META_PREFIX + SID)
    return json.loads(record)[FOREIGN_IMPORT_THROUGH] if record else None


def _occupy(store, rows=5):
    """A nonempty destination: its own rows take the low message ids."""
    holder = _holder(store)
    create_session(holder, "resident", "cli")
    for index in range(rows):
        append_message(holder, "resident", "user", f"resident {index}")


def _imported_rows(store):
    return [m["_row_id"] for m in stored_messages(store, SID)][:2]


@pytest.mark.parametrize("continued", [False, True], ids=["fresh", "continued-here"])
@pytest.mark.parametrize("occupied", [False, True], ids=["empty-target", "nonempty-target"])
@pytest.mark.parametrize("export", ["session", "all"])
def test_native_backup_restore_keeps_the_import_boundary(stores, continued, occupied, export):
    source, target = stores
    _cli_import(source, continued=continued)
    before = _continuing(source)
    assert before is continued
    if occupied:
        _occupy(target)
    exports = ([source.maintenance.export_session(SID, include_inactive=True)] if export == "session"
               else [s for s in source.maintenance.export_all(include_inactive=True) if s.session.id == SID])
    payload = [to_legacy_export_dict(e) for e in exports]
    assert payload[0][FOREIGN_IMPORT_EXPORT_FIELD][FOREIGN_IMPORT_THROUGH] == _through(source)
    result = target.maintenance.import_sessions(payload)
    assert result.ok and list(result.imported_ids) == [SID], result
    assert _continuing(target) is before
    # The boundary names the destination's own row: the last imported row, never the source's number.
    assert _through(target) == _imported_rows(target)[-1]
    if occupied:
        assert _through(target) != _through(source)
    row = get_session(_holder(target), SID)
    assert row["source"] == "cli" and not row.get("origin_json")  # still a writable CLI row


def test_a_restored_import_keeps_its_persisted_prompt_and_boundary(stores):
    source, target = stores
    _cli_import(source)
    source.sessions.update_system_prompt(SID, "the prompt a first Hermes build stored")
    payload = to_legacy_export_dict(source.maintenance.export_session(SID, include_inactive=True))
    assert target.maintenance.import_sessions([payload]).ok
    assert target.sessions.get(SID).system_prompt == "the prompt a first Hermes build stored"
    assert _through(target) == _imported_rows(target)[-1]


@pytest.mark.parametrize("continued", [False, True], ids=["fresh", "continued-here"])
def test_the_cross_store_move_remaps_the_import_boundary(stores, continued):
    source, target = stores
    _cli_import(source, continued=continued)
    before = _continuing(source)
    _occupy(target)
    source_admin = SQLiteProfileRepairAdmin(_holder(source).db_path, read_only=False)
    target_admin = SQLiteProfileRepairAdmin(_holder(target).db_path, read_only=False)
    payload = source_admin.export_session_for_move(SID)
    assert target_admin.import_moved_session(payload, profile_name="moved") == "imported"
    assert _continuing(target) is before
    assert _through(target) == _imported_rows(target)[-1] != _through(source)
    assert source_admin.delete_moved_session(SID)
    assert source.state_meta.get(FOREIGN_IMPORT_META_PREFIX + SID) is None  # no record left for a session not here


def test_an_ordinary_session_exports_no_import_record(stores):
    source, target = stores
    create_session(_holder(source), "plain", "cli")
    append_message(_holder(source), "plain", "user", "hello")
    payload = to_legacy_export_dict(source.maintenance.export_session("plain", include_inactive=True))
    assert FOREIGN_IMPORT_EXPORT_FIELD not in payload
    assert target.maintenance.import_sessions([payload]).ok
    assert target.state_meta.get(FOREIGN_IMPORT_META_PREFIX + "plain") is None


def test_a_dashboard_import_records_its_boundary_in_the_origin(stores):
    """A dashboard import of a foreign snapshot keeps the boundary in ``origin_json`` itself: the first turn here
    decides, and once a Hermes reply follows the imported rows the conversation is under way."""
    from persistence.housekeeping.maintenance import ForeignOrigin, ForeignTurn
    source, _target = stores
    origin = ForeignOrigin(tool="claude", path="/foreign/history", foreign_session_id="f-2")
    result = source.maintenance.import_foreign_history(
        origin, [ForeignTurn("user", "q"), ForeignTurn("assistant", "a")], title="Imported", cwd=None, profile="p")
    sid = result.session_id
    row = source.sessions.get(sid)
    rows = [m["_row_id"] for m in stored_messages(source, sid)]
    assert row.origin["imported_from"][FOREIGN_IMPORT_THROUGH] == rows[-1]
    assert not continues_without_prompt(row.as_session_row(), stored_messages(source, sid))
    append_message(_holder(source), sid, "user", "asked here")
    append_message(_holder(source), sid, "assistant", "a Hermes reply")
    assert continues_without_prompt(source.sessions.get(sid).as_session_row(), stored_messages(source, sid))
