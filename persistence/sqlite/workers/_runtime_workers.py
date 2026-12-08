"""Worker exclusion follows the logical conversation and its physical transcript lineage."""

import json
from enum import Enum

from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import CHILD_SEPARATOR


def runtime_lineage(conn, session_id):
    from ..authority._local import local_physical_target
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.compression import _CHAIN_CAP
    from ..conversation._store.sessions import _expand_compression_lineage_ids
    targets = {session_id, local_physical_target(conn, session_id)}
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    if row and row['chat_id']:
        saved = conn.execute('SELECT value FROM local_binding_records WHERE key=?', (POLICY_PREFIX + row['chat_id'],)).fetchone()
        if saved is not None and session_id in json.loads(saved[0]).get('lineage', [row['chat_id']]):
            targets.update({row['chat_id'], local_physical_target(conn, row['chat_id'])})
    frontier = list(targets)
    for _ in range(_CHAIN_CAP):
        frontier = [sid for sid in _expand_compression_lineage_ids(conn, frontier) if sid not in targets]
        if not frontier:
            return targets
        targets.update(frontier)
    raise AuthorityRefusal('storage_unavailable')


def worker_states(conn, session_id):
    # One indexed probe for the whole lineage (json_each: no bound-parameter limit on long chains).
    return {row[0] for row in conn.execute(
        "SELECT DISTINCT status FROM worker_executions WHERE session_id IN (SELECT value FROM json_each(?)) "
        "AND status IN ('registered','running','unknown')", (json.dumps(sorted(runtime_lineage(conn, session_id))),))}


def claim_worker_states(conn, session_id, epoch):
    """Workers that exclude a NEW admission, not the session's unresolved history.

    Only a previous owner's private admission worker with positive unknown-claim
    ownership may be passed. It stays unknown: its old owner epoch fences writes
    and its private adoption cannot cross epochs (adopt_worker_execution). Neither
    fact authorizes replay of its admission or any of its business operations.
    All other workers keep the ordinary exclusion, including orphan/ambiguous
    ownership and current-epoch unknown workers that could still adopt.
    Reset/register callers deliberately keep using worker_states instead.
    """
    from persistence.workers.vocabulary import ADMISSION_WORKER_PREFIX, WorkerOwnershipConflict
    from ..authority._runtime import _linked_worker_admission
    from ._admission_workers import admission_worker_rows
    states = set()
    for worker in conn.execute(
            "SELECT * FROM worker_executions WHERE session_id IN (SELECT value FROM json_each(?)) "
            "AND status IN ('registered','running','unknown')",
            (json.dumps(sorted(runtime_lineage(conn, session_id))),)).fetchall():
        if (worker['status'] == 'unknown' and worker['kind'] == 'compute'
                and worker['owner_epoch'] != epoch
                and worker['execution_id'].startswith(ADMISSION_WORKER_PREFIX)):
            try:
                admission = _linked_worker_admission(conn, worker['session_id'], worker['generation'],
                                                      worker['owner_epoch'], ('started', 'unknown'))
            except AuthorityRefusal as exc:
                if exc.reason != 'admission_conflict':
                    raise
                raise WorkerOwnershipConflict('ambiguous retained worker admission link') from exc
            if (admission is not None and admission['status'] == 'unknown'
                    and admission['target_session_id'] == session_id
                    and any(key == worker['execution_id'] for key, _status, _generation
                            in admission_worker_rows(conn, admission['admission_id']))):
                continue
        states.add(worker['status'])
    return states


def discard_orphan_workers_on_reset(conn, session_ids):
    """An explicit reset revokes unlinked unknown compute; it never replays its side effects.

    Admission-linked work still requires its own Discard receipt. A running/registered worker
    remains a hard reset refusal, and transaction rollback preserves all fences on refusal.
    """
    for sid in session_ids:
        orphans = conn.execute("SELECT execution_id FROM worker_executions WHERE session_id=? AND status='unknown' "
                               "AND execution_id NOT LIKE 'admission-worker:%'", (sid,)).fetchall()
        for (execution_id,) in orphans:
            conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (execution_id,))
            compact_terminal_receipts(conn, execution_id)


RETIRED_RECEIPT = {'retired': True}
# CHILD_SEPARATOR (persistence.workers.vocabulary): only an owner-minted kind='child' row gives its
# final separator an ownership meaning. Retained compute identities are opaque, including '/child:'.


def retire_child_executions(conn, execution_id):
    """A child never outlives the execution that reserved it: every live descendant goes terminal
    with it, its read receipts shrink and its open session row is ended. A late child write is
    then refused ``stale_generation`` like any write after retirement."""
    candidates = conn.execute("SELECT execution_id,session_id FROM worker_executions "
                              "WHERE execution_id>=? AND execution_id<? AND status!='terminal'",
                              descendant_range(execution_id)).fetchall()
    # Prefixes find candidates, never prove ownership: another retained compute
    # root can itself contain '/child:' and have a genuine subtree beneath it.
    owned = [row for row in candidates
             if child_ownership(conn, row['execution_id'], execution_id) is ChildOwnership.OWNED]
    _retire_children(conn, owned)


def descendant_range(execution_id):
    """Indexed bounds of possible descendant spellings; not proof of ownership."""
    return execution_id + CHILD_SEPARATOR, execution_id + CHILD_SEPARATOR[:-1] + ';'


def execution_lineage(conn, execution_id):
    """Known owner-minted edges, nearest execution first, stopping at a root.

    Only a stored child row permits stripping its last separator. A compute
    root is opaque even when its ID contains that separator. A missing edge
    ends the proof rather than manufacturing a parent; callers needing a
    complete root must also check that the final row is not itself a child.
    """
    rows = []
    while True:
        row = conn.execute('SELECT execution_id,session_id,kind FROM worker_executions WHERE execution_id=?',
                           (execution_id,)).fetchone()
        if row is None:
            return tuple(rows)
        rows.append(row)
        if row['kind'] != 'child':
            return tuple(rows)
        parent, separator, _suffix = execution_id.rpartition(CHILD_SEPARATOR)
        if not separator:
            return tuple(rows)
        execution_id = parent


class ChildOwnership(Enum):
    OWNED = 'owned'
    FOREIGN = 'foreign'
    UNKNOWN = 'unknown'


def child_ownership(conn, execution_id, ancestor_id):
    """Positive stored ancestry, a distinct opaque root, or an incomplete proof.

    Retirement may touch only OWNED; replay must also refuse UNKNOWN. Treating
    either missing proof as ownership or missing ownership as absence is unsafe.
    """
    lineage = execution_lineage(conn, execution_id)
    if any(row['execution_id'] == ancestor_id for row in lineage[1:]):
        return ChildOwnership.OWNED
    if lineage and lineage[-1]['kind'] != 'child':
        return ChildOwnership.FOREIGN
    return ChildOwnership.UNKNOWN


def retire_stale_children(conn, epoch):
    """Owner restart: a child dies with its worker, which dies with its owner, so it is never
    adoptable; only its root execution can be recovered as ``unknown``."""
    _retire_children(conn, conn.execute("SELECT execution_id,session_id FROM worker_executions WHERE kind='child' "
                                        "AND status!='terminal' AND owner_epoch!=?", (epoch,)).fetchall())


def _retire_children(conn, rows):
    for child, _session_id in rows:
        conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (child,))
        _compact(conn, child)
        _end_child_row(conn, child)


def _end_child_row(conn, execution_id):
    import time
    conn.execute("UPDATE sessions SET ended_at=?,end_reason='agent_close' WHERE ended_at IS NULL "
                 "AND id=(SELECT session_id FROM worker_executions WHERE execution_id=? AND kind='child')",
                 (time.time(), execution_id))


def compact_terminal_receipts(conn, execution_id):
    """Every terminal transition calls this, so it also retires the execution's delegated children.
    Once an execution is terminal its read receipts are dead weight: a ``compression.history``
    read stores the whole transcript and a context read a full session row, so keeping them leaves
    one full-history copy per managed turn and ``state.db`` grows quadratically. They shrink to a
    marker in the closing transaction (an exact late replay is refused ``stale_generation``, as
    after retirement); ``payload_digest`` stays, so a late duplicate with other content still
    conflicts. Mutation acknowledgements (counts, row annotations, assignments) stay replayable."""
    retire_child_executions(conn, execution_id)
    _compact(conn, execution_id)
    # Self-finish also closes a real child row; the stored role, never spelling,
    # decides this. Compute roots with legacy '/child:' IDs keep their session.
    _end_child_row(conn, execution_id)


def _compact(conn, execution_id):
    conn.execute("UPDATE worker_receipts SET result_json=? WHERE execution_id=? AND json_valid(result_json) "
                 "AND (json_type(result_json, '$.messages') IS NOT NULL "
                 "OR json_type(result_json, '$.session') IS NOT NULL)",
                 (json.dumps(RETIRED_RECEIPT), execution_id))


def retired_receipt(result_json):
    return json.loads(result_json) == RETIRED_RECEIPT
