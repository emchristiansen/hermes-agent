"""A person's message whose turn an owner's end cut short runs again: at least once.

Eric's rule: every message is delivered at least once; a replay (the same message answered twice) is fine. A turn
in flight when its owner stopped (or died) was settled ``interrupted`` or fenced ``unknown`` and never answered.

The message is queued again in its own FIFO place (its ``seq``, the same admission, a new claim and generation), so
the next owner runs it as an ordinary turn. Only a turn that reached no tool is queued again: a turn that ran (or
called) any tool may have had side effects and is never re-run silently; it keeps its notice and waits for the
person. A turn whose claim still has a worker execution nobody proved ended (registered, running, or ``unknown``
after the boot's fence) is not tool-free either: a worker acts outside the transcript, so it is never queued again
and its worker is never retired here (:func:`unresolved_execution`). Unattended rows (cron, automation, webhook,
Kanban card) keep their own recovery (``gateway.session_unattended_unknown``).

Durable inputs, each written in the transaction that decides it:

- the claim's transcript mark (``CLAIM_MARK_PREFIX``, written by the claim): rows above it on the conversation were
  written by this turn, so a tool row there means the turn reached a tool;
- the owed redelivery (``REDELIVER_PREFIX``), naming the claim and the status it is owed from: a stopping owner
  commits it with an interrupted turn's settlement (``terminal``), the next owner's boot with the fence of a lost
  turn (``unknown``), and a failed owner-stop settlement with its fallback fence. The boot queues every one it finds
  again (:func:`redeliver_recovered`), so a boot cut short after the fence still runs the turn at the next boot, and
  until then the marker keeps the turn's accepted media held (``_admission_media``).
"""

from __future__ import annotations

import json
import logging

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._state.keys import prefix_range

from ._runtime import RESULT_PREFIX, _epoch

__all__ = [
    "CLAIM_MARK_PREFIX",
    "REDELIVER_PREFIX",
    "drop_claim_mark",
    "owe",
    "owe_lost_turns",
    "owed_admissions",
    "owed_redelivery",
    "redeliverable",
    "redeliver_recovered",
    "unresolved_execution",
    "write_claim_mark",
]

logger = logging.getLogger(__name__)

# The claim's transcript mark, durable: a turn lost with its owner is only queued again when nothing above the mark
# is a tool step.
CLAIM_MARK_PREFIX = 'gateway.admission.claim_mark.v1.'
REDELIVER_PREFIX = 'gateway.admission.redeliver.v1.'


def _claim_transcript(conn, session_id):
    """The physical transcript a claim of ``session_id`` writes to (a local owner's current target), kept with its
    mark: the turn's tool steps are found there even once it is compressed or rotated away."""
    from ._local import local_physical_target
    try:
        return local_physical_target(conn, session_id)
    except AuthorityRefusal:
        return session_id


def write_claim_mark(conn, row, *, epoch, generation, mark):
    """In the claim's own write: the claim's transcript mark and the transcript it writes to."""
    conn.execute('INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)', (
        CLAIM_MARK_PREFIX + row['admission_id'],
        json.dumps({'epoch': epoch, 'generation': generation, 'mark': mark,
                    'physical': _claim_transcript(conn, row['target_session_id'])})))


def drop_claim_mark(conn, admission_id):
    conn.execute('DELETE FROM state_meta WHERE key=?', (CLAIM_MARK_PREFIX + admission_id,))


def _claim_mark(conn, row):
    """The saved mark of ``row``'s own claim (``mark``: the transcript high-water id; ``physical``: the transcript
    it wrote to), or None (no mark, or one of another claim)."""
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (CLAIM_MARK_PREFIX + row['admission_id'],)).fetchone()
    if saved is None:
        return None
    try:
        mark = json.loads(saved[0])
    except (TypeError, ValueError) as exc:
        raise AuthorityRefusal('storage_unavailable', field='claim_mark', detail='invalid claim-mark proof') from exc
    if not isinstance(mark, dict):
        raise AuthorityRefusal('storage_unavailable', field='claim_mark', detail='invalid claim-mark proof')
    if mark.get('epoch') != row['owner_epoch'] or mark.get('generation') != row['generation']:
        return None
    return mark if type(mark.get('mark')) is int and mark['mark'] >= 0 else None


def _reached_a_tool(conn, row, saved):
    """True when the turn wrote any tool call or tool result above its claim's mark, on its logical session, its
    lineage, the transcript it ran on (``saved['physical']``) or the compression chain of that transcript and of the
    current one: a compression or rotation since never hides a tool step."""
    from ._admission_store import _canonical_chain
    from ._local import local_physical_target
    sessions = set(json.loads(row['lineage_json'] or '[]')) | {row['target_session_id']}
    sessions.update(_canonical_chain(conn, local_physical_target(conn, row['target_session_id'])))
    if isinstance(saved.get('physical'), str) and conn.execute(
            'SELECT 1 FROM sessions WHERE id=?', (saved['physical'],)).fetchone() is not None:
        sessions.update(_canonical_chain(conn, saved['physical']))
    return conn.execute(
        "SELECT 1 FROM messages WHERE session_id IN (SELECT value FROM json_each(?)) AND id>? AND (role='tool' OR "
        "(role='assistant' AND tool_calls IS NOT NULL AND tool_calls NOT IN ('', '[]'))) LIMIT 1",
        (json.dumps(sorted(sessions)), saved['mark'])).fetchone() is not None


def unresolved_execution(conn, row) -> bool:
    """True unless every worker execution ``row``'s claim may own is proven ended (``terminal``).

    A worker's tool steps reach the transcript only through its owner, so a claim lost with a registered, running or
    (after the boot's fence) ``unknown`` worker may have run a tool no row records: tool-free is no proof while one
    can still act. The claim's executions are the ones its settlement retires (its generation and owner epoch on the
    logical owner and its physical transcript), the admission's own reservations wherever compression moved them,
    and the delegated children of each. Claim scope that cannot be read is unresolved, never "no worker". This never
    writes a worker row."""
    from ..workers._admission_workers import admission_worker_rows
    from ..workers._runtime_workers import ChildOwnership, child_ownership, descendant_range
    keys = row.keys()
    try:
        lineage = json.loads(row['lineage_json']) if 'lineage_json' in keys else None
    except (TypeError, ValueError):
        lineage = None
    generation, epoch, owner = row['generation'], row['owner_epoch'], row['target_session_id']
    if (not isinstance(lineage, list) or not all(isinstance(sid, str) for sid in lineage)
            or type(generation) is not int or type(epoch) is not int or not isinstance(owner, str)):
        logger.warning('Admission %s: its claim scope is unreadable, so its worker execution is unresolved',
                       row['admission_id'])
        return True
    targets = sorted({owner, lineage[-1] if lineage else owner})
    roots = conn.execute(
        f"SELECT execution_id, status FROM worker_executions WHERE "
        f"session_id IN ({','.join('?' * len(targets))}) AND generation=? AND owner_epoch=?",
        (*targets, generation, epoch)).fetchall()
    # Ownership links survive physical target moves and spelling collisions. Old legacy roots count too, but
    # another admission's ownership is never inferred from ':g<digits>'.
    roots = [*((key, status) for key, status in roots),
             *((key, status) for key, status, _generation in admission_worker_rows(conn, row['admission_id']))]
    if any(status != 'terminal' for _execution_id, status in roots):
        return True
    return any(child_ownership(conn, child[0], execution_id) is not ChildOwnership.FOREIGN
               for execution_id, _status in roots
               for child in conn.execute("SELECT execution_id FROM worker_executions WHERE execution_id>=? "
                                         "AND execution_id<? AND status IS NOT 'terminal'",
                                         descendant_range(execution_id)).fetchall())


def _payload(row):
    keys = row.keys()
    return row['payload'] if 'payload' in keys else json.loads(row['payload_json'])


def redeliverable(conn, row) -> bool:
    """A person's queued message whose lost turn reached no tool (its mark proves where it began) and whose claim has
    no worker execution that could still act (:func:`unresolved_execution`)."""
    from gateway.session_unattended_unknown import is_unattended
    if row['intent'] != 'queue' or is_unattended({'principal_id': row['principal_id'], 'payload': _payload(row)}):
        return False
    saved = _claim_mark(conn, row)
    return saved is not None and not unresolved_execution(conn, row) and not _reached_a_tool(conn, row, saved)


def owe(conn, row, status):
    """Owe a redelivery of ``row``'s claim once it is ``status`` (its settlement or its fence)."""
    conn.execute('INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)',
                 (REDELIVER_PREFIX + row['admission_id'],
                  json.dumps({'epoch': row['owner_epoch'], 'generation': row['generation'], 'status': status})))


def owe_lost_turns(conn, epoch):
    """In the boot's fence (before it sets them ``unknown``): owe a redelivery of each redeliverable person's turn a
    previous owner left started, in that same write."""
    for row in conn.execute("SELECT * FROM session_admissions WHERE status='started' AND owner_epoch!=?",
                            (epoch,)).fetchall():
        if redeliverable(conn, row):
            owe(conn, row, 'unknown')


def _owed_row(conn, admission_id, owed):
    """The admission an owed redelivery still names: the same claim, still in the status it is owed from, else
    None."""
    status = owed.get('status', 'terminal') if isinstance(owed, dict) else None
    if status not in ('terminal', 'unknown'):
        return None
    return conn.execute("SELECT * FROM session_admissions WHERE admission_id=? AND status=? AND owner_epoch=? "
                        "AND generation=?" + (" AND outcome='interrupted'" if status == 'terminal' else ''),
                        (admission_id, status, owed.get('epoch'), owed.get('generation'))).fetchone()


def owed_admissions(conn) -> set[str]:
    """The admissions whose owed redelivery the next owner has not yet run: they still own their inputs."""
    return {key[len(REDELIVER_PREFIX):] for key, value in
            conn.execute('SELECT key, value FROM state_meta WHERE key>=? AND key<?',
                         prefix_range(REDELIVER_PREFIX)).fetchall()
            if _owed_row(conn, key[len(REDELIVER_PREFIX):], json.loads(value)) is not None}


def owed_redelivery(conn, row) -> bool:
    """True when this claim's settlement or fence owed a redelivery the next owner has not yet run."""
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (REDELIVER_PREFIX + row['admission_id'],)).fetchone()
    if saved is None:
        return False
    owed = json.loads(saved[0])
    return (owed.get('epoch') == row['owner_epoch'] and owed.get('generation') == row['generation']
            and owed.get('status', 'terminal') == row['status'])


def _requeue(conn, row, status):
    """Back to its FIFO place: a new claim runs it. Refused (False, nothing written) while the lost claim has an
    unresolved worker execution: writing ``terminal`` over a worker nobody proved ended would only remove the claim
    fence (``unknown_execution``) that keeps a second run from racing it."""
    if unresolved_execution(conn, row):
        return False
    changed = conn.execute("UPDATE session_admissions SET status='queued',outcome=NULL,generation=NULL "
                           "WHERE admission_id=? AND status=?", (row['admission_id'], status)).rowcount == 1
    for prefix in (CLAIM_MARK_PREFIX, REDELIVER_PREFIX, RESULT_PREFIX):
        conn.execute('DELETE FROM state_meta WHERE key=?', (prefix + row['admission_id'],))
    if changed:
        conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (row['target_session_id'],))
    return changed


def redeliver_recovered(holder, *, epoch, notice) -> int:
    """Boot, after ``recover`` fenced the previous owner's turns: queue again every owed redelivery, each person's
    message whose lost turn reached no tool (owed by the fence, now ``unknown``; its transcript gets ``notice`` as
    the lost turn's boundary), including one a boot cut short after its fence left owed, and each redelivery a
    stopping owner owed. Returns how many were queued again. Claim marks of settled turns are dropped."""
    from ._admission_owner import close_discarded_turn

    def write(conn):
        _epoch(conn, epoch)
        queued = 0
        for key, value in conn.execute('SELECT key, value FROM state_meta WHERE key>=? AND key<? ORDER BY key',
                                       prefix_range(REDELIVER_PREFIX)).fetchall():
            row = _owed_row(conn, key[len(REDELIVER_PREFIX):], json.loads(value))
            if row is not None and unresolved_execution(conn, row):
                # A worker of the lost claim appeared or is still unresolved since the redelivery was owed: keep
                # the owed marker (and its media) and the claim's fence as they are.
                logger.warning('Owed redelivery of admission %s not queued: its lost claim has an unresolved '
                               'worker execution', row['admission_id'])
                continue
            if row is None or (row['status'] == 'unknown' and not redeliverable(conn, row)):
                conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
                continue
            if row['status'] == 'unknown':
                close_discarded_turn(holder, conn, row, notice)
            queued += _requeue(conn, row, row['status'])
        conn.execute("DELETE FROM state_meta WHERE key>=? AND key<? AND substr(key, ?) IN "
                     "(SELECT admission_id FROM session_admissions WHERE status='terminal')",
                     (*prefix_range(CLAIM_MARK_PREFIX), len(CLAIM_MARK_PREFIX) + 1))
        return queued
    queued = holder._execute_write(write)
    if queued:
        logger.info('Queued %d interrupted message(s) again for the next turn (at least once)', queued)
    return queued
