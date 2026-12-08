"""The frozen card payload, live recovery receipt and point-addressable historical binding."""

import json
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

from persistence.core.canonical import canonical_json
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.retirement import VIEWER_CLOSE_PREFIX

from ._runtime import _epoch

# At the incident's 85 KiB per binding, sixteen legacy rows are about 1.3 MiB per transaction.
RECEIPT_BATCH = 16
_CURSOR = 'gateway.kanban_receipt_sweep.v1'
_REF = 'launch_context_ref'


def packed(receipt):
    """Keep the exact serialized policy input for replay of its credential fingerprint."""
    policy = receipt['policy']
    raw = policy.get('kanban_json')
    if policy.get('source') != 'kanban' or not raw:
        return receipt, None
    context = json.loads(raw)
    if not isinstance(context, dict) or 'context' not in context:
        return receipt, None
    header = {k: v for k, v in context.items() if k not in ('context', 'goal_text')}
    header[_REF] = receipt['session_id']
    return dict(receipt, policy=dict(policy, kanban_json=canonical_json(header))), zlib.compress(raw.encode())


def hydrated(conn, receipt):
    policy = receipt.get('policy')
    if not isinstance(policy, dict) or policy.get('source') != 'kanban' or not policy.get('kanban_json'):
        return receipt
    header = json.loads(policy['kanban_json'])
    if not isinstance(header, dict) or _REF not in header:
        return receipt
    if header[_REF] != receipt.get('session_id') or not isinstance(header[_REF], str):
        raise AuthorityRefusal('storage_unavailable')
    row = conn.execute('SELECT snapshot FROM kanban_launch_contexts WHERE session_id=?', (receipt['session_id'],)).fetchone()
    if row is None:
        raise AuthorityRefusal('storage_unavailable')
    try:
        original = zlib.decompress(row[0]).decode()
    except (TypeError, UnicodeError, zlib.error) as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    return dict(receipt, policy=dict(policy, kanban_json=original))


def store_snapshot(conn, sid, snapshot):
    if snapshot is not None:
        conn.execute('INSERT INTO kanban_launch_contexts VALUES (?,?) ON CONFLICT(session_id) '
                     'DO UPDATE SET snapshot=excluded.snapshot', (sid, snapshot))


def closed(context):
    """Only an ended row for this exact attempt proves the dispatcher's side is settled."""
    try:
        with closing(sqlite3.connect(Path(context['db']).as_uri() + '?mode=ro', uri=True)) as board:
            return board.execute('SELECT 1 FROM task_runs WHERE id=? AND task_id=? AND claim_lock=? '
                                 'AND ended_at IS NOT NULL', (context['run_id'], context['task_id'],
                                 context['claim_lock'])).fetchone() is not None
    except (KeyError, TypeError, ValueError, sqlite3.Error, OSError):
        return False


def settled(conn, receipt):
    sid = receipt['session_id']
    target = receipt['entry']['session_id']
    return (conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND principal_id=? "
                         "AND request_id=? AND status='terminal'", (sid, receipt['principal_id'], receipt['request_id'])).fetchone()
            and not conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status IN "
                                 "('started','queued','unknown')", (sid,)).fetchone()
            and not conn.execute("SELECT 1 FROM worker_executions WHERE session_id IN (?,?) AND status IN "
                                 "('registered','running','unknown')", (sid, target)).fetchone()
            and not conn.execute('SELECT 1 FROM state_meta WHERE key=?', (VIEWER_CLOSE_PREFIX + sid,)).fetchone())


def _candidates(rows):
    for key, raw in rows:
        try:
            receipt = json.loads(raw)
            policy = receipt['policy']
            if policy.get('source') != 'kanban' or not policy.get('kanban_json'):
                continue
            if (receipt['session_id'] != key[len(POLICY_PREFIX):]
                    or not all(isinstance(value, str) for value in
                               (receipt['entry']['session_id'], receipt['principal_id'], receipt['request_id']))):
                continue
            compact, snapshot = packed(receipt)
            ended = closed(json.loads(policy['kanban_json']))
            if snapshot is not None or ended:
                yield key, raw, compact, snapshot, ended
        except (ValueError, TypeError, AttributeError, KeyError):
            continue  # An invalid binding supplies no evidence of a closed run.


def _apply(conn, candidates):
    for key, raw, receipt, snapshot, ended in candidates:
        sid = receipt['session_id']
        # The read and board check preceded the write; a replaced or orphaned binding stays put.
        if not conn.execute('SELECT 1 FROM state_meta JOIN sessions ON sessions.id=? '
                            'WHERE key=? AND value=?', (sid, key, raw)).fetchone():
            continue
        if snapshot is not None:
            store_snapshot(conn, sid, snapshot)
            conn.execute('UPDATE state_meta SET value=? WHERE key=?', (canonical_json(receipt), key))
        if ended and settled(conn, receipt):
            conn.execute('INSERT INTO kanban_closed_bindings(key,session_id,target,value) '
                         'SELECT key,?,?,value FROM state_meta WHERE key=?',
                         (sid, receipt['entry']['session_id'], key))
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))


def sweep(holder, epoch, session_id):
    """A point retirement never moves the migration cursor.
    A full pass resumes at its last committed batch and visits only the live namespace.
    """
    cursor = POLICY_PREFIX
    if session_id is None:
        with holder._read_ctx() as conn:
            saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (_CURSOR,)).fetchone()
        if saved:
            cursor = saved[0]
    else:
        saved = None
    while True:
        with holder._read_ctx() as conn:
            if session_id is None:
                rows = conn.execute('SELECT key,value FROM state_meta WHERE key GLOB ? AND key>? ORDER BY key LIMIT ?',
                                    (POLICY_PREFIX + '*', cursor, RECEIPT_BATCH)).fetchall()
            else:
                rows = conn.execute('SELECT key,value FROM state_meta WHERE key=?', (POLICY_PREFIX + session_id,)).fetchall()
        last = session_id is not None or len(rows) < RECEIPT_BATCH
        candidates = list(_candidates(rows))
        if candidates or (last and saved):
            def write(conn):
                _epoch(conn, epoch)
                _apply(conn, candidates)
                if session_id is None:
                    if last:
                        conn.execute('DELETE FROM state_meta WHERE key=?', (_CURSOR,))
                    else:
                        conn.execute('INSERT INTO state_meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                                     (_CURSOR, rows[-1][0]))
            holder._execute_write(write)
            saved = True
        if last:
            return
        cursor = rows[-1][0]
