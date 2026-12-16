"""The worker receipt transaction and the runtime operations it runs.

:func:`apply_worker_receipt` is the one receipt transaction every receipted worker verb runs; :func:`mutate_worker_execution`
builds the handler table of the closed worker operations and runs it. The operations ``session.context``,
``turn.release`` and ``compression.lock.release`` have no producer and no handler, so the dispatcher refuses them as it
refuses any unknown operation. Handlers take the store holder and the transaction's connection, and never commit.
"""

import json
import logging
import sqlite3
import time

from persistence.authority.vocabulary import admission_fingerprint
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import WORKER_MESSAGE_FIELDS, row_annotations

from ..authority._runtime import _epoch, _json, _text, _worker_assignment

logger = logging.getLogger("hermes_state")

# The contract vocabulary keeps the one copy.
_MESSAGE_FIELDS = WORKER_MESSAGE_FIELDS

# Every commit to the database invalidates the optimistic read, even another session's receipt.
# Limit reader checkouts and let other writers make progress between attempts.
_SNAPSHOT_BACKOFF_S = (0.01, 0.04)


def _worker_append(holder, conn, session_id, payload):
    if set(payload) - {'messages', 'turn_lease_holder'} or 'messages' not in payload:
        raise AuthorityRefusal('invalid_params')
    messages = payload['messages']
    if not isinstance(messages, list) or len(messages) > 1000:
        raise AuthorityRefusal('invalid_params')
    for msg in messages:
        if (not isinstance(msg, dict) or set(msg) - _MESSAGE_FIELDS
                or msg.get('role') not in ('user', 'assistant', 'system', 'tool')):
            raise AuthorityRefusal('invalid_params')
        # Existing row annotations can adopt only rows in THIS transcript.
        if '_row_id' in msg and not conn.execute(
                'SELECT 1 FROM messages WHERE id=? AND session_id=?',
                (msg['_row_id'], session_id)).fetchone():
            raise AuthorityRefusal('permission_denied')
    lease_holder = payload.get('turn_lease_holder')
    if lease_holder is not None:
        _text(lease_holder)
    from ..conversation._store.messages import _append_messages_in_transaction
    count = _append_messages_in_transaction(holder, conn, session_id, messages, turn_lease_holder=lease_holder)
    return {'count': count, 'annotations': row_annotations(messages)}


def _worker_turn(holder, conn, session_id, payload, operation, *, dead_lease=None):
    import time
    from ..authority.coordination import _claim_lease_row
    from ..conversation._store.compression import _session_turn_lease_key_on_conn
    if set(payload) != {'holder', 'ttl_seconds'}:
        raise AuthorityRefusal('invalid_params')
    lease_holder = _text(payload['holder'])
    ttl = payload.get('ttl_seconds', 300)
    if type(ttl) not in (float, int) or not 0.1 <= ttl <= 3600:
        raise AuthorityRefusal('invalid_params')
    key = _session_turn_lease_key_on_conn(holder, conn, session_id)
    now = time.time()
    if operation == 'turn.acquire':
        value = _claim_lease_row(conn, 'session_turn_leases', 'conversation_id', key,
            lease_holder, now, now + ttl,
            lambda h, e: float(e) <= now or (h, e) == dead_lease)[0]
    else:
        value = conn.execute('UPDATE session_turn_leases SET expires_at=? WHERE conversation_id=? AND holder=?',
                             (now + ttl, key, lease_holder)).rowcount > 0
    return {'value': value}


def _worker_usage(holder, conn, session_id, payload, *, auxiliary=False):
    from ..conversation._store.usage import (
        _MODEL_USAGE_FIELDS, _TOKEN_COUNTERS, _record_model_usage, _update_token_counts_in_transaction,
    )
    source = None
    if not auxiliary:
        # ``source`` is the worker platform (turn_usage.agent_session_source). A Desktop
        # managed worker passes ``gui``; created_surface maps that to ``desktop``. The row
        # is usually stamped at admission. A compression child can still be NULL (or an
        # auxiliary-usage ``unknown``), and this worker never create_session's it, so fill
        # only an unset column, as the creator upsert does.
        raw = payload.get('source')
        source = raw if isinstance(raw, str) else None
        payload = {k: v for k, v in payload.items() if k != 'source'}
    allowed = (_MODEL_USAGE_FIELDS - {'billing_mode', 'actual_cost_usd', 'cost_status', 'cost_source'} | {'task'}) if auxiliary else (_MODEL_USAGE_FIELDS | {'pricing_version', 'absolute', 'task', 'prompt_cache_clock'})
    if set(payload) - allowed:
        raise AuthorityRefusal('invalid_params')
    for key, value in payload.items():
        if key in (*_TOKEN_COUNTERS, 'api_call_count'):
            valid = type(value) is int and 0 <= value <= 2**53
        elif key in ('estimated_cost_usd', 'actual_cost_usd'):
            valid = value is None or (type(value) in (int, float) and 0 <= value <= 1e12)
        elif key == 'absolute':
            valid = type(value) is bool
        else:
            valid = value is None or (isinstance(value, str) and len(value) <= 4096)
        if not valid:
            raise AuthorityRefusal('invalid_params')
    if auxiliary:
        if not payload.get('task'):
            raise AuthorityRefusal('invalid_params')
        _record_model_usage(holder, conn, session_id, **({'api_call_count': 1} | payload))
    else:
        if payload.get('prompt_cache_clock') is not None:
            from ._context import stamp_cache_generation
            payload = dict(payload, prompt_cache_clock=stamp_cache_generation(conn, session_id,
                                                                              payload['prompt_cache_clock']))
        _update_token_counts_in_transaction(holder, conn, session_id, **payload)
        # The managed worker's platform is the policy label (gui), not the in-process
        # agent surface (desktop). Stamp the same created_surface the insert uses.
        from session_rules.surfaces import created_surface
        from ..conversation._store.compression import _UNSET_CREATED_SQL, stamp_compression_ancestors
        surfaced = created_surface(source)
        if surfaced:
            conn.execute(
                "UPDATE sessions SET created_source=? WHERE id=? AND "
                + _UNSET_CREATED_SQL.format(col="created_source"),
                (surfaced, session_id))
            stamp_compression_ancestors(conn, session_id)
    return {'value': None}


def _worker_finish(holder, conn, session_id, payload):
    if payload:
        raise AuthorityRefusal('invalid_params')
    return {'status': 'terminal'}


def _lease_to_probe(holder, conn, operation, session_id):
    from ..conversation._store.compression import _session_turn_lease_key_on_conn
    if operation == 'turn.acquire':
        key = _session_turn_lease_key_on_conn(holder, conn, session_id)
        sql = "SELECT holder, expires_at FROM session_turn_leases WHERE conversation_id=?"
    else:
        key = session_id
        sql = "SELECT holder, expires_at FROM compression_locks WHERE session_id=?"
    row = conn.execute(sql, (key,)).fetchone()
    return tuple(row) if row is not None and row['expires_at'] > time.time() else None


def _generation(conn):
    return conn, conn.total_changes, conn.execute("PRAGMA main.data_version").fetchone()[0]


def mutate_worker_execution(holder, *, epoch, execution_id, session_id, generation,
                            sequence, operation, payload):
    """One closed durable mutation and receipt; never call a self-committing API here."""
    from ._context import worker_prompt, worker_row_role, worker_sidecars, worker_tail_role, worker_tool_names
    from ._compression import WORKER_COMPRESSION_HANDLERS
    from ._lifecycle import WORKER_LIFECYCLE_HANDLERS
    handlers = {
        **WORKER_LIFECYCLE_HANDLERS,
        **WORKER_COMPRESSION_HANDLERS,
        'session.prompt': worker_prompt,
        'session.sidecars': worker_sidecars,
        'session.tools': worker_tool_names,
        'session.tail_role': worker_tail_role,
        'session.row_role': worker_row_role,
        'transcript.append': _worker_append,
        'execution.finish': _worker_finish,
        'usage.main': _worker_usage,
        'usage.auxiliary': lambda holder, conn, sid, p: _worker_usage(holder, conn, sid, p, auxiliary=True),
        **{name: (lambda holder, conn, sid, p, op=name, **kw: _worker_turn(holder, conn, sid, p, op, **kw))
           for name in ('turn.acquire', 'turn.renew')},
    }
    return apply_worker_receipt(holder, epoch=epoch, execution_id=execution_id, session_id=session_id,
                                generation=generation, sequence=sequence, operation=operation,
                                payload=payload, handlers=handlers)


def apply_worker_receipt(holder, *, epoch, execution_id, session_id, generation, sequence,
                         operation, payload, handlers):
    """The one worker receipt transaction every ``worker.persist`` family shares.

    An exact (execution, sequence, digest) retry returns the stored result; otherwise the
    epoch, assignment, live status and next sequence are fenced, the handler runs on
    a fenced connection and its result is stored as the receipt.
    Mutations run on the writer; large read projections use a checked snapshot.
    ``execution.finish`` is the only operation that makes the execution terminal.
    """
    from ._compression import project_worker_history, worker_receipt_assignment
    from ._runtime_workers import RETIRED_RECEIPT
    if type(sequence) is not int or sequence < 1 or not isinstance(operation, str) or operation not in handlers:
        raise AuthorityRefusal('invalid_params')
    encoded = _json(payload)
    payload_bytes = len(encoded.encode('utf-8', errors='surrogatepass'))
    if payload_bytes > 4 * 1024 * 1024:
        raise AuthorityRefusal('invalid_params')
    digest = admission_fingerprint(canonical_target=session_id,
                                  payload={'operation': operation, 'payload': json.loads(encoded)})
    def admitted(conn):
        _epoch(conn, epoch)
        if operation == 'compression.publish':
            row = worker_receipt_assignment(conn, execution_id, session_id, generation, sequence, digest)
        else:
            row = _worker_assignment(conn, execution_id, session_id, generation)
        if row['owner_epoch'] != epoch:
            raise AuthorityRefusal('stale_epoch')
        old = conn.execute('SELECT * FROM worker_receipts WHERE execution_id=? AND sequence=?',
                           (execution_id, sequence)).fetchone()
        if old is not None:
            if old['payload_digest'] != digest:
                raise AuthorityRefusal('admission_conflict')
            return old['result_json']
        if row['status'] not in ('registered', 'running'):
            raise AuthorityRefusal('stale_generation')
        if sequence != row['last_sequence'] + 1:
            raise AuthorityRefusal('invalid_params')
        return None

    claim = operation in {"turn.acquire", "compression.lock.acquire"}
    dead_lease = None

    def encode(rows):
        if operation == 'compression.history':
            rows = project_worker_history(holder, rows, snapshot_payload)
        elif operation == 'compression.context':
            from ..conversation._store.core import _session_row_dict
            rows = {'session': _session_row_dict(rows)}
        return json.dumps(rows, ensure_ascii=True, allow_nan=False)

    def read_rows(conn):
        return handlers[operation](holder, conn, session_id, snapshot_payload)

    def write(conn, prepared=None):
        prior = admitted(conn)
        if prior is not None:
            return prior
        changes = conn.total_changes
        if prepared is None:
            # Each SQLite retry gets fresh rows; rolled-back annotations must not escape.
            result = handlers[operation](holder, conn, session_id, json.loads(encoded),
                                         **({"dead_lease": dead_lease} if claim else {}))
            result_json = json.dumps(result, ensure_ascii=True, allow_nan=False)
        else:
            version, rows, result_json, final = prepared
            # BEGIN IMMEDIATE excludes commits until this receipt commits.
            # data_version on this writer detects foreign commits and total_changes its own writes.
            if _generation(conn) != version:
                if not final:
                    raise _ReceiptSnapshotChanged
                # Finish under BEGIN IMMEDIATE even on a continuously changing database.
                # Reuse the expensive history projection only for identical ordered input.
                current = read_rows(conn)
                if operation != 'compression.history' or current != rows:
                    result_json = encode(current)
        changed = conn.total_changes != changes or operation == 'execution.finish'
        conn.execute('INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(?,?,?,?)',
                     (execution_id, sequence, digest, result_json))
        conn.execute("UPDATE worker_executions SET last_sequence=?,status=? WHERE execution_id=?",
                     (sequence, 'terminal' if operation == 'execution.finish' else 'running', execution_id))
        if changed:
            conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (session_id,))
        if operation == 'execution.finish':
            from ._runtime_workers import compact_terminal_receipts
            compact_terminal_receipts(conn, execution_id)
        return result_json

    def inspect(conn):
        prior = admitted(conn)
        lease = _lease_to_probe(holder, conn, operation, session_id) if claim and prior is None else None
        return prior, _generation(conn), lease

    def transact(fn):
        return holder._execute_write(fn, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)

    started = time.monotonic()
    try:
        if operation in SNAPSHOT_READS or claim:
            snapshot_payload = json.loads(encoded)
            for pause in (*_SNAPSHOT_BACKOFF_S, None):
                # Exact retries need only the canonical receipt transaction, even when every reader is occupied.
                prior, version, lease = transact(inspect)
                if prior is not None:
                    result_json = prior
                    break
                if claim:
                    from process_identity import holder_process_is_dead
                    dead_lease = lease if lease and holder_process_is_dead(lease[0]) else None
                    result_json = transact(write)
                    break
                # Release the reader before waiting for the writer, including on DELETE-journal stores.
                with holder._read_ctx(pooled_only=True, independent=True) as reader:
                    if reader is None:
                        raise sqlite3.OperationalError("database is locked (receipt reader unavailable)")
                    reader.execute("BEGIN")
                    try:
                        prior = admitted(reader)
                        if prior is None:
                            rows = read_rows(reader)
                    finally:
                        reader.execute("ROLLBACK")
                if prior is not None:
                    result_json = prior
                    break
                prepared = (version, rows, encode(rows), pause is None)
                try:
                    result_json = transact(lambda conn, snapshot=prepared: write(conn, snapshot))
                    break
                except _ReceiptSnapshotChanged:
                    # Both the read permit and writer mutex have been returned.
                    del rows, prepared
                    time.sleep(pause)
        else:
            result_json = transact(write)
        result = json.loads(result_json)
        if result == RETIRED_RECEIPT:
            raise AuthorityRefusal('stale_generation')
        return result
    finally:
        # The holder's slow-write line names the code site only; every receipt shares it. Name the
        # operation and its payload size, so a long hold can be tied to what the worker asked for.
        elapsed = time.monotonic() - started
        threshold = getattr(holder, '_SLOW_WRITE_LOG_S', None)
        if threshold is not None and elapsed >= threshold:
            logger.warning('%s: worker receipt %s (%d payload bytes, execution %s, sequence %d) took %.1fs '
                           'including the wait for the writer', getattr(holder, 'db_path', '?'), operation, payload_bytes,
                           execution_id, sequence, elapsed)


# These queries may walk an entire lineage or project and encode the whole transcript.
SNAPSHOT_READS = frozenset({'compression.context', 'compression.lineage', 'compression.boundary',
                             'compression.history', 'session.next_title'})


class _ReceiptSnapshotChanged(Exception):
    pass
