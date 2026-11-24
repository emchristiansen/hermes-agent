"""Execution-bound consultation admission through the worker receipt transaction."""

import asyncio
import hashlib
import json
import logging
import sqlite3

from hermes_state_runtime import RuntimeStoreError, apply_worker_receipt


def pending_consultation_callers(db):
    """Find only unattempted requests; uncertain inference is never replayed."""
    with db._read_ctx() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='terminal_consultations'").fetchone():
            return []
        rows = conn.execute('''SELECT DISTINCT c.caller_id FROM terminal_consultations c
            LEFT JOIN terminal_consultation_attempts a USING (caller_id, request_id)
            WHERE c.destination=c.caller_id AND ((c.result_json IS NULL AND a.request_id IS NULL)
                  OR (c.result_json IS NOT NULL AND c.acknowledged=0))''').fetchall()
        return [row[0] for row in rows]


def _return_identity(caller_id, request_id, attempt=0):
    raw = json.dumps([caller_id, request_id], ensure_ascii=False, separators=(',', ':')).encode()
    return 'consultation:' + hashlib.sha256(raw).hexdigest() + ':' + str(attempt)


async def admit_consultation_return(authority, item):
    """Admit the retained answer through its owning session's authenticated route.

    Admission is not consumption; the retained return stays unacknowledged until a
    later check observes a completed or steered admission.
    """
    from gateway.platforms.event import MessageEvent
    from hermes_state_runtime import find_session_admission
    caller, request = item['caller_id'], item['request_id']
    if item['destination'] != caller:
        raise ValueError('return destination is not the bound caller')
    live = authority.sessions.get(caller)
    if live is None:
        raise RuntimeStoreError('not_found')
    entry = authority.runner.session_store.lookup_by_session_key(live.route)
    if entry is None:
        raise RuntimeStoreError('not_found')
    principal = 'automation:' + live.route
    attempt = 0
    while True:
        identity = _return_identity(caller, request, attempt)
        row = await asyncio.to_thread(find_session_admission, authority.db, principal_id=principal,
                                      session_id=caller, request_id=identity)
        if row is None:
            break
        if row['status'] == 'terminal' and row['outcome'] in ('completed', 'steered'):
            return True
        if row['outcome'] == 'steering':
            return False
        if row['status'] not in ('terminal', 'unknown'):
            return False
        # A failed, interrupted, or unknown attempt may have consumed the text.
        # Repeating it is allowed; the earlier identity remains intact for audit.
        attempt += 1
    text = 'Terminal consultation result:\n' + json.dumps(item['result'], ensure_ascii=False, sort_keys=True)
    event = MessageEvent(text=text, source=live.source, internal=True, message_id=identity,
                         metadata={'gateway_session_key': live.route, 'gateway_session_id': entry.session_id})
    await authority.admit_automation(authority.runner._adapter_for_source(live.source), event, identity)
    return False


def consultation_delivery_pending(db, caller_id):
    with db._read_ctx() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='terminal_consultations'").fetchone():
            return False
        return conn.execute('''SELECT 1 FROM terminal_consultations
            WHERE caller_id=? AND destination=caller_id AND result_json IS NOT NULL AND acknowledged=0 LIMIT 1''',
            (caller_id,)).fetchone() is not None


def schedule_consultations(authority, caller_id):
    """Schedule a rescan on the owning loop, including after an exact receipt retry."""
    scans = getattr(authority, '_consultation_scans', None)
    if scans is None:
        scans = authority._consultation_scans = {}
    state = scans.get(caller_id)
    if state is not None:
        state['rescan'] = True
        state['wake'].set()
        if state['task'].done() and state['physical'] is not None:
            state['task'] = asyncio.create_task(state['scan']())
        return
    state = scans[caller_id] = {'rescan': True, 'wake': asyncio.Event(), 'physical': None}

    async def scan():
        physical = state['physical']
        try:
            from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
            while state['rescan'] and not authority.retiring and not authority.retired:
                state['rescan'] = False
                state['wake'].clear()
                def consume():
                    from gateway.session_authorities import owner_scope
                    with owner_scope(authority, hydrate_secrets=True):
                        store = TerminalConsultationStore(authority.db)
                        consumer = TerminalConsultationConsumer(store, caller_id, epoch=authority.epoch)
                        cursor = 0
                        produced = False
                        while True:
                            results = consumer.consume(limit=100, after_rowid=cursor)
                            produced = produced or any(result.get('status') == 'retained' for result in results)
                            if len(results) < 100:
                                return produced
                            with authority.db._read_ctx() as conn:
                                row = conn.execute('SELECT rowid FROM terminal_consultations '
                                                   'WHERE caller_id=? AND request_id=?',
                                                   (caller_id, results[-1]['request_id'])).fetchone()
                            if row is None or row[0] <= cursor:
                                raise RuntimeError('consultation scan cursor lost')
                            cursor = row[0]
                if physical is None:
                    physical = asyncio.create_task(asyncio.to_thread(consume))
                    state['physical'] = physical
                store = await asyncio.to_thread(TerminalConsultationStore, authority.db)
                returns = await asyncio.to_thread(store.pending_returns, caller_id)
                deliveries = getattr(authority, '_consultation_deliveries', None)
                if deliveries is None:
                    deliveries = authority._consultation_deliveries = {}
                async def deliver(item, key):
                    from agent.side_question import TerminalReturnDispatcher
                    delivery = deliveries[key]
                    stop = delivery['wake']
                    loop = asyncio.get_running_loop()
                    class OneReturn:
                        def pending_returns(self, _caller):
                            return [item]
                        def acknowledge(self, caller, request):
                            store.acknowledge(caller, request)
                            loop.call_soon_threadsafe(stop.set)
                    async def send(current):
                        try:
                            return await admit_consultation_return(authority, current)
                        except PermissionError:
                            delivery['rescan'] = False
                            stop.set()
                            raise
                        except OSError:
                            raise
                        except sqlite3.OperationalError as exc:
                            from hermes_state import is_sqlite_lock_error
                            if is_sqlite_lock_error(exc):
                                raise
                            delivery['rescan'] = False
                            stop.set()
                            raise
                        except Exception:
                            delivery['rescan'] = False
                            stop.set()
                            raise
                    dispatcher = TerminalReturnDispatcher(OneReturn(), caller_id, send)
                    try:
                        await dispatcher.run(stop, wake=delivery['rescan_wake'])
                    finally:
                        deliveries.pop(key, None)
                        if delivery['rescan'] and not authority.retiring and not authority.retired:
                            schedule_consultations(authority, caller_id)
                # Coalesce repeated scans while a return is in flight, without losing the wake.
                for item in returns:
                    key = (caller_id, item['request_id'])
                    if key in deliveries:
                        deliveries[key]['rescan'] = True
                        deliveries[key]['rescan_wake'].set()
                    else:
                        delivery = deliveries[key] = {'rescan': False, 'wake': asyncio.Event(), 'rescan_wake': asyncio.Event()}
                        delivery['task'] = asyncio.create_task(deliver(item, key))
                wake = asyncio.create_task(state['wake'].wait())
                try:
                    await asyncio.wait((physical, wake), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    wake.cancel()
                    await asyncio.gather(wake, return_exceptions=True)
                if physical.done():
                    # A completed consultation may have produced a return after the snapshot.
                    if physical.result():
                        state['rescan'] = True
                    physical = None
                    state['physical'] = None
                elif state['rescan']:
                    # Rescan delivery while retaining exclusive custody of the same consumer.
                    continue
        except Exception:
            logging.getLogger(__name__).exception('Consultation scan failed for %s', caller_id)
        finally:
            if physical is not None and not physical.done():
                def finished(done):
                    if not done.cancelled():
                        try:
                            state['rescan'] = bool(done.result()) or state['rescan']
                        except Exception:
                            logging.getLogger(__name__).exception('Consultation consumer failed for %s', caller_id)
                    if scans.get(caller_id) is state and state['task'].done():
                        scans.pop(caller_id, None)
                        if state['rescan'] and not authority.retiring and not authority.retired:
                            schedule_consultations(authority, caller_id)
                physical.add_done_callback(finished)
            else:
                scans.pop(caller_id, None)
                if state['rescan'] and not authority.retiring and not authority.retired:
                    schedule_consultations(authority, caller_id)

    state['scan'] = scan
    state['task'] = asyncio.create_task(scan())


def _logical_caller(conn, session_id, execution_id):
    """Resolve only an authenticated admission worker's validated logical owner."""
    prefix = 'admission-worker:'
    if not execution_id.startswith(prefix):
        return session_id
    row = conn.execute('SELECT target_session_id FROM session_admissions WHERE admission_id=?',
                       (execution_id[len(prefix):],)).fetchone()
    if row is None:
        raise RuntimeStoreError('permission_denied')
    from hermes_state_local_lineage import local_physical_target
    owner = row['target_session_id']
    if local_physical_target(conn, owner) != session_id:
        from hermes_state_local import POLICY_PREFIX
        saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + owner,)).fetchone()
        if saved is None or session_id not in json.loads(saved[0]).get('lineage', []):
            raise RuntimeStoreError('permission_denied')
    return owner


def _admit(db, conn, session_id, payload, *, execution_id):
    if not isinstance(payload, dict) or set(payload) != {'request_id', 'subject_session_id', 'question'}:
        raise RuntimeStoreError('invalid_params')
    if any(not isinstance(payload[key], str) or not payload[key].strip() for key in payload):
        raise RuntimeStoreError('invalid_params')
    if conn.execute('SELECT 1 FROM sessions WHERE id=?', (payload['subject_session_id'],)).fetchone() is None:
        raise RuntimeStoreError('not_found')
    caller = _logical_caller(conn, session_id, execution_id)
    values = (caller, payload['request_id'], payload['subject_session_id'], caller, payload['question'])
    conn.execute('INSERT OR IGNORE INTO terminal_consultations '
                 '(caller_id, request_id, subject_session_id, destination, question) VALUES (?, ?, ?, ?, ?)', values)
    row = conn.execute('SELECT subject_session_id, destination, question FROM terminal_consultations '
                       'WHERE caller_id=? AND request_id=?', values[:2]).fetchone()
    if tuple(row) != values[2:]:
        raise RuntimeStoreError('admission_conflict')
    return {'request_id': payload['request_id'], 'status': 'retained_not_dispatched'}


async def worker_consultation_request(connection, ref, params):
    from gateway.session_worker import _SCOPE, verified_worker_claim
    if set(params) != _SCOPE | {'epoch', 'sequence', 'operation', 'payload'}:
        raise RuntimeStoreError('invalid_params')
    await verified_worker_claim(connection, ref, params)
    authority = connection.authority
    from agent.side_question import TerminalConsultationStore
    await asyncio.to_thread(TerminalConsultationStore, authority.db)
    from functools import partial
    result = await asyncio.to_thread(
        apply_worker_receipt, authority.db,
        **{key: params[key] for key in ('epoch', 'execution_id', 'session_id', 'generation',
                                        'sequence', 'operation', 'payload')},
        handlers={'consultation.admit': partial(_admit, execution_id=params['execution_id'])})
    def caller():
        with authority.db._read_ctx() as conn:
            return _logical_caller(conn, params['session_id'], params['execution_id'])
    schedule_consultations(authority, await asyncio.to_thread(caller))
    return result
