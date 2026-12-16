"""Caller -> running finite Kanban session discovery: ``session.kanban_run``.

A caller that wants to steer or redirect the live attempt of a card names the run it means (board, task,
run id). The owner answers with that attempt's session and the execution generation that attempt is
running, so the caller can carry both into the existing ``session.steer`` / ``session.redirect``
(``session:control``), whose protected control point rechecks claim, run and generation.

Read-only contract (stated exactly): no session is attached, resumed or restored, and no retirement timer is
refreshed (``LISTING_READ``). The board is opened ``mode=ro`` and never initialized: an absent board stays
absent (no database, no directory) and is ``not_found``. SQLite may create or update the ``-wal``/``-shm``
sidecars as any reader of a WAL database does; no database content, schema or file is created or modified.
(``immutable=1`` is deliberately not used: it would read without the current WAL and answer stale data.) Internal finite sessions stay out of
``session.active_list`` and the pickers; this exact lookup is the only route to one, and it binds only
a claim that is current now:

- the task is ``running`` and ``current_run_id`` is the named run (a run that ended, was reclaimed or was
  replaced by a newer run is ``stale_kanban_claim``, never rebound to its successor);
- the run's ``owner_admitted`` marker names this owner's database and a session that is live here;
- that session's saved policy is the same board card and run (``card_context``);
- a started claim exists on it, and its generation is the one returned.

The caller must hold ``session:read`` and pass ``authorize`` for the discovered session under the caller's
own identity: no credential is read or minted here.
"""
import asyncio
import json
from pathlib import Path

from persistence.core.errors import AuthorityRefusal


def _owner_db(authority):
    """Worker thread: this owner's store location, as ``gateway.session_kanban.run_task`` records it in the
    ``owner_admitted`` marker (the legacy ``authority.db.db_path`` went with the old session store)."""
    from gateway.session_persistence import authority_persistence
    from persistence_assembly import store_location
    scope = authority_persistence(authority).scope
    return (store_location(scope) or scope.profile_dir).resolve()


def _read_claim(authority, params):
    """Worker thread: ``(session_id, db_path)`` of the run's owner admission iff the card's claim is current.

    The board is opened by a genuinely read-only, non-initializing reader (``mode=ro``): a board that is
    absent stays absent and is ``not_found``, whatever name or ``HERMES_KANBAN_DB`` pin selected the path; a
    file without the kanban schema is not a board either. Nothing is created, migrated or backfilled."""
    import sqlite3
    from hermes_cli import kanban_db as kb
    db_path = kb.kanban_db_path(board=params['board'])
    if not db_path.is_file():
        raise AuthorityRefusal('not_found')
    conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        conn.row_factory = sqlite3.Row
        conn.text_factory = kb._lossy_text
        try:
            task = kb.get_task(conn, params['task_id'])
            marker = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? "
                                  "AND kind='owner_admitted' ORDER BY id DESC LIMIT 1",
                                  (params['task_id'], params['run_id'])).fetchone()
        except sqlite3.OperationalError as exc:  # no tasks table: not an initialized board
            raise AuthorityRefusal('not_found') from exc
    finally:
        conn.close()
    if not (task and task.status == 'running' and task.current_run_id == params['run_id']):
        raise AuthorityRefusal('stale_kanban_claim')
    if marker is None:
        raise AuthorityRefusal('not_found')
    payload = json.loads(marker[0])
    if not isinstance(payload.get('session_id'), str) or Path(str(payload.get('db'))).resolve() != _owner_db(authority):
        raise AuthorityRefusal('not_found')  # admitted by another owner: not this endpoint's session
    return payload['session_id'], str(db_path)


def _is_this_run(authority, session_id, generation, params, db_path):
    """Worker thread: the session's saved policy for *generation* is exactly this board card and run."""
    from gateway.session_managed_worker import card_context
    card = card_context(authority, session_id, generation)
    return (card is not None and card.get('task_id') == params['task_id'] and card.get('run_id') == params['run_id']
            and Path(card['db']).resolve() == Path(db_path).resolve())


async def kanban_run(connection, ref, params):
    required = {'board': str, 'task_id': str, 'run_id': int}
    if (set(params) - set(required) - {'profile'}
            or any(type(params.get(key)) is not kind for key, kind in required.items())):
        raise AuthorityRefusal('invalid_params')
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    authority = connection.authority
    if params.get('profile') is not None:
        from hermes_cli.profiles import profile_matches_home
        if not isinstance(params['profile'], str):
            raise AuthorityRefusal('invalid_params')
        if params['profile'] and not profile_matches_home(params['profile'], Path(authority.profile_id)):
            raise AuthorityRefusal('profile_mismatch')
    session_id, db_path = await asyncio.to_thread(_read_claim, authority, params)
    from gateway.session_contract import SessionRef
    ref = SessionRef(authority.profile_id, session_id)
    # Live BEFORE authorize: ``authorize`` restores a stored session that is not live, and a read must not
    # restore anything. The check and the authorization share one synchronous step on the owner loop, so
    # no await lets the entry leave between them; a session that is gone anyway is refused as stale.
    if session_id not in authority.sessions:
        raise AuthorityRefusal('stale_kanban_claim')
    from gateway.session_retirement import LISTING_READ
    token = LISTING_READ.set(True)  # a lookup must not reset a retired route's idle timer
    try:
        await authority.authorize_async(connection.actor, ref, 'session:read')
    except AuthorityRefusal as exc:
        if exc.reason == 'not_found':
            raise AuthorityRefusal('stale_kanban_claim') from exc
        raise
    finally:
        LISTING_READ.reset(token)
    live = authority.sessions.get(session_id)
    if live is None:
        raise AuthorityRefusal('stale_kanban_claim')
    with live.event_stream.lock:
        handle = authority._handle(ref)
    if handle.execution_state != 'running':
        raise AuthorityRefusal('stale_kanban_claim')
    if not await asyncio.to_thread(_is_this_run, authority, session_id, handle.execution_generation, params, db_path):
        raise AuthorityRefusal('stale_kanban_claim')
    return {'board': params['board'], 'task_id': params['task_id'], 'run_id': params['run_id'],
            'session_id': session_id, 'execution_generation': handle.execution_generation,
            'owner': {'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
                      'epoch': authority.epoch}}
