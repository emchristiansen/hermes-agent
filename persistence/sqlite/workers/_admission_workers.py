"""An admission's private compute workers, one per claim: the reservation identity and its exact ownership links.

A claim reserves ``admission-worker:<id>`` the first time and ``admission-worker:<id>:g<generation>`` for a later
claim of the same admission (the rerun of a lost turn after an owner kill, ``_redelivery``). Spelling is not
ownership: legacy admission ids are arbitrary text, including ``:g2``. Each new reservation commits exact links in
``state_meta`` (the execution's owner, the admission's claims); legacy rows and receipts are never rewritten.
Unreadable proof refuses :class:`persistence.workers.vocabulary.WorkerOwnershipConflict`.
"""

from __future__ import annotations

import json
import secrets

from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import (
    ADMISSION_WORKER_PREFIX, CLAIM_SUFFIX, WorkerOwnershipConflict, admission_worker_execution_ids,
)

from ..authority._runtime import WORKER_PREFIX, _admission

__all__ = ["admission_worker_rows", "claim_execution_id", "record_claim"]

_CLAIMS_KEY = 'gateway.admission_worker_claims.v1.'
_OWNER_KEY = 'gateway.admission_worker_owner.v1.'


def _identity_record(conn, key):
    row = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if row is None:
        return None
    try:
        value = json.loads(row[0])
        if value is None:
            raise ValueError('null identity record')
        return value
    except (TypeError, ValueError) as exc:
        raise WorkerOwnershipConflict('invalid retained identity record') from exc


def _claim_links(conn, admission_id):
    links = _identity_record(conn, _CLAIMS_KEY + admission_id)
    if links is None:
        return []
    if (not isinstance(links, list) or any(not isinstance(key, str) for key in links)
            or len(links) != len(set(links))):
        raise WorkerOwnershipConflict('invalid retained admission claim links')
    return links


def _execution_owner(conn, execution_id):
    owner = _identity_record(conn, _OWNER_KEY + execution_id)
    if owner is not None and (not isinstance(owner, str) or not owner):
        raise WorkerOwnershipConflict('invalid retained execution owner')
    return owner


def _legacy_elsewhere(conn, admission_id, execution_id, session_id):
    """Exclude a legacy spelling only with positive foreign physical-scope proof.

    Merely finding another imported ID is not enough: a queued ':g2' admission
    must not hide a real generation-2 worker of its prefix admission. Ambiguous
    or no-longer-readable lineage stays conservatively fenced.
    """
    try:
        current = _admission(conn, admission_id)
    except AuthorityRefusal as exc:
        if exc.reason == 'not_found':
            return False
        raise

    def targets(row):
        try:
            lineage = json.loads(row['lineage_json'])
            if not isinstance(lineage, list) or any(not isinstance(key, str) for key in lineage):
                return None
            return {row['target_session_id'], *lineage}
        except (KeyError, IndexError, TypeError, ValueError):
            return None
    own = targets(current)
    if own is None or session_id in own:
        return False
    spelling = execution_id[len(ADMISSION_WORKER_PREFIX):]
    alternatives = {spelling}
    parent, suffix, generation = spelling.rpartition(CLAIM_SUFFIX)
    if suffix and generation.isdigit():
        alternatives.add(parent)
    for other_id in alternatives - {admission_id}:
        try:
            other = _admission(conn, other_id)
        except AuthorityRefusal as exc:
            if exc.reason == 'not_found':
                continue
            raise
        foreign = targets(other)
        if foreign is not None and session_id in foreign:
            return True
    return False


def admission_worker_rows(conn, admission_id):
    """``(execution_id, status, generation)`` of every worker the admission's claims reserved: exact new links plus
    unambiguous legacy roots, including physically moved workers.

    A legacy numeric suffix is not ownership proof: disjoint retained admission
    scopes disambiguate old first/retry spellings. Tombstones count too. Ambiguous
    legacy roots remain conservatively fenced. Explicit new ownership takes priority
    over all spellings; it never rewrites an old worker, receipt or adoption digest.
    """
    first, _ = admission_worker_execution_ids(admission_id, 0)
    links = _claim_links(conn, admission_id)
    rows = {}
    for execution_id in links:
        row = conn.execute('SELECT execution_id,status,generation FROM worker_executions WHERE execution_id=?',
                           (execution_id,)).fetchone()
        if row is None:
            # Terminal session retirement moves (never fabricates) the existing
            # worker receipt to a tombstone. Keep that retained fence readable.
            retired = _identity_record(conn, WORKER_PREFIX + execution_id)
            if (not isinstance(retired, dict) or retired.get('execution_id') != execution_id
                    or retired.get('status') != 'terminal' or type(retired.get('generation')) is not int):
                raise WorkerOwnershipConflict('missing or inconsistent retained worker tombstone')
            row = (execution_id, retired['status'], retired['generation'])
        if _execution_owner(conn, execution_id) != admission_id:
            raise WorkerOwnershipConflict('retained worker owner does not match admission claim link')
        rows[execution_id] = tuple(row)
    legacy = conn.execute("SELECT execution_id,status,generation,session_id FROM worker_executions "
                          "WHERE kind='compute' AND (execution_id=? OR substr(execution_id,1,?)=?)",
                          (first, len(first + CLAIM_SUFFIX), first + CLAIM_SUFFIX)).fetchall()
    for row in legacy:
        execution_id = row[0]
        if execution_id != first and not execution_id[len(first + CLAIM_SUFFIX):].isdigit():
            continue
        owner = _execution_owner(conn, execution_id)
        if owner is not None:
            if owner == admission_id:
                if execution_id not in links:
                    raise WorkerOwnershipConflict('retained worker owner has no admission claim link')
                rows[execution_id] = tuple(row[:3])
            continue
        if _legacy_elsewhere(conn, admission_id, execution_id, row[3]):
            continue
        rows[execution_id] = tuple(row[:3])
    return list(rows.values())


def _portable(execution_id):
    """The managed worker's outbox key domain (``agent.managed_worker.outbox_name``): ':' maps to '-', and the
    result must be 1-200 characters of ``[A-Za-z0-9_-]``."""
    name = execution_id.replace(':', '-')
    return 1 <= len(name) <= 200 and all(ch.isascii() and (ch.isalnum() or ch in '_-') for ch in name)


def claim_execution_id(conn, admission_id, generation):
    """One reservation per claim, preserving every predecessor and unrelated identity: the first claim's
    ``admission-worker:<id>``, a later claim's ``...:g<generation>``. A predecessor still live, or not older than
    *generation*, is ``admission_conflict``."""
    prior = admission_worker_rows(conn, admission_id)
    if any(status != 'terminal' or type(earlier) is not int or earlier >= generation
           for _execution_id, status, earlier in prior):
        raise AuthorityRefusal('admission_conflict')
    first, claimed = admission_worker_execution_ids(admission_id, generation)
    candidate = claimed if prior else first
    # A legacy first id and another admission's retry may have identical spelling. Allocate around an
    # unrelated retained key, never delete it or narrow imports; an imported id outside the outbox key
    # domain need not be repeated in the execution key.
    if not _portable(candidate):
        candidate = ADMISSION_WORKER_PREFIX + secrets.token_hex(32)
    while (conn.execute('SELECT 1 FROM worker_executions WHERE execution_id=?', (candidate,)).fetchone()
           or _execution_owner(conn, candidate) is not None
           or _identity_record(conn, WORKER_PREFIX + candidate) is not None):
        candidate = ADMISSION_WORKER_PREFIX + secrets.token_hex(32)
    return candidate


def record_claim(conn, admission_id, execution_id):
    """Commit the exact links of a new reservation: the execution's owner and the admission's claim list."""
    links = _claim_links(conn, admission_id)
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                 (_OWNER_KEY + execution_id, json.dumps(admission_id)))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (_CLAIMS_KEY + admission_id, json.dumps([*links, execution_id])))
