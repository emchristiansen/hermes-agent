"""Contended gateway reads leave the owner loop free to release the writer."""
import asyncio
import math
import threading
import time

import pytest

from gateway.session_api_turn import admit_api_turn_async
from tests.fixtures.storage_holder import raw_holder


async def _admit(api):
    return await admit_api_turn_async(api, session_id='lane', request_id='once',
                                      user_message='hello', conversation_history=[])


@pytest.mark.asyncio
@pytest.mark.parametrize('door', ['cron', 'api'])
async def test_submission_waits_for_fallback_reader_on_worker(door, api, owner, monkeypatch):
    from cron import jobs
    from gateway import run, session_cron
    from persistence.sqlite import _holder

    owner.runner.adapters = {}
    # Isolate the session row read from the earlier lineage snapshot.
    monkeypatch.setattr(owner, 'logical_owner', lambda sid: sid)
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    monkeypatch.setattr(jobs, 'get_job', lambda jid: {'id': jid, 'prompt': 'hello', 'model': 'fixture'})
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'model': {}, 'platform_toolsets': {'cli': []}})
    db = raw_holder(owner.persistence)
    # Reproduce a store with no pooled reader while retaining the actual writer and fallback mutex.
    monkeypatch.setattr(db, '_checkout_read_conn', lambda **kwargs: None)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    deadlines = []
    mutex = _holder.writer_mutex_until

    def hold(conn):
        loop.call_soon_threadsafe(started.set)
        return release.wait(60)

    def observe(lock, deadline, **kwargs):
        if lock is db._lock and kwargs.get('site') == 'StoreHolder._read_ctx':
            deadlines.append(deadline)
            loop.call_soon_threadsafe(release.set)
        return mutex(lock, deadline, **kwargs)

    writer = asyncio.create_task(asyncio.to_thread(db._execute_write, hold))
    try:
        await asyncio.wait_for(started.wait(), 60)
        monkeypatch.setattr(_holder, 'writer_mutex_until', observe)
        before = time.monotonic()
        if door == 'cron':
            params = {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None}
            receipt = await session_cron.operation(owner, 'submit', params)
            assert receipt['admission_id']
        else:
            _, ref, row = await _admit(api)
            assert ref.session_id == 'lane' and row['status'] == 'queued'
        assert await writer
        assert deadlines and math.isfinite(deadlines[0]) and deadlines[0] >= before + 60
    finally:
        release.set()
        await writer


@pytest.mark.asyncio
@pytest.mark.parametrize('race', ['held', 'advanced'])
async def test_api_claim_retries_publication_without_pausing(api, owner, monkeypatch, race):
    from gateway import session_api
    from gateway.session_route_retry import RouteAdvanced

    _, ref, admitted = await _admit(api)
    store = owner.runner.session_store
    publish = session_api.publish_api_session
    attempts = []

    # Lock contention can outlast two publication rounds without invalidating the head.
    failures = 6 if race == 'held' else 1

    def race_during_publication(authority, sid, plan):
        attempts.append(sid)
        if len(attempts) <= failures:
            if race == 'advanced':
                raise RouteAdvanced()
            assert store._lock.acquire(blocking=False)
            asyncio.get_running_loop().call_soon(store._lock.release)
        return publish(authority, sid, plan)

    monkeypatch.setattr(session_api, 'publish_api_session', race_during_publication)
    claim = await owner._claim_with_retry(ref, owner.sessions[ref.session_id])
    assert claim is not None
    assert attempts == [ref.session_id] * (failures + 1)
    assert claim[0]['admission_id'] == admitted['admission_id']
    assert claim[0]['status'] == 'started'


@pytest.mark.asyncio
async def test_repeated_route_changes_refuse_only_the_checked_head(api, owner, monkeypatch):
    from gateway import session_api, session_authority
    from gateway.session_route_retry import RouteAdvanced

    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    monkeypatch.setattr(session_authority, '_CLAIM_RETRY_MIN_S', 0.0)
    _, ref, first = await _admit(api)
    _, _, second = await admit_api_turn_async(api, session_id='lane', request_id='next',
                                               user_message='next', conversation_history=[])
    waiter = owner.waiters[first['admission_id']] = asyncio.get_running_loop().create_future()
    publish = session_api.publish_api_session
    attempts = 0

    def unstable(authority, sid, plan):
        nonlocal attempts
        attempts += 1
        if attempts <= 3 or 6 < attempts <= 9:
            raise RouteAdvanced()
        if attempts <= 6:
            raise session_api.ApiIndexBusy('busy')
        return publish(authority, sid, plan)

    monkeypatch.setattr(session_api, 'publish_api_session', unstable)
    claim = await owner._claim_with_retry(ref, owner.sessions[ref.session_id])
    assert claim[0]['admission_id'] == second['admission_id']
    assert claim[0]['status'] == 'started'
    assert waiter.exception().reason == 'admission_conflict'
    refused = owner.persistence.admissions.get(admission_id=first['admission_id'])
    assert (refused.status, refused.outcome) == ('terminal', 'cancelled')
