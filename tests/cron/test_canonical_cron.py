"""Agent cron must enter the owner before importing any agent-side storage."""
import asyncio
from contextlib import asynccontextmanager

from cron import scheduler
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_agent_cron_is_transport_only_and_refuses_without_owner(monkeypatch):
    from hermes_cli import gateway_client
    calls = []

    @asynccontextmanager
    async def unavailable():
        calls.append('connect')
        raise gateway_client.GatewayClientError('owner_unavailable')
        yield

    monkeypatch.setattr(gateway_client, 'connect_gateway', unavailable)
    monkeypatch.setattr(scheduler, '_prepare_job_prompt', lambda *a: (_ for _ in ()).throw(
        AssertionError('agent prompt preparation belongs to the owner')))
    result = scheduler.run_job({'id': 'job', 'prompt': 'test'}, execution_id='fire')
    assert calls == ['connect']
    assert result[0] is False and 'owner_unavailable' in result[3]


def test_owner_ticker_uses_direct_admission_without_loopback(monkeypatch):
    from gateway import session_cron
    from types import SimpleNamespace
    from hermes_constants import get_hermes_home
    import threading

    async def probe():
        authority = SimpleNamespace(db=SimpleNamespace(db_path=str(get_hermes_home() / 'state.db')),
                                    persistence=storage_handle(get_hermes_home()))
        session_cron.bind_owner(authority)
        calls = []

        async def request(owner, operation, params, actor=None):
            assert owner is authority
            calls.append((operation, threading.get_ident()))
            if operation == 'submit':
                return {'session_id': 'cron-fire', 'admission_id': 'admit'}
            return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}

        monkeypatch.setattr(session_cron, 'operation', request)
        # A nested job must not inherit its parent's execution authorization.
        token = session_cron._execution.set((authority, 'parent-session', 'parent-job', 'parent-fire'))
        try:
            result = await asyncio.to_thread(scheduler.run_job, {'id': 'job'}, execution_id='fire')
        finally:
            session_cron._execution.reset(token)
        assert result == (True, 'document', 'answer', None)
        assert [op for op, _ in calls] == ['submit', 'status']
        assert all(tid == threading.get_ident() for _, tid in calls)
        session_cron.unbind_owner(authority)

    asyncio.run(probe())


def test_lost_cron_ack_retains_identity_instead_of_reporting_failure(tmp_path, monkeypatch):
    from cron.scheduler_authority import run_canonical_job, CronExecutionUnknown
    from hermes_cli import gateway_client
    from hermes_constants import get_hermes_home
    import json
    import pytest

    class Peer:
        async def rpc(self, method, **params):
            raise gateway_client.GatewayClientError('Gateway disconnected')

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire')
    records = list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text())['params']['request_id'] == 'fire'


def test_dial_failure_before_submit_redials_the_owner(monkeypatch):
    """An owner just restarted may miss the handshake deadline; nothing was submitted, so the fire
    redials instead of booking the slot as FAILED."""
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    dials, sleeps = [], []

    class Peer:
        async def rpc(self, method, **params):
            if method == 'cron.submit':
                return {'session_id': 'cron-fire', 'admission_id': 'admit'}
            return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}

    @asynccontextmanager
    async def flaky():
        dials.append('connect')
        if len(dials) < 3:
            raise gateway_client.GatewayClientError('Gateway connection failed; no local fallback')
        yield Peer()

    async def no_wait(delay):
        sleeps.append(delay)

    monkeypatch.setattr(gateway_client, 'connect_gateway', flaky)
    monkeypatch.setattr(scheduler_authority.asyncio, 'sleep', no_wait)
    result = scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire')
    assert result == (True, 'document', 'answer', None)
    assert len(dials) == 3
    assert sleeps == list(scheduler_authority.CANONICAL_CONNECT_RETRY_DELAYS_S[:2])


def test_dial_failure_that_persists_still_books_a_failed_run(monkeypatch):
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    dials = []

    @asynccontextmanager
    async def down():
        dials.append('connect')
        raise gateway_client.GatewayClientError('Gateway connection failed; no local fallback')
        yield

    async def no_wait(delay):
        pass

    monkeypatch.setattr(gateway_client, 'connect_gateway', down)
    monkeypatch.setattr(scheduler_authority.asyncio, 'sleep', no_wait)
    result = scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire')
    assert result[0] is False and 'Gateway connection failed' in result[3]
    assert len(dials) == len(scheduler_authority.CANONICAL_CONNECT_RETRY_DELAYS_S) + 1
