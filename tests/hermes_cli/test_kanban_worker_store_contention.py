"""A Kanban worker asks again when its owner refuses for writer contention, instead of crashing the card.

Regression for the 2026-12-07 card crashes (runs 29334, 29336, 29338): the owner's ``kanban.run`` write
waited out its budget behind a long ``apply_worker_receipt`` and answered ``storage_unavailable`` with
``error.data.cause == 'locked'`` (nothing written). That is the host's condition, not the card's; the
worker counts it as an answer and asks again (``kanban.run`` is idempotent per attempt). Any other
``storage_unavailable`` stays final.
"""

import asyncio
from contextlib import asynccontextmanager

import pytest

from hermes_cli import gateway_client, kanban_worker_client


def _owner(refusals, submitted):
    """An owner that refuses ``kanban.run`` with each of *refusals* in turn, then admits it."""
    @asynccontextmanager
    async def connect():
        class _Client:
            events = asyncio.Queue()

            async def rpc(self, method, **params):
                submitted.append(method)
                if refusals:
                    raise refusals.pop(0)
                return {"session_id": "s1", "receipt": {"status": "terminal", "admission_id": "a1"}}

        yield _Client()

    return connect


def _locked():
    return gateway_client.GatewayRPCError("storage_unavailable", -32000,
                                          {"reason": "storage_unavailable", "cause": "locked"})


async def _no_sleep(_seconds):
    return None


@pytest.fixture()
def worker_env(monkeypatch):
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _no_sleep)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "card closed"})
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)


@pytest.mark.asyncio
async def test_worker_asks_again_after_a_lock_contention_refusal(monkeypatch, tmp_path, worker_env):
    submitted = []
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner([_locked(), _locked()], submitted))

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert submitted == ["kanban.run", "kanban.run", "kanban.run"]


@pytest.mark.asyncio
async def test_other_storage_refusals_stay_final(monkeypatch, tmp_path, worker_env):
    submitted = []
    damaged = gateway_client.GatewayRPCError("storage_unavailable", -32000, {"reason": "storage_unavailable"})
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner([damaged], submitted))

    with pytest.raises(gateway_client.GatewayRPCError, match="storage_unavailable"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert submitted == ["kanban.run"]
