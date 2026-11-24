"""A cancelled return dispatcher must retain a running acknowledgement write."""
import asyncio
import threading

import pytest

from agent.side_question import TerminalReturnDispatcher


@pytest.mark.asyncio
async def test_cancel_waits_for_physical_acknowledgement():
    entered, release = threading.Event(), threading.Event()
    class Store:
        def acknowledge(self, caller, request):
            entered.set()
            assert release.wait(10)
    async def send(item):
        return True
    dispatcher = TerminalReturnDispatcher(Store(), 'caller', send)
    task = asyncio.create_task(dispatcher._attempt({'caller_id': 'caller', 'request_id': 'q'}))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_rescan_waits_for_inflight_send_then_retries():
    entered, release, second, stop, wake = (asyncio.Event() for _ in range(5))
    calls = []
    class Store:
        def pending_returns(self, caller):
            return [{'caller_id': caller, 'request_id': 'q'}]
        def acknowledge(self, caller, request):
            raise AssertionError('false return must not acknowledge')
    async def send(item):
        calls.append(item)
        if len(calls) == 1:
            entered.set()
            await release.wait()
        else:
            second.set()
        return False
    task = asyncio.create_task(TerminalReturnDispatcher(Store(), 'caller', send).run(stop, wake=wake))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        wake.set()
        await asyncio.sleep(0)
        assert len(calls) == 1
        release.set()
        await asyncio.wait_for(second.wait(), 3)
        assert len(calls) == 2
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(task, 3)
