"""Aborting a restart leaves a real managed control channel usable."""
import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner


CHILD = r'''
import json, threading
import tools.approval, tools.clarify_gateway
from agent.managed_worker import WorkerControls
class Channel:
    def send(self, kind, **fields):
        print(json.dumps({'type': kind, **fields}), flush=True)
c = WorkerControls(Channel(), 'disposable')
print(json.dumps({'type': 'ready'}), flush=True)
def ask():
    answer = c._ask('question', [], False)
    print(json.dumps({'type': 'answer', 'value': answer}), flush=True)
t = threading.Thread(target=ask)
t.start()
t.join()
c.finish.wait()
print(json.dumps({'type': 'finished', 'stopped': c.stopped.is_set()}), flush=True)
'''


@pytest.mark.asyncio
async def test_failed_restart_preserves_managed_control_and_result(tmp_path, monkeypatch):
    child = await asyncio.create_subprocess_exec(
        sys.executable, '-c', CHILD, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, 'HERMES_HOME': str(tmp_path)})
    async def receive():
        return json.loads(await asyncio.wait_for(child.stdout.readline(), 10))
    try:
        assert (await receive())['type'] == 'ready'
        prompt = await receive()
        assert prompt['type'] == 'clarify'
        runner = GatewayRunner(GatewayConfig())
        runner._running = True
        runner._restart_after_turn_timeout = 0
        monkeypatch.setattr(runner, '_active_work_count', lambda: 1)
        monkeypatch.setattr(runner, '_awaitable_work_count', lambda: 1)
        monkeypatch.setattr(runner, 'stop', AsyncMock())
        monkeypatch.setattr(runner, '_scale_to_zero_status', lambda *args: None)
        assert runner.request_restart(preserve_active=True)
        await asyncio.wait_for(runner._restart_task, 10)
        runner.stop.assert_not_awaited()
        assert child.returncode is None
        child.stdin.write((json.dumps({'type': 'clarify', 'prompt_id': prompt['prompt_id'], 'value': 'kept'}) + '\n').encode())
        await child.stdin.drain()
        assert (await receive())['type'] == 'prompt_settled'
        assert await receive() == {'type': 'answer', 'value': 'kept'}
        child.stdin.write(b'{"type":"finish"}\n')
        await child.stdin.drain()
        assert await receive() == {'type': 'finished', 'stopped': False}
        assert await asyncio.wait_for(child.wait(), 10) == 0
    finally:
        if child.returncode is None:
            child.kill()
            _, stderr = await child.communicate()
            print(stderr.decode())
