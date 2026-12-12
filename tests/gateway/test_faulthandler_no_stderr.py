"""Regression: #110437 — SIGUSR2 dumps stacks without terminating the gateway."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.waiting import wait_until


_SIGUSR2_CHILD = """
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace, coroutine

sys.path.insert(0, sys.argv[2])
from gateway.run_startup import GatewayStartupMixin

log_dir = Path(sys.argv[1])
runner = object.__new__(GatewayStartupMixin)
runner.config = SimpleNamespace(log_dir=str(log_dir))

async def nested_event_wait():
    (log_dir / "ready").touch()
    await asyncio.Event().wait()

@coroutine
def generator_bridge():
    yield from nested_event_wait()

async def wait_for_signal():
    runner._start_install_faulthandler()
    await generator_bridge()

asyncio.run(wait_for_signal())
"""


@pytest.mark.platforms("posix")
def test_sigusr2_stack_dump_leaves_the_gateway_running(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    child = subprocess.Popen(
        [sys.executable, "-c", _SIGUSR2_CHILD, str(tmp_path), str(repo_root)],
        stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    log = tmp_path / "gateway_faulthandler.log"
    try:
        wait_until(
            lambda: (tmp_path / "ready").exists() or child.poll() is not None,
            timeout=60, what="child to reach its nested wait",
        )
        assert child.poll() is None
        child.send_signal(signal.SIGUSR2)

        def nested_dump():
            assert child.poll() is None, f"gateway died on SIGUSR2 (rc={child.returncode})"
            dump = log.read_text(encoding="utf-8")
            return dump if "in nested_event_wait" in dump and "in generator_bridge" in dump else ""

        dump = wait_until(nested_dump, timeout=60, what="the suspended await chain")
        assert "Thread 0x" in dump or "Current thread" in dump
        assert child.poll() is None
    finally:
        child.kill()
        _, stderr = child.communicate(timeout=60)
    assert stderr == ""
