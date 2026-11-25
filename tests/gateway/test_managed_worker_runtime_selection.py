"""Runtime selection must be decided before launching a managed worker."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef
from gateway import session_managed_worker as managed


def test_invalid_runtime_selection_does_not_spawn(tmp_path, monkeypatch):
    import gateway.session_worker_spawn as spawn
    import gateway.session_managed_worker_log as worker_log
    import hermes_constants

    (tmp_path / 'config.yaml').write_text('gateway:\n  managed_worker_launcher: /missing/worker\n')
    monkeypatch.setattr(hermes_constants, 'get_routing_process_hermes_home', lambda: tmp_path)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: None)
    monkeypatch.setattr(worker_log, 'worker_log_path', lambda profile: None)
    calls = []

    async def acquire(*args, **kwargs):
        calls.append(args)
        raise AssertionError('invalid selection reached Popen')

    monkeypatch.setattr(spawn, 'acquire_process', acquire)
    authority = SimpleNamespace(profile_id=str(tmp_path))
    with pytest.raises(ValueError, match='managed_worker_launcher'):
        asyncio.run(managed._spawn_registered_worker(authority, SessionRef('p', 's'), {'generation': 1}))
    assert calls == []
    assert authority._managed_spawning == {}


def test_selected_launcher_reaches_spawn_with_owner_environment(tmp_path, monkeypatch):
    import gateway.session_worker_spawn as spawn
    import gateway.session_managed_worker_log as worker_log
    import hermes_constants

    launcher = tmp_path / 'worker'
    launcher.write_text('#!/bin/sh\nexit 0\n')
    launcher.chmod(0o755)
    (tmp_path / 'config.yaml').write_text(f'gateway:\n  managed_worker_launcher: {launcher}\n')
    monkeypatch.setattr(hermes_constants, 'get_routing_process_hermes_home', lambda: tmp_path)
    worker_env = {'CONTROL_SENTINEL': 'owner'}
    monkeypatch.setattr(managed, '_worker_env', lambda authority: worker_env)
    monkeypatch.setattr(worker_log, 'worker_log_path', lambda profile: None)
    calls = []

    class Captured(Exception):
        pass

    async def acquire(popen, command, **kwargs):
        calls.append((command, kwargs))
        raise Captured()

    monkeypatch.setattr(spawn, 'acquire_process', acquire)
    authority = SimpleNamespace(profile_id=str(tmp_path))
    with pytest.raises(Captured):
        asyncio.run(managed._spawn_registered_worker(authority, SessionRef('p', 's'), {'generation': 1}))
    assert calls[0][0] == [str(launcher)]
    assert calls[0][1]['env'] is worker_env
    assert authority._managed_spawning == {}


def test_selected_launcher_runs_real_child(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import gateway.session_managed_worker_log as worker_log
    import hermes_constants

    import sys

    selected = tmp_path / 'selected'
    selected.mkdir()
    (selected / 'transitive.py').write_text("value = 'selected'\n")
    wrapper = tmp_path / 'worker'
    wrapper.write_text(
        f'#!{sys.executable}\n'
        'import json, os, sys\n'
        f'sys.path.insert(0, {str(selected)!r})\n'
        'import transitive\n'
        'print(json.dumps({"value": transitive.value, "module": transitive.__file__, '
        '"cwd": os.getcwd(), "control": os.environ["CONTROL"]}), flush=True)\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    (tmp_path / 'config.yaml').write_text(f'gateway:\n  managed_worker_launcher: {wrapper}\n')
    monkeypatch.setattr(hermes_constants, 'get_routing_process_hermes_home', lambda: tmp_path)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: dict(os.environ, CONTROL='selector-control'))
    monkeypatch.setattr(worker_log, 'worker_log_path', lambda profile: None)
    authority = SimpleNamespace(profile_id=str(tmp_path))

    async def exercise():
        worker, process = await managed._spawn_registered_worker(authority, SessionRef('p', 's'), {'generation': 1})
        try:
            frame = await worker.next_frame(timeout=20, ack=20)
            assert frame['value'] == 'selected'
            assert frame['control'] == 'selector-control'
            assert frame['cwd'] == str(managed.Path(managed.__file__).resolve().parents[1])
            assert Path(frame['module']).is_relative_to(selected)
            assert await asyncio.to_thread(process.wait, 20) == 0
        finally:
            worker.close()

    asyncio.run(exercise())


def test_distinct_selections_leave_existing_child_and_parent_unchanged(tmp_path, monkeypatch):
    import os
    import sys
    import gateway.session_managed_worker_log as worker_log
    import hermes_constants

    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    for name in ('first', 'second'):
        launcher = tmp_path / name
        launcher.write_text(
            f'#!{sys.executable}\n'
            'import json, os, sys\n'
            f'name = {name!r}\n'
            'print(json.dumps({"name": name, "control": os.environ["CONTROL"]}), flush=True)\n'
            'sys.stdin.readline()\n'
            'print(json.dumps({"name": name, "control": os.environ["CONTROL"]}), flush=True)\n'
        )
        launcher.chmod(0o755)
    config = tmp_path / 'config.yaml'
    monkeypatch.setattr(hermes_constants, 'get_routing_process_hermes_home', lambda: tmp_path)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: dict(os.environ, CONTROL=authority.profile_id))
    monkeypatch.setattr(worker_log, 'worker_log_path', lambda profile: None)
    parent_env, parent_cwd = dict(os.environ), os.getcwd()

    async def exercise():
        children = []
        try:
            for name in ('first', 'second'):
                config.write_text(f'gateway:\n  managed_worker_launcher: {tmp_path / name}\n')
                authority = SimpleNamespace(profile_id=name)
                worker, process = await managed._spawn_registered_worker(
                    authority, SessionRef(name, name), {'generation': 1})
                children.append((worker, process))
                assert await worker.next_frame(timeout=20, ack=20) == {'name': name, 'control': name}
            first, first_process = children[0]
            first_process.stdin.write(b'continue\n')
            first_process.stdin.flush()
            assert await first.next_frame(timeout=20, ack=20) == {'name': 'first', 'control': 'first'}
            assert first_process.poll() is None or first_process.returncode == 0
        finally:
            for worker, process in children:
                if process.poll() is None:
                    process.stdin.close()
                await asyncio.to_thread(process.wait, 20)
                worker.close()

    asyncio.run(exercise())
    assert dict(os.environ) == parent_env
    assert os.getcwd() == parent_cwd


def test_pinned_process_selection_ignores_conflicting_routed_profile(tmp_path, monkeypatch):
    import hermes_constants

    process_home = tmp_path / 'process'
    profile_home = tmp_path / 'profile'
    process_home.mkdir()
    profile_home.mkdir()
    process_launcher = process_home / 'worker'
    profile_launcher = profile_home / 'worker'
    for launcher in (process_launcher, profile_launcher):
        launcher.write_text('#!/bin/sh\nexit 0\n')
        launcher.chmod(0o755)
    for home, launcher in ((process_home, process_launcher), (profile_home, profile_launcher)):
        (home / 'config.yaml').write_text(f'gateway:\n  managed_worker_launcher: {launcher}\n')
    monkeypatch.setattr(hermes_constants, '_PINNED_PROCESS_HERMES_HOME', str(process_home))
    token = hermes_constants.set_hermes_home_override(profile_home)
    try:
        assert hermes_constants.get_hermes_home() == profile_home
        assert managed._managed_worker_command() == [str(process_launcher)]
    finally:
        hermes_constants.reset_hermes_home_override(token)


def test_absent_and_malformed_process_config_are_distinct(tmp_path, monkeypatch):
    import hermes_constants
    import sys

    monkeypatch.setattr(hermes_constants, 'get_routing_process_hermes_home', lambda: tmp_path)
    assert managed._managed_worker_command() == [sys.executable, '-m', 'agent.managed_worker']
    (tmp_path / 'config.yaml').write_text('gateway: [broken\n')
    with pytest.raises(ValueError, match='managed_worker_launcher'):
        managed._managed_worker_command()
