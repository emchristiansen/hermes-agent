"""The explicit preserving request reports admission rather than completed restart."""
from types import SimpleNamespace
import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.platforms("linux")
def test_cli_request_reaches_disposable_gateway(tmp_path):
    from tests.gateway.fixtures.local_recovery_probe import child_env, daemon

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"multiplex_profiles": False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1")
    with daemon(root, home, env, barrier=False) as (owner, _desc):
        result = subprocess.run([sys.executable, "-m", "hermes_cli.main", "gateway", "request-preserving-pause"],
                                cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "not proof of exit" in result.stdout.lower()
        assert owner.wait(timeout=60) == 75


def test_cli_reports_admission_not_completion(monkeypatch, tmp_path, capsys):
    from gateway import control_socket
    from hermes_cli.gateway_preserving_request import request_preserving_pause
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_process_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: {"pid": 123, "start_time": 8})
    calls = []
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda home, **kw: calls.append(kw) or {"pausing": True, "pid": 123, "attempt_id": "abc"})
    request_preserving_pause(SimpleNamespace(gateway_command="request-preserving-pause"))
    output = capsys.readouterr().out
    assert calls == [{"expected_pid": 123, "expected_start_time": 8}]
    assert "abc" in output and "not proof" in output.lower()


def test_cli_unknown_response_refuses_without_retry_or_force(monkeypatch, tmp_path, capsys):
    from gateway import control_socket
    from hermes_cli.gateway_preserving_request import request_preserving_pause
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_process_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: {"pid": 123, "start_time": 8})
    requests = []
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active", lambda *a, **kw: requests.append(kw) or None)
    with pytest.raises(SystemExit) as exc:
        request_preserving_pause(SimpleNamespace(gateway_command="request-preserving-pause"))
    assert exc.value.code != 0
    assert len(requests) == 1
    assert "unknown" in capsys.readouterr().out.lower()


def test_cli_unknown_identity_sends_no_request(monkeypatch, tmp_path, capsys):
    from gateway import control_socket
    from hermes_cli.gateway_preserving_request import request_preserving_pause
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_process_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(control_socket, "identify_gateway", lambda home: {"pid": 123, "start_time": None})
    monkeypatch.setattr(control_socket, "pause_gateway_preserving_active",
                        lambda *args, **kwargs: pytest.fail("request sent with unknown identity"))
    with pytest.raises(SystemExit) as exc:
        request_preserving_pause()
    assert exc.value.code != 0
    assert "no pause request was sent" in capsys.readouterr().out.lower()
