"""A managed worker (every Kanban run) keeps the credential pool its key was picked from.

``worker_route`` took the key of a pool entry and dropped the pool, so a worker could never refresh or
rotate it. The in-process turn passes the pool; a worker must too, unless a launch key was bound (that
key is the user's choice and is never swapped for a pooled account).
"""
import json
import logging

from tests.gateway.test_managed_worker_route_key import _constructed_agent, _execute, _routed_frame

MODEL = 'gpt-5.3-codex'
CODEX = {'provider': 'openai-codex'}


def _codex_home(tmp_path, monkeypatch, n=3):
    import hermes_cli.auth as auth_mod
    home = tmp_path / 'hermes-home'
    home.mkdir(parents=True, exist_ok=True)
    rows = [{'id': f'acct-{i}', 'label': f'acct-{i}', 'auth_type': 'oauth', 'priority': i,
             'source': f'manual:acct-{i}', 'access_token': f'fake-access-{i}',
             'refresh_token': f'fake-refresh-{i}'} for i in range(n)]
    (home / 'auth.json').write_text(json.dumps({'version': 1, 'credential_pool': {'openai-codex': rows}}))
    monkeypatch.setenv('HERMES_HOME', str(home))

    def _dead(*args, **kwargs):
        raise RuntimeError('refresh rejected')
    monkeypatch.setattr(auth_mod, 'refresh_codex_oauth_pure', _dead)


def test_worker_agent_is_built_with_the_pool_its_key_came_from(tmp_path, monkeypatch, caplog):
    frame = _routed_frame(tmp_path, monkeypatch, MODEL, CODEX)
    _codex_home(tmp_path, monkeypatch)

    with caplog.at_level(logging.INFO, logger='gateway.session_worker_construct'):
        built = _execute(frame, monkeypatch)

    pool = built['credential_pool']
    assert pool.provider == 'openai-codex'
    assert built['api_key'] in {entry.runtime_api_key for entry in pool.entries()}
    assert 'managed worker: credential pool openai-codex attached, 3 entries' in caplog.messages


def test_worker_fails_over_on_an_expired_token(tmp_path, monkeypatch):
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import recover_after_classification
    from agent.turn_retry_state import TurnRetryState
    from tests.agent.test_codex_pool_failover import _sdk_token_expired

    frame = _routed_frame(tmp_path, monkeypatch, MODEL, CODEX)
    _codex_home(tmp_path, monkeypatch)
    agent = _constructed_agent(frame, monkeypatch)
    failed, err = agent.api_key, _sdk_token_expired()
    classified = classify_api_error(err, provider=agent.provider, model=agent.model,
                                    base_url=agent.base_url, api_key=agent.api_key)

    recovered, _ = recover_after_classification(
        agent, err, classified, TurnRetryState(), status_code=401,
        error_context=agent._extract_api_error_context(err), messages=[], api_messages=[])

    assert recovered
    assert agent.api_key != failed and agent.api_key.startswith('fake-access-')


def test_bound_launch_key_gets_no_pool(tmp_path, monkeypatch, caplog):
    frame = _routed_frame(tmp_path, monkeypatch, MODEL, CODEX, api_key='fake-launch-key')
    _codex_home(tmp_path, monkeypatch)

    with caplog.at_level(logging.INFO, logger='gateway.session_worker_construct'):
        built = _execute(frame, monkeypatch)

    assert built['api_key'] == 'fake-launch-key' and built.get('credential_pool') is None
    assert 'managed worker: no credential pool, a bound launch key is used as is' in caplog.messages
