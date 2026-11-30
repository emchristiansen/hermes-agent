"""A Hermes session fails over inside its Codex subscription pool, within the running turn.

The point of a pool of accounts is automatic failover. A call whose account answers 401 ``token_expired``, a usage limit,
a billing limit or a plain 429 must move to the next free entry and succeed; the turn gives up only
when no entry is free. A fake transport plays each upstream error; the real classifier, recovery
chain and ``CredentialPool`` decide what happens next.
"""
from __future__ import annotations

import json
import time

import pytest

from agent.error_classifier import classify_api_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

_CODEX_URL = "https://chatgpt.com/backend-api/codex"


class _Upstream(Exception):
    """The shape openai's APIStatusError gives the recovery chain: status, body, message."""

    def __init__(self, status: int, code: str, message: str, **extra):
        super().__init__(f"Error code: {status} - {message}")
        self.status_code = status
        self.message = message
        self.body = {"error": {"message": message, "type": extra.pop("type", "invalid_request_error"), "code": code, **extra}}


def _token_expired():
    return _Upstream(401, "token_expired", "fake: token expired")


def _usage_limit():
    return _Upstream(429, "usage_limit_reached", "The usage limit has been reached", type="usage_limit_reached",
                     resets_in_seconds=3 * 3600)


def _billing_limit():
    return _Upstream(402, "billing_hard_limit_reached",
                     "You have run out of credits. Your billing hard limit has been reached.")


def _rate_limited():
    return _Upstream(429, "rate_limit_exceeded", "Rate limit reached. Please try again in 2s.")


class _Agent:
    """The slice of AIAgent the recovery chain touches, bound to a real pool."""

    log_prefix = ""
    provider = "openai-codex"
    requested_provider = "openai-codex"
    api_mode = "codex_responses"
    base_url = _CODEX_URL
    model = "gpt-5.3-codex"
    _codex_reasoning_replay_enabled = True
    _codex_reasoning_replay_rejected = False
    _credential_pool_revert_id = None
    _interrupt_requested = False

    def __init__(self, pool):
        from agent.agent_runtime_helpers import recover_with_credential_pool

        self._credential_pool = pool
        self._auth_pool_refresh_counts = {}
        entry = pool.select()
        self.api_key = entry.runtime_api_key
        self._credential_pool_entry_id = entry.id
        self._recover_with_credential_pool = lambda **kw: recover_with_credential_pool(self, **kw)

    def _swap_credential(self, entry):
        self.api_key = entry.runtime_api_key
        self._credential_pool_entry_id = entry.id
        return True

    def _try_refresh_codex_client_credentials(self, *, force=True):
        return False  # the singleton path; the pool must recover without it

    def _extract_api_error_context(self, error):
        from agent.agent_runtime_helpers import extract_api_error_context
        return extract_api_error_context(error)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _pool(tmp_path, monkeypatch, n: int, *, refresh=None):
    """An n-entry Codex pool in a temp HERMES_HOME; ``refresh`` replaces the token POST."""
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"acct-{i}", "label": f"acct-{i}", "auth_type": "oauth", "priority": i,
             "source": f"manual:acct-{i}", "access_token": f"fake-access-{i}", "refresh_token": f"fake-refresh-{i}"}
            for i in range(n)]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": rows}}))
    (home / "config.yaml").write_text("credential_pool_strategies:\n  openai-codex: round_robin\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_cli.auth as auth_mod

    def _no_network_refresh(access_token, refresh_token):
        if refresh is None:
            raise AssertionError("unexpected refresh POST")
        return refresh(access_token, refresh_token)

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _no_network_refresh)
    from agent.credential_pool import load_pool
    return load_pool("openai-codex")


def _run_turn(agent, transport, *, max_calls: int = 12, max_retries: int = 3):
    """Drive one model call the way the turn loop does: on an error, run the recovery chain and
    retry at once when it says so; a declined recovery is a retryable failure retried on the loop's
    own budget (max_retries, its backoff without the sleep); anything else ends the turn.
    Returns (outcome, keys used)."""
    retry, used, retry_count = TurnRetryState(), [], 0
    for _ in range(max_calls):
        used.append(agent.api_key)
        try:
            return transport(agent.api_key), used
        except _Upstream as err:
            classified = classify_api_error(err, provider=agent.provider, model=agent.model,
                                            base_url=agent.base_url, api_key=agent.api_key)
            again, _pool_hit = recover_after_classification(
                agent, err, classified, retry, status_code=err.status_code,
                error_context=agent._extract_api_error_context(err), messages=[], api_messages=[])
            if again:
                continue
            retry_count += 1
            if classified.retryable and retry_count < max_retries:
                continue
            return err, used
    raise AssertionError(f"no verdict after {max_calls} calls: {used}")


def _fails_for(bad_keys: set, error_factory):
    def transport(key):
        if key in bad_keys:
            raise error_factory()
        return f"ok:{key}"
    return transport


def test_token_expired_refreshes_the_entry_once_and_retries(tmp_path, monkeypatch):
    refreshed = []

    def _refresh(access, refresh):
        refreshed.append(access)
        return {"access_token": access + "-new", "refresh_token": refresh + "-new"}

    pool = _pool(tmp_path, monkeypatch, 3, refresh=_refresh)
    agent = _Agent(pool)
    first = agent.api_key

    outcome, _used = _run_turn(agent, _fails_for({first}, _token_expired))

    assert outcome == f"ok:{first}-new"
    assert refreshed == [first]


def test_token_expired_with_a_dead_refresh_moves_to_the_next_entry(tmp_path, monkeypatch):
    def _refresh(access, refresh):
        raise RuntimeError("refresh_token_reused")

    pool = _pool(tmp_path, monkeypatch, 3, refresh=_refresh)
    agent = _Agent(pool)
    first = agent.api_key

    outcome, _used = _run_turn(agent, _fails_for({first}, _token_expired))

    assert isinstance(outcome, str) and outcome.startswith("ok:") and outcome != f"ok:{first}"
    benched = next(e for e in pool.entries() if e.runtime_api_key == first)
    assert benched.last_status in {"exhausted", "dead"}


def test_token_expired_that_survives_the_refresh_moves_to_the_next_entry(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch, 3,
                 refresh=lambda a, r: {"access_token": a + "-new", "refresh_token": r + "-new"})
    agent = _Agent(pool)
    first = agent.api_key

    outcome, _used = _run_turn(agent, _fails_for({first, first + "-new"}, _token_expired))

    assert isinstance(outcome, str) and outcome.startswith("ok:")
    assert outcome not in {f"ok:{first}", f"ok:{first}-new"}


@pytest.mark.parametrize("error_factory", [_usage_limit, _billing_limit], ids=["usage_limit", "billing_limit"])
def test_limit_benches_the_entry_and_retries_at_once_on_the_next(tmp_path, monkeypatch, error_factory):
    pool = _pool(tmp_path, monkeypatch, 3)
    agent = _Agent(pool)
    first = agent.api_key

    outcome, used = _run_turn(agent, _fails_for({first}, error_factory))

    assert used[0] == first and outcome == f"ok:{used[1]}" and used[1] != first
    assert len(used) == 2  # no same-entry retry
    benched = next(e for e in pool.entries() if e.runtime_api_key == first)
    assert benched.last_status == "exhausted"


def test_usage_limit_bench_lasts_until_the_stated_reset(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch, 3)
    agent = _Agent(pool)
    first = agent.api_key

    _run_turn(agent, _fails_for({first}, _usage_limit))

    benched = next(e for e in pool.entries() if e.runtime_api_key == first)
    assert benched.last_error_reset_at is not None
    assert benched.last_error_reset_at > time.time() + 2 * 3600


def test_plain_429_retries_once_then_rotates_to_another_free_entry(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch, 3)
    agent = _Agent(pool)
    first = agent.api_key

    outcome, used = _run_turn(agent, _fails_for({first}, _rate_limited))

    assert isinstance(outcome, str) and outcome.startswith("ok:") and outcome != f"ok:{first}"
    assert used[:2] == [first, first] and len(used) == 3  # the existing retry-once, then the next entry


@pytest.mark.parametrize("error_factory", [_usage_limit, _billing_limit, _rate_limited],
                         ids=["usage_limit", "billing_limit", "rate_limited"])
def test_all_entries_exhausted_gives_up_and_says_the_pool_is_exhausted(tmp_path, monkeypatch, caplog, error_factory):
    pool = _pool(tmp_path, monkeypatch, 2)
    agent = _Agent(pool)

    outcome, used = _run_turn(agent, lambda key: (_ for _ in ()).throw(error_factory()))

    assert isinstance(outcome, _Upstream)
    assert len(set(used)) == 2  # every entry was tried before giving up
    assert not pool.has_available()
    assert "Credential pool openai-codex exhausted" in caplog.text


def test_round_robin_skips_an_entry_benched_until_its_reset(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch, 3)
    limited = pool.entries()[1]
    pool.mark_exhausted_and_rotate(
        status_code=429, credential_id=limited.id,
        error_context={"reason": "usage_limit_reached", "reset_at": time.time() + 3600})

    picks = [pool.select().id for _ in range(6)]

    assert limited.id not in picks
    assert len(set(picks)) == 2


def _sdk_token_expired():
    """A Codex ``token_expired`` as openai's SDK raises it."""
    import httpx
    import openai

    body = {"error": {"message": "fake: token expired", "code": "token_expired"}}
    request = httpx.Request("POST", f"{_CODEX_URL}/responses")
    response = httpx.Response(401, request=request, json=body)
    return openai.AuthenticationError(f"Error code: 401 - {body}", response=response, body=body)


def test_the_sdks_token_expired_error_fails_over(tmp_path, monkeypatch):
    def _refresh(access, refresh):
        raise RuntimeError("refresh_token_reused")

    pool = _pool(tmp_path, monkeypatch, 3, refresh=_refresh)
    agent = _Agent(pool)
    first = agent.api_key
    err = _sdk_token_expired()
    classified = classify_api_error(err, provider=agent.provider, model=agent.model,
                                    base_url=agent.base_url, api_key=agent.api_key)
    again, _ = recover_after_classification(
        agent, err, classified, TurnRetryState(), status_code=err.status_code,
        error_context=agent._extract_api_error_context(err), messages=[], api_messages=[])
    assert again and agent.api_key != first


def test_recovery_without_an_attached_pool_names_the_session(tmp_path, monkeypatch, caplog):
    """No attached pool rules out every failover: that must be visible, with the session."""
    pool = _pool(tmp_path, monkeypatch, 3)
    agent = _Agent(pool)
    agent._credential_pool = None
    agent.session_id = "local-probe-session"
    err = _sdk_token_expired()
    classified = classify_api_error(err, provider=agent.provider, model=agent.model,
                                    base_url=agent.base_url, api_key=agent.api_key)

    again, _ = recover_after_classification(
        agent, err, classified, TurnRetryState(), status_code=err.status_code,
        error_context=agent._extract_api_error_context(err), messages=[], api_messages=[])

    assert not again
    assert "no openai-codex pool attached" in caplog.text and "local-probe-session" in caplog.text


def _rotate_on_disk(tmp_path, entry_id: str):
    """Another process refreshed *entry_id*: its single-use refresh token is spent, the new pair is on disk."""
    path = tmp_path / "hermes" / "auth.json"
    store = json.loads(path.read_text())
    row = next(r for r in store["credential_pool"]["openai-codex"] if r["id"] == entry_id)
    row.update(access_token="fake-peer-access", refresh_token="fake-peer-refresh")
    path.write_text(json.dumps(store))


def test_a_token_rotated_by_another_process_is_adopted_not_replayed(tmp_path, monkeypatch):
    """No refresh POST: the spent single-use token must never be sent again."""
    pool = _pool(tmp_path, monkeypatch, 3)  # any refresh POST fails the test
    agent = _Agent(pool)
    first, entry_id = agent.api_key, agent._credential_pool_entry_id
    _rotate_on_disk(tmp_path, entry_id)

    outcome, used = _run_turn(agent, _fails_for({first}, _token_expired))

    assert outcome == "ok:fake-peer-access" and used == [first, "fake-peer-access"]
    assert next(e for e in pool.entries() if e.id == entry_id).last_status not in {"exhausted", "dead"}


def test_a_refresh_lost_to_another_process_adopts_the_winners_token(tmp_path, monkeypatch):
    """The peer's rotation lands while this process's POST is in flight: the account is not dead."""
    from hermes_cli.auth import AuthError

    entry_id = []

    def _refresh(access, refresh):
        _rotate_on_disk(tmp_path, entry_id[0])
        raise AuthError("refresh token was already used", provider="openai-codex",
                        code="refresh_token_reused", relogin_required=True)

    pool = _pool(tmp_path, monkeypatch, 3, refresh=_refresh)
    agent = _Agent(pool)
    first = agent.api_key
    entry_id.append(agent._credential_pool_entry_id)

    outcome, _used = _run_turn(agent, _fails_for({first}, _token_expired))

    assert outcome == "ok:fake-peer-access"
    assert next(e for e in pool.entries() if e.id == entry_id[0]).last_status not in {"exhausted", "dead"}
