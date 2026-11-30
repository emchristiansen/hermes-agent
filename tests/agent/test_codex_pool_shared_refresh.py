"""Codex refresh tokens are single-use and one pool is shared by every profile through the global root.

A pair another profile rotated is adopted, never replayed, whichever path would have spent it.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import time

import pytest

_PAIR = ("fake-access-0", "fake-refresh-0")


def _expired_jwt() -> str:
    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
    return ".".join([part({"alg": "none"}), part({"exp": int(time.time()) - 60}), "fake"])


class _Shared:
    """Two profiles (a, b) borrowing one root pool; ``refresh`` answers the token POST."""

    def __init__(self, tmp_path, monkeypatch):
        import hermes_cli.auth as auth_mod
        self.root, self.posted, self.refresh = tmp_path / ".hermes", [], None
        for name in ("a", "b"):
            home = self.root / "profiles" / name
            home.mkdir(parents=True)
            (home / "config.yaml").write_text("{}\n")
        (self.root / "config.yaml").write_text("{}\n")
        self.write(*_PAIR)
        monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
        monkeypatch.setenv("HERMES_HOME", str(self.root / "profiles" / "a"))

        def _post(access, refresh, **kwargs):
            self.posted.append(refresh)
            return self.refresh(access, refresh)
        monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _post)
        monkeypatch.setattr("hermes_cli.auth_codex.refresh_codex_oauth_pure", _post)

    def write(self, access, refresh, **extra):
        row = {"id": "acct-0", "label": "acct-0", "auth_type": "oauth", "priority": 0, "source": "manual:acct-0",
               "access_token": access, "refresh_token": refresh, **extra}
        (self.root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [row]}}))

    def row(self):
        return json.loads((self.root / "auth.json").read_text())["credential_pool"]["openai-codex"][0]

    @contextlib.contextmanager
    def as_profile(self, name):
        before = os.environ["HERMES_HOME"]
        os.environ["HERMES_HOME"] = str(self.root / "profiles" / name)
        try:
            yield
        finally:
            os.environ["HERMES_HOME"] = before

    def pool(self, name):
        from agent.credential_pool import load_pool
        with self.as_profile(name):
            return load_pool("openai-codex")

    def force(self, name, pool, key=_PAIR[0]):
        with self.as_profile(name):
            return pool.try_refresh_matching(api_key_hint=key, credential_id="acct-0")


def _rotated(access, refresh):
    return {"access_token": "fake-access-1", "refresh_token": "fake-refresh-1", "last_refresh": "2030-01-01T00:00:00Z"}


def _reused():
    from hermes_cli.auth import AuthError
    return AuthError("fake: refresh token already used", provider="openai-codex",
                     code="refresh_token_reused", relogin_required=True)


@pytest.fixture
def shared(tmp_path, monkeypatch):
    return _Shared(tmp_path, monkeypatch)


def test_second_profile_adopts_the_first_ones_rotation_without_a_post(shared):
    a, b = shared.pool("a"), shared.pool("b")
    shared.refresh = _rotated
    assert shared.force("a", a).access_token == "fake-access-1"

    adopted = shared.force("b", b)

    assert adopted.access_token == "fake-access-1"
    assert shared.posted == ["fake-refresh-0"]  # the spent token was sent once, by its one spender


def test_loser_of_a_refresh_race_adopts_the_winners_token(shared):
    """Both read the pair before either rotated it; the winner's write lands before the loser's refusal."""
    a, b = shared.pool("a"), shared.pool("b")

    def _post(access, refresh):
        if len(shared.posted) == 1:  # b's request is in flight: a wins the rotation meanwhile
            assert shared.force("a", a).access_token == "fake-access-1"
            raise _reused()
        return _rotated(access, refresh)
    shared.refresh = _post

    adopted = shared.force("b", b)

    assert adopted.access_token == "fake-access-1"
    assert b.entries()[0].last_status != "dead" and shared.row().get("last_status") != "dead"
    assert shared.row()["refresh_token"] == "fake-refresh-1"


def test_loser_refused_before_the_winners_write_takes_the_entry_back(shared):
    """Nothing to adopt yet when the refusal arrives; the winner's write must still revive the entry here."""
    a, b = shared.pool("a"), shared.pool("b")

    def _post(access, refresh):
        if len(shared.posted) == 1:  # a won upstream, its write has not landed: b is refused now
            assert shared.force("b", b) is None
            return _rotated(access, refresh)
        raise _reused()
    shared.refresh = _post

    assert shared.force("a", a).access_token == "fake-access-1"
    assert shared.row().get("last_status") == "ok" and shared.row()["refresh_token"] == "fake-refresh-1"
    with shared.as_profile("b"):
        revived = b.select()
    assert revived is not None and revived.access_token == "fake-access-1"


def test_rotation_that_never_reached_disk_is_not_replaced_by_the_spent_pair(shared):
    shared.write(*_PAIR, last_refresh="2020-01-01T00:00:00Z")
    b = shared.pool("b")
    entry = b.entries()[0]
    b._replace_entry(entry, type(entry).from_dict("openai-codex", {
        **entry.to_dict(), "access_token": "fake-access-1", "refresh_token": "fake-refresh-1",
        "last_refresh": "2030-01-01T00:00:00Z"}))
    shared.refresh = lambda access, refresh: {"access_token": "fake-access-2", "refresh_token": "fake-refresh-2"}

    assert shared.force("b", b, key="fake-access-1").access_token == "fake-access-2"
    assert shared.posted == ["fake-refresh-1"]


def _benched(shared, access, refresh):
    shared.write(access, refresh, last_status="exhausted", last_status_at=time.time(), last_error_code=429,
                 last_error_reason="usage_limit_reached", last_error_reset_at=time.time() + 7200)


def test_quota_probe_never_spends_a_token_another_profile_spent(shared, monkeypatch):
    import hermes_cli.auth as auth_mod
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda token, **kw: None)
    _benched(shared, _expired_jwt(), "fake-refresh-0")
    b = shared.pool("b")
    _benched(shared, "fake-access-1", "fake-refresh-1")

    with shared.as_profile("b"):
        b.select()

    assert shared.posted == []


def test_quota_probe_saves_its_rotation_where_the_row_lives(shared, monkeypatch):
    from hermes_cli import auth_codex
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", lambda token, **kw: None)
    _benched(shared, _expired_jwt(), "fake-refresh-0")
    shared.refresh = _rotated

    with shared.as_profile("b"):
        auth_codex._probe_codex_pool_entry_quota_restored(shared.row())

    assert shared.row()["refresh_token"] == "fake-refresh-1"
