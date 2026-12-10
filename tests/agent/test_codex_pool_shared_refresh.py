"""Codex refresh tokens are single-use and one pool is shared by every profile through the global root.

A pair another profile rotated is adopted, never replayed, whichever path would have spent it.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import signal
import threading
import time
import traceback

import pytest

from tests.waiting import wait_until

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
            with (self.root / "posts").open("a") as log:  # seen across processes
                log.write(refresh + "\n")
            return self.refresh(access, refresh)
        monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _post)
        monkeypatch.setattr("hermes_cli.auth_codex.refresh_codex_oauth_pure", _post)

    def write(self, access, refresh, **extra):
        row = {"id": "acct-0", "label": "acct-0", "auth_type": "oauth", "priority": 0, "source": "manual:acct-0",
               "access_token": access, "refresh_token": refresh, **extra}
        (self.root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [row]}}))

    def posts(self):
        path = self.root / "posts"
        return path.read_text().split() if path.exists() else []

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


def _in_child(fn):
    """Run *fn* in a forked process (another profile's Hermes); returns its pid."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            fn()
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(code)
    return pid


def _reap(pid):
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def _held_until(go):
    def _post(access, refresh):
        wait_until(go.exists, what="the holder's release")
        return _rotated(access, refresh)
    return _post


@pytest.mark.platforms("linux")
def test_two_profiles_racing_send_the_refresh_token_once(shared):
    """b holds the row mid-POST; a waits for the row, then adopts b's pair without a POST of its own."""
    a, b = shared.pool("a"), shared.pool("b")
    go = shared.root / "go"
    shared.refresh = _held_until(go)
    pid = _in_child(lambda: shared.force("b", b))
    wait_until(shared.posts, what="b's refresh POST")
    threading.Timer(0.5, go.touch).start()

    adopted = shared.force("a", a)

    assert _reap(pid) == 0
    assert adopted.access_token == "fake-access-1"
    assert shared.posts() == ["fake-refresh-0"]
    assert shared.row().get("last_status") != "dead"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("probe", ["pool", "runtime"])
def test_a_quota_probe_and_a_worker_racing_send_the_refresh_token_once(shared, monkeypatch, probe):
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_codex
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda token, **kw: None)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", lambda token, **kw: None)
    expired = _expired_jwt()
    _benched(shared, expired, "fake-refresh-0")
    a, b = shared.pool("a"), shared.pool("b")
    go = shared.root / "go"
    shared.refresh = _held_until(go)

    def _probe():
        with shared.as_profile("b"):
            if probe == "pool":
                b.select()
            else:
                auth_codex._probe_codex_pool_entry_quota_restored(shared.row())
    pid = _in_child(_probe)
    wait_until(shared.posts, what="the probe's refresh POST")
    threading.Timer(0.5, go.touch).start()

    adopted = shared.force("a", a, key=expired)

    assert _reap(pid) == 0
    assert adopted.access_token == "fake-access-1"
    assert shared.posts() == ["fake-refresh-0"]


@pytest.mark.platforms("linux")
def test_a_holder_that_dies_releases_the_row(shared):
    from agent.credential_pool import codex_entry_refresh_lock
    held = shared.root / "held"

    def _hold():
        with shared.as_profile("b"), codex_entry_refresh_lock("acct-0"):
            held.touch()
            wait_until(lambda: False, timeout=120, what="the kill")
    pid = _in_child(_hold)
    wait_until(held.exists, what="the holder")
    with shared.as_profile("a"), pytest.raises(TimeoutError):
        with codex_entry_refresh_lock("acct-0", timeout_seconds=1.0):
            pass  # another profile cannot take a held row

    os.kill(pid, signal.SIGKILL)
    _reap(pid)

    with shared.as_profile("a"), codex_entry_refresh_lock("acct-0", timeout_seconds=1.0):
        pass


def _jwt(generation: int) -> str:
    """A live access token for one principal; *generation* tells the pairs apart."""
    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
    claims = {"exp": int(time.time()) + 3600, "sub": "fake-subject", "generation": generation,
              "https://api.openai.com/auth": {"chatgpt_account_id": "fake-account"}}
    return ".".join([part({"alg": "none"}), part(claims), "fake"])


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("source", ["device_code", "manual:device_code"])
def test_the_stored_login_and_its_pool_entry_racing_send_the_refresh_token_once(shared, source):
    """The pool entry carrying the login's grant refreshes mid-POST; the login waits for the row, then adopts."""
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    old, new = _jwt(0), _jwt(1)
    row = {"id": "acct-0", "label": "acct-0", "auth_type": "oauth", "priority": 0, "source": source,
           "access_token": old, "refresh_token": "fake-refresh-0", "last_refresh": "2020-01-01T00:00:00Z"}
    login = {"tokens": {"access_token": old, "refresh_token": "fake-refresh-0"}, "last_refresh": "2020-01-01T00:00:00Z",
             "auth_mode": "chatgpt"}
    (shared.root / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex", "providers": {"openai-codex": login},
        "credential_pool": {"openai-codex": [row]}}))
    b = shared.pool("b")
    go = shared.root / "go"

    def _post(access, refresh):
        wait_until(go.exists, what="the holder's release")
        return {"access_token": new, "refresh_token": "fake-refresh-1", "last_refresh": "2030-01-01T00:00:00Z"}
    shared.refresh = _post
    pid = _in_child(lambda: shared.force("b", b, key=old))
    wait_until(shared.posts, what="the pool entry's refresh POST")
    threading.Timer(0.5, go.touch).start()

    with shared.as_profile("a"):
        resolved = resolve_codex_runtime_credentials(force_refresh=True)

    assert _reap(pid) == 0
    assert resolved["api_key"] == new
    assert shared.posts() == ["fake-refresh-0"]
