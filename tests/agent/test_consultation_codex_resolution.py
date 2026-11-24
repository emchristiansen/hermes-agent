"""Offline Codex routing checks with credential and client effects replaced at their leaves."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def codex_boundary(monkeypatch):
    import agent.auxiliary_client as aux

    events = []
    entry = SimpleNamespace(provider="openai-codex", runtime_api_key="fixture-token",
                            runtime_base_url="https://pool.example.invalid/v1")

    class Pool:
        def has_credentials(self):
            events.append("has_credentials")
            return True

        def select(self):
            events.append("select")
            return entry

    def load(provider):
        assert provider == "openai-codex"
        events.append("load_pool")
        return Pool()

    def create(*, api_key, base_url, **kwargs):
        events.append(("create", api_key, base_url))
        return SimpleNamespace(api_key=api_key, base_url=base_url,
                               _custom_headers=kwargs.get("default_headers"))

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected singleton credential read")

    monkeypatch.setattr(aux, "load_pool", load)
    monkeypatch.setattr(aux, "_codex_base_url_override", lambda: "")
    monkeypatch.setattr(aux, "_read_codex_singleton_token", forbidden)
    monkeypatch.setattr(aux, "_codex_cloudflare_headers", lambda *args, **kwargs: {"fixture": "header"})
    monkeypatch.setattr(aux, "_create_openai_client", create)
    return aux, entry, events


def test_no_explicit_credential_route_preserves_selected_pair(codex_boundary, monkeypatch):
    from agent.agent_init import _routed_client_kwargs
    import hermes_cli.config as config

    aux, entry, events = codex_boundary
    monkeypatch.setattr(config, "load_config_readonly", lambda: {})
    agent = SimpleNamespace(provider="openai-codex", model="fixture-model")
    kwargs = _routed_client_kwargs(agent, {}, None)

    assert events == ["load_pool", "has_credentials", "select",
                      ("create", entry.runtime_api_key, entry.runtime_base_url)]
    assert kwargs["api_key"] == entry.runtime_api_key
    assert kwargs["base_url"] == entry.runtime_base_url
    assert kwargs["default_headers"] == {"fixture": "header"}
    assert agent.provider == "openai-codex"


def test_empty_selection_falls_back_only_to_singleton_authority(codex_boundary, monkeypatch):
    aux, entry, events = codex_boundary
    class EmptyPool:
        def has_credentials(self):
            return True
        def select(self):
            events.append("select_empty")
            return None
    monkeypatch.setattr(aux, "load_pool", lambda provider: EmptyPool())
    monkeypatch.setattr(aux, "_read_codex_singleton_token", lambda: "singleton-fixture")
    client, model = aux.resolve_provider_client("openai-codex", model="fixture-model", raw_codex=True)
    assert events == ["select_empty", ("create", "singleton-fixture", aux._CODEX_AUX_BASE_URL)]
    assert client.api_key == "singleton-fixture"
    assert model == "fixture-model"


def test_selection_error_without_singleton_never_constructs(codex_boundary, monkeypatch):
    aux, entry, events = codex_boundary
    class BrokenPool:
        def has_credentials(self):
            return True
        def select(self):
            raise RuntimeError("fixture selection failed")
    monkeypatch.setattr(aux, "load_pool", lambda provider: BrokenPool())
    monkeypatch.setattr(aux, "_read_codex_singleton_token", lambda: None)
    assert aux.resolve_provider_client("openai-codex", model="fixture-model", raw_codex=True) == (None, None)
    assert events == []
