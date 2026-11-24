"""Offline constructor custody checks using the real Codex routing path."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def boundaries(monkeypatch):
    import agent.auxiliary_client as aux
    import agent.agent_init as init
    import agent.agent_runtime_helpers as helpers
    import agent.process_bootstrap as bootstrap
    import agent.served_model as served
    import hermes_cli.config as config
    import providers
    from run_agent import AIAgent

    events = []
    class Client:
        def __init__(self, name, api_key, base_url, headers=None):
            self.name = name
            self.api_key = api_key
            self.base_url = base_url
            self._custom_headers = headers or {}
            self.closed = False
        def close(self):
            self.closed = True
            events.append(("close", self.name))

    clients = []
    class Pool:
        def has_credentials(self):
            return True
        def select(self):
            events.append("select")
            return SimpleNamespace(provider="openai-codex", runtime_api_key="fixture-token",
                                   runtime_base_url="https://pool.example.invalid/v1")

    def temporary(*, api_key, base_url, **kwargs):
        client = Client("resolver", api_key, base_url, kwargs.get("default_headers"))
        clients.append(client)
        events.append(("create", "resolver"))
        return client

    def primary(**kwargs):
        client = Client("primary", kwargs["api_key"], kwargs["base_url"], kwargs.get("default_headers"))
        clients.append(client)
        events.append(("create", "primary"))
        return client

    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden side effect")

    monkeypatch.setattr(aux, "load_pool", lambda provider: Pool())
    monkeypatch.setattr(aux, "_read_codex_singleton_token", forbidden)
    monkeypatch.setattr(aux, "_codex_base_url_override", lambda: "")
    monkeypatch.setattr(aux, "_codex_cloudflare_headers", lambda *a, **k: {"fixture": "header"})
    monkeypatch.setattr(aux, "_create_openai_client", temporary)
    monkeypatch.setattr(config, "load_config_readonly", lambda: {})
    monkeypatch.setattr(providers, "get_provider_profile", lambda *a, **k: None)
    monkeypatch.setattr(helpers, "_provider_supplied_client", lambda *a, **k: None)
    monkeypatch.setattr(bootstrap, "OpenAI", primary)
    monkeypatch.setattr(AIAgent, "_build_keepalive_http_client", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(AIAgent, "_force_close_tcp_sockets", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(served, "install_served_model_capture", lambda *a, **k: None)
    monkeypatch.setattr(init, "_load_tools", forbidden)
    monkeypatch.setattr(init, "_select_context_engine", forbidden)
    monkeypatch.setattr(AIAgent, "_get_transport", forbidden)
    return events, clients


def test_resolver_client_closed_before_primary_and_primary_closed_by_agent(boundaries):
    from run_agent import AIAgent
    events, clients = boundaries
    agent = AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                    session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    try:
        assert events == ["select", ("create", "resolver"), ("close", "resolver"), ("create", "primary")]
        assert agent.api_key == "fixture-token"
        assert agent.base_url == "https://pool.example.invalid/v1"
        assert agent.provider == "openai-codex"
        assert not clients[1].closed
    finally:
        agent.close()
    assert clients[1].closed


@pytest.mark.parametrize("error", [RuntimeError("read failure"), KeyboardInterrupt()])
def test_extraction_failure_or_cancellation_closes_temporary_client(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.agent_init as init
    events, clients = boundaries
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(init, "_client_kwargs_from_routed", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver")]
    assert clients[0].closed


@pytest.mark.parametrize("error", [RuntimeError("late failure"), KeyboardInterrupt()])
def test_late_initialization_failure_closes_primary(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.agent_init as init
    events, clients = boundaries
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(init, "_init_fallback_chain", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"),
                      ("create", "primary"), ("close", "primary")]
    assert clients[1].closed


def test_resolver_close_failure_prevents_primary_creation(boundaries, monkeypatch):
    from run_agent import AIAgent
    import agent.auxiliary_client as aux
    events, clients = boundaries
    original = aux._create_openai_client
    def create(**kwargs):
        client = original(**kwargs)
        def fail_close():
            events.append(("close failed", "resolver"))
            raise RuntimeError("fixture close failure")
        client.close = fail_close
        return client
    monkeypatch.setattr(aux, "_create_openai_client", create)
    with pytest.raises(RuntimeError, match="fixture close failure"):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close failed", "resolver")]
    assert len(clients) == 1


@pytest.mark.parametrize("error", [RuntimeError("capture failed"), KeyboardInterrupt()])
def test_failure_after_primary_allocation_closes_client(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.served_model as served
    events, clients = boundaries
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(served, "install_served_model_capture", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"),
                      ("create", "primary"), ("close", "primary")]
    assert clients[1].closed


@pytest.mark.parametrize("error", [RuntimeError("sdk failed"), KeyboardInterrupt()])
def test_keepalive_closed_when_sdk_construction_fails(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.process_bootstrap as bootstrap
    events, clients = boundaries
    class Transport:
        def close(self):
            events.append("close keepalive")
    monkeypatch.setattr(AIAgent, "_build_keepalive_http_client", staticmethod(lambda *a, **k: Transport()))
    def fail(**kwargs):
        events.append("sdk failure")
        raise error
    monkeypatch.setattr(bootstrap, "OpenAI", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"), "sdk failure", "close keepalive"]


@pytest.mark.parametrize("error", [RuntimeError("headers failed"), KeyboardInterrupt()])
def test_keepalive_closed_when_header_setup_fails(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.codex_headers as headers
    events, clients = boundaries
    class Transport:
        def close(self):
            events.append("close keepalive")
    monkeypatch.setattr(AIAgent, "_build_keepalive_http_client", staticmethod(lambda *a, **k: Transport()))
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(headers, "apply_required_codex_headers", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"), "close keepalive"]


@pytest.mark.parametrize("late_failure", [False, True])
def test_returned_profile_client_is_owned_by_agent(boundaries, monkeypatch, late_failure):
    from run_agent import AIAgent
    import agent.agent_init as init
    import agent.agent_runtime_helpers as helpers
    events, clients = boundaries
    class ProviderClient:
        def close(self):
            events.append("close profile")
    supplied = ProviderClient()
    monkeypatch.setattr(helpers, "_provider_supplied_client", lambda *args, **kwargs: supplied)
    if late_failure:
        def fail(*args, **kwargs):
            raise RuntimeError("fixture late failure")
        monkeypatch.setattr(init, "_init_fallback_chain", fail)
        with pytest.raises(RuntimeError, match="fixture late failure"):
            AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                    session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    else:
        agent = AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                        session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
        assert agent.client is supplied
        agent.close()
    assert events == ["select", ("create", "resolver"), ("close", "resolver"), "close profile"]


@pytest.mark.parametrize("error", [RuntimeError("profile failed"), KeyboardInterrupt()])
def test_profile_callback_failure_disposition(monkeypatch, error):
    from agent.agent_runtime_helpers import _provider_supplied_client
    import providers
    events = []
    class Profile:
        name = "fixture"
        def create_client(self, **kwargs):
            events.append("callback")
            raise error
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: Profile())
    agent = SimpleNamespace(provider="fixture")
    if isinstance(error, Exception):
        assert _provider_supplied_client(agent, {}) is None
    else:
        with pytest.raises(KeyboardInterrupt):
            _provider_supplied_client(agent, {})
    assert events == ["callback"]


@pytest.mark.parametrize("error", [RuntimeError("log context failed"), KeyboardInterrupt()])
def test_profile_client_closed_if_log_context_fails(boundaries, monkeypatch, error):
    from run_agent import AIAgent
    import agent.agent_runtime_helpers as helpers
    events, clients = boundaries
    class ProviderClient:
        def close(self):
            events.append("close profile")
    monkeypatch.setattr(helpers, "_provider_supplied_client", lambda *args, **kwargs: ProviderClient())
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(AIAgent, "_client_log_context", fail)
    with pytest.raises(type(error)):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"), "close profile"]


def test_extraction_cancellation_survives_resolver_close_failure(boundaries, monkeypatch, caplog):
    from run_agent import AIAgent
    import agent.agent_init as init
    import agent.auxiliary_client as aux
    events, clients = boundaries
    original = aux._create_openai_client
    def create(**kwargs):
        client = original(**kwargs)
        def fail_close():
            events.append("close failed")
            raise RuntimeError("fixture close failure")
        client.close = fail_close
        return client
    def cancel(*args, **kwargs):
        raise KeyboardInterrupt("fixture cancellation")
    monkeypatch.setattr(aux, "_create_openai_client", create)
    monkeypatch.setattr(init, "_client_kwargs_from_routed", cancel)
    with pytest.raises(KeyboardInterrupt, match="fixture cancellation"):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), "close failed"]
    assert "Failed to close consultation resolver client" in caplog.text


def test_primary_failure_occurs_after_temporary_closed(boundaries, monkeypatch):
    from run_agent import AIAgent
    import agent.process_bootstrap as bootstrap
    events, clients = boundaries
    def fail(**kwargs):
        events.append(("create", "primary failed"))
        raise RuntimeError("fixture primary failure")
    monkeypatch.setattr(bootstrap, "OpenAI", fail)
    with pytest.raises(RuntimeError, match="fixture primary failure"):
        AIAgent(model="fixture-model", provider="openai-codex", api_mode="codex_responses",
                session_id="consultation:fixture", quiet_mode=True, terminal_consultation_only=True)
    assert events == ["select", ("create", "resolver"), ("close", "resolver"), ("create", "primary failed")]
    assert clients[0].closed
