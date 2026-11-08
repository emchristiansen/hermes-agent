"""The turn agent's Bot Chat gate recognizes a reset successor exactly where the real gateway restores
the canonical owner's route, for every profile shape it produces.

A real ``GatewayRunner`` creates and titles the Bot Chat, resets it and keys it through its own session
store, in each configuration production runs: the default profile launching the multiplexer
(``agent:main``, origin names no profile), a profile it serves (``agent:beta``, origin names ``beta``) and
a named profile launched alone (``agent:main``, origin names no profile). Only the default profile runs
the multiplexer (``gateway/run_bootstrap._launch_home_may_multiplex``), so a named launch profile is never
keyed in its own namespace. Production's ``owned_receipt`` and ``_checked_entry``, with the runner's real
key reader, are the oracle for the receipt's entry and the route's entry.
"""
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import json

import pytest
import pytest_asyncio

from tests.agent.test_bot_chat_reset_successor_refresh import (
    ABSENT, _receipt, _rename_route, _rewrite_entries, _routing, _with_origin)
from tests.gateway.test_bot_delivery_reset_target import _bot_chat_gate
from tests.gateway.test_local_producer_admission import _Gateway


class _Profiles(_Gateway):
    """``_Gateway`` over chosen homes, the first the launch profile, with multiplexing on or off."""

    def __init__(self, tmp_path, monkeypatch, names, multiplex):
        super().__init__(tmp_path, monkeypatch)
        root = tmp_path / '.hermes'
        self.homes = tuple((name, root if name == 'default' else root / 'profiles' / name) for name in names)
        # The process home is the launch profile's, as ``hermes -p <name> gateway run`` sets it.
        monkeypatch.setenv('HERMES_HOME', str(self.homes[0][1]))
        self.multiplex = multiplex
        for name, home in self.homes:
            home.mkdir(parents=True, exist_ok=True, mode=0o700)
            (home / 'config.yaml').write_text(json.dumps({'model': {
                'default': f'{name}-model', 'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1',
                'api_key': 'loopback-only'}}))

    async def start(self):
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from gateway.run_runtime import initialize_gateway_runtime
        from gateway.runtime_ownership import process_ownership
        config = GatewayConfig()
        config.multiplex_profiles = self.multiplex
        config._runtime_profile_homes = self.homes
        self.runner = GatewayRunner(config)
        process_ownership.reserve([home for _, home in self.homes])
        await initialize_gateway_runtime(self.runner)
        self.authorities = {name: self.runner.session_authorities.for_home(home) for name, home in self.homes}


# (homes, the first launching; multiplexing; the profile whose Bot Chat is checked; its route prefix and
# the profile its origin states, as the real producer writes them)
SHAPES = {
    'default-launch': (('default', 'beta'), True, 'default', 'agent:main:', None),
    'served': (('default', 'beta'), True, 'beta', 'agent:beta:', 'beta'),
    'named-launch-alone': (('alpha',), False, 'alpha', 'agent:main:', None),
}


@pytest_asyncio.fixture(params=list(SHAPES))
async def canonical(request, tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import SessionRef
    from gateway.session_local_title import title_new_session
    from gateway.session_mutations import mutate_session
    names, multiplex, name, prefix, stated = SHAPES[request.param]
    gateway = _Profiles(tmp_path, monkeypatch, names, multiplex)
    await gateway.start()
    try:
        authority = gateway.authorities[name]
        connection = gateway.connect(authority)
        # The client names its model, as Desktop does: a standalone named launch resolves no default
        # model from this fixture's config, and the policy refuses a session without one.
        staged = gateway.create(authority, connection, 'bot', 'gui', model=f'{name}-model')
        title_new_session(authority, staged, 'Bot Chat')
        root = staged.session_id
        row = authority.db.get_session(root)
        actor = replace(connection.actor, capabilities=connection.actor.capabilities | {'session:control'})
        with owner_scope(authority):
            reset = await mutate_session(authority, actor, SessionRef(authority.profile_id, root), dict(
                session_id=root, request_id='reset', expected_revision=row['runtime_revision'],
                expected_generation=row['runtime_generation'], operation='reset', payload={}))
        child = reset['target_session_id']
        assert child != root and authority.db.get_session_title(child) is None
        receipt = _receipt(authority.db, root)
        assert receipt['route'].startswith(prefix)
        assert receipt['entry']['origin'].get('profile') == stated == _routing(authority.db, root)['origin'].get('profile')
        yield authority, root, child, name
    finally:
        await gateway.stop()


def _restores(authority, root):
    """Whether production restores the owner's receipt entry and its route's current entry."""
    from gateway.session_local_recovery import _checked_entry, owned_receipt
    try:
        receipt, source, route, _entry = owned_receipt(authority, root)
        _checked_entry(authority, dict(receipt, entry=_routing(authority.db, root)), source, route)
    except ValueError:
        return False
    return True


@contextmanager
def _entries(db, root, receipt_edit, routed_edit):
    """The receipt's entry and the route's entry rewritten, then put back exactly."""
    receipt, routed = _receipt(db, root)['entry'], _routing(db, root)
    _rewrite_entries(db, root, receipt_entry=receipt_edit, routed_entry=routed_edit)
    try:
        yield
    finally:
        _rewrite_entries(db, root, receipt_entry=lambda _entry: receipt, routed_entry=lambda _entry: routed)


@pytest.mark.asyncio
async def test_the_gate_recognizes_the_successor_exactly_where_production_restores_its_route(canonical):
    authority, root, child, name = canonical
    db = authority.db
    assert _restores(authority, root) and _bot_chat_gate(db, child)
    served = authority.runner.session_authorities.profile_name(authority)
    stateable = (ABSENT, served) if served else (ABSENT, None, '')
    for stated in product((ABSENT, None, '', name, 'other', 'default'), repeat=2):
        with _entries(db, root, *(_with_origin(profile=value) for value in stated)):
            assert _restores(authority, root) is all(value in stateable for value in stated), stated
            assert _bot_chat_gate(db, child) is _restores(authority, root), stated
    assert _restores(authority, root) and _bot_chat_gate(db, child)


MALFORMED = [dict(chat_type='group'), dict(thread_id='foreign-thread'), dict(platform='telegram'),
             dict(user_name='intruder'), dict(chat_id='local-elsewhere'), dict(user_id='intruder')]


@pytest.mark.asyncio
async def test_any_other_origin_field_closes_the_gate_where_production_refuses_the_route(canonical):
    authority, root, child, _name = canonical
    db = authority.db
    for fields, entry in product(MALFORMED, ('receipt', 'routed')):
        edit = _with_origin(**fields)
        with _entries(db, root, edit if entry == 'receipt' else None, edit if entry == 'routed' else None):
            assert not _restores(authority, root), (fields, entry)
            assert not _bot_chat_gate(db, child), (fields, entry)
    assert _bot_chat_gate(db, child)


@pytest.mark.asyncio
async def test_a_self_consistent_route_in_another_namespace_closes_the_gate(canonical):
    """Receipt, both entries, the routing row and the segment agree on a key the real session store never
    gives this owner; production refuses it before comparing entries, and so does the gate."""
    authority, root, child, _name = canonical
    db = authority.db
    original = _receipt(db, root)['route']
    for namespace in ('agent:main~', 'agent:other'):
        _rename_route(db, root, f'{namespace}:local:dm:{root}')
        assert not _restores(authority, root), namespace
        assert not _bot_chat_gate(db, child), namespace
        _rename_route(db, root, original)
    assert _restores(authority, root) and _bot_chat_gate(db, child)
