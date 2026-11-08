"""A canonical Bot Chat's reset successor adopts the current role once, through the real restore path.

A local reset leaves the "Bot Chat" title on the logical owner and moves the transcript to a child the
auto-titler later names. Every Bot Chat gate read only the child's own title, so the child's prompt was
built without the protocol section or capability epoch and never refreshed again. The successor is
recognized only when the owner's receipt validates a lineage ending at it, the owner's route targets it,
and the receipt entry, route entry and row all carry the owner's route, chat, principal and profile.
Real SessionDB, runtime receipts, reset mutation and prompt builder; only the host environment probe is
stubbed.
"""

import json
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

import hermes_state_runtime as rt
from agent.conversation_loop import _restore_or_build_system_prompt
from agent.system_prompt import build_system_prompt
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_state import SessionDB
from hermes_state_local import POLICY_PREFIX
from tools import bot_mode_probe
from tools.bot_mode_dm import message_agent_authorized
from tools.bot_mode_probe import stored_prompt_capability_stale

ROLE_V1 = "# Heartbeat role\n\nRole edition one: check liveness.\n"
ROLE_V2 = "# Heartbeat role\n\nRole edition two: check liveness and owed callbacks.\n"
HOME_V1 = '<workstation_guidance source="~/.codex/AGENTS.md">\nHome edition one.\n</workstation_guidance>'
HOME_V2 = '<workstation_guidance source="~/.codex/AGENTS.md">\nHome edition two.\n</workstation_guidance>'
AUTO_TITLE = "Review heartbeat changes and blocked cards"


def is_bot_chat_session(agent):
    from tools.bot_mode_probe import is_bot_chat_session as gate  # imported late: the red run predates it
    return gate(agent)


def _local(db, epoch, cwd, request, served=None):
    """A local conversation committed through the real receipt path (tests/hermes_state/test_target_advance_fence),
    keyed as ``local_source`` and the session store key it: the launch profile's source carries no profile
    (``agent:main``); a served secondary's names it and is namespaced (``agent:<name>``)."""
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource, build_session_key
    from gateway.session_lifecycle import _now
    from gateway.session_local_recovery import local_identity
    from gateway.session_policy import build_policy
    from hermes_state_local import commit_local_session
    sid = local_identity('profile', 'human', request)
    source = SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id='human', chat_type='dm', profile=served)
    now = _now()
    entry = SessionEntry(build_session_key(source, profile=served), sid, now, now, origin=source,
                         platform=Platform.LOCAL)
    policy = build_policy({'source': 'cli', 'cwd': str(cwd), 'model': 'm', 'toolsets': []},
                          {'platform_toolsets': {'cli': []}}, private_secrets={})
    commit_local_session(db, epoch=epoch, receipt={
        'profile_id': 'profile', 'principal_id': 'human', 'request_id': request, 'session_id': sid,
        'route': entry.session_key, 'entry': entry.to_dict(), 'policy': asdict(policy)})
    return sid


def _legacy(db, epoch, cwd, label):
    """An old unrouted titled TUI row adopted through the real legacy receipt path, its profile label as
    an older build left it (``validate_legacy_row`` accepts NULL, '' and this store's own name)."""
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource, build_session_key
    from gateway.session_lifecycle import _now
    from gateway.session_policy import build_policy
    from hermes_state_local import commit_local_session
    sid = 'legacy-bot-chat'
    db.create_session(sid, 'tui')
    db.set_session_title(sid, 'Bot Chat')
    db._execute_write(lambda c: c.execute('UPDATE sessions SET profile_name=? WHERE id=?', (label, sid)))
    source = SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id='human', chat_type='dm')
    route = build_session_key(source)
    now = _now()
    entry = SessionEntry(route, sid, now, now, origin=source, platform=Platform.LOCAL)
    policy = build_policy({'source': 'tui', 'cwd': str(cwd), 'model': 'm', 'toolsets': []},
                          {'platform_toolsets': {'tui': []}}, private_secrets={})
    commit_local_session(db, epoch=epoch, receipt={
        'profile_id': 'profile', 'principal_id': 'human', 'request_id': 'adopt', 'session_id': sid,
        'legacy_session_id': sid, 'route': route, 'entry': entry.to_dict(), 'policy': asdict(policy)})
    return sid


def _reset(db, epoch, sid):
    session = db.get_session(sid)
    return rt.mutate_runtime_session(
        db, epoch=epoch, principal_id='human', session_id=sid,
        request_id='reset-' + str(session['runtime_revision']), operation='reset',
        expected_revision=session['runtime_revision'], expected_generation=session['runtime_generation'],
        payload={})['target_session_id']


def _canonical(db, sid):
    """Title the creation row the way Bot Mode does: hidden, exact title."""
    db.set_session_title(sid, 'Bot Chat')
    db._execute_write(lambda c: c.execute('UPDATE sessions SET hidden=1 WHERE id=?', (sid,)))


def _receipt(db, sid):
    with db._read_ctx() as conn:
        return json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + sid,)).fetchone()[0])


def _routing(db, sid):
    route = _receipt(db, sid)['route']
    with db._read_ctx() as conn:
        return json.loads(conn.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=?",
                                       (route,)).fetchone()[0])


class Profile:
    """A Bot-Mode-managed profile home with a SOUL whose role precedes its home guidance block."""

    def __init__(self, tmp_path, monkeypatch, name='heartbeat'):
        self.root = tmp_path / '.hermes'
        self.home = self.root / 'profiles' / name
        self.home.mkdir(parents=True)
        (self.home / 'profile.yaml').write_text(f'ui_meta:\n  hermes-bots:\n    title: {name}\n', encoding='utf-8')
        (self.home / 'config.yaml').write_text('context_file_max_chars: 20000\n', encoding='utf-8')
        self.soul(ROLE_V1, HOME_V1)
        self.db = SessionDB(db_path=self.home / 'state.db')
        self.epoch = rt.begin_runtime_epoch(self.db, instance_id='owner')
        self.builds = []

    def soul(self, role, home):
        (self.home / 'SOUL.md').write_text(f'{role}\n{home}', encoding='utf-8')

    def agent(self, sid, *, hint=None, db=None):
        agent = SimpleNamespace(
            session_id=sid, _session_db=db or self.db, _owns_session_db=True,
            _session_title_hint=hint, load_soul_identity=True,
            skip_context_files=True, valid_tool_names=[], tools=[],
            enabled_toolsets=None, disabled_toolsets=None, _environment_probe=False,
            _memory_store=None, _memory_manager=None, model='fixture-model',
            provider='openai', platform='cli', pass_session_id=True,
            _use_prompt_caching=False, _cached_system_prompt=None,
            _emit_diagnostic_status=lambda *_: None,
        )

        def build(system_message):
            self.builds.append(sid)
            return build_system_prompt(agent, system_message)

        agent._build_system_prompt = build
        return agent

    def legacy_prompt(self, sid):
        """The prompt an earlier turn persisted without recognizing the Bot Chat: no section, no epoch."""
        _restore_or_build_system_prompt(self.agent(sid, hint='Scratch'), None, [])
        stored = self.db.get_session(sid)['system_prompt']
        assert 'Capability epoch' not in stored and ROLE_V1.strip() in stored and HOME_V1 in stored
        # The turn that built it left history, so later turns take the restore path, not a first build.
        self.db.append_message(sid, 'user', 'Keep the existing conversation.')
        self.db.append_message(sid, 'assistant', 'The existing history stays.')
        return stored

    def turn(self, sid, *, db=None):
        agent = self.agent(sid, db=db)
        _restore_or_build_system_prompt(agent, None, (db or self.db).get_messages(sid))
        return agent


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr('pathlib.Path.home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / '.hermes'))
    monkeypatch.setattr('agent.prompt_builder.build_environment_hints', lambda: '')
    bot_mode_probe._reset_cache_for_tests()
    made = Profile(tmp_path, monkeypatch)
    token = set_hermes_home_override(str(made.home))
    try:
        yield made
    finally:
        made.db.close()
        reset_hermes_home_override(token)
        bot_mode_probe._reset_cache_for_tests()


def _snapshot(db, sid):
    row = db.get_session(sid)
    return {key: row[key] for key in ('id', 'title', 'title_source', 'hidden', 'source', 'model', 'user_id',
                                      'session_key', 'chat_id', 'profile_name', 'parent_session_id',
                                      'started_at', 'ended_at', 'end_reason', 'message_count', 'tool_names')}


@pytest.mark.parametrize('served', [None, 'heartbeat'], ids=['launch', 'served'])
def test_reset_successor_refreshes_once_to_the_current_role_and_keeps_its_frozen_home(profile, tmp_path, served):
    db = profile.db
    root = _local(db, profile.epoch, tmp_path, 'bot', served)
    _canonical(db, root)
    child = _reset(db, profile.epoch, root)
    stored = profile.legacy_prompt(child)
    db.set_auto_title(child, AUTO_TITLE, source='llm')
    history = deepcopy(db.get_messages(child))
    child_before, root_before = _snapshot(db, child), _snapshot(db, root)
    receipt_before, routing_before = _receipt(db, root), _routing(db, root)
    assert routing_before['session_id'] == child and receipt_before['lineage'] == [root, child]

    profile.soul(ROLE_V2, HOME_V2)
    builds = len(profile.builds)
    agent = profile.turn(child)
    refreshed = db.get_session(child)['system_prompt']
    assert len(profile.builds) == builds + 1
    assert refreshed == agent._cached_system_prompt != stored
    assert refreshed.startswith(ROLE_V2.strip())
    assert ROLE_V1.strip() not in refreshed and 'truncated' not in refreshed  # the configured cap still holds it whole
    # The resumed session's home guidance edition stays frozen; only the role ahead of it is current.
    assert refreshed.count('<workstation_guidance') == 1 and HOME_V1 in refreshed and HOME_V2 not in refreshed
    assert '## Messaging other agents' in refreshed and 'You are `@heartbeat`' in refreshed
    assert not stored_prompt_capability_stale(refreshed, profile.home)
    assert message_agent_authorized(agent)

    # The next turns reuse the persisted bytes: the refresh happened exactly once.
    for _ in range(2):
        again = profile.turn(child)
        assert again._cached_system_prompt == refreshed
    assert len(profile.builds) == builds + 1
    assert db.get_session(child)['system_prompt'] == refreshed

    # Identity, title, canonical root, routing and history are untouched.
    assert _snapshot(db, child) == child_before and _snapshot(db, root) == root_before
    assert db.get_session(child)['title'] == AUTO_TITLE and db.get_session(root)['title'] == 'Bot Chat'
    assert _receipt(db, root) == receipt_before and _routing(db, root) == routing_before
    assert db.get_messages(child) == history


@pytest.mark.parametrize('label', [None, '', 'heartbeat'], ids=['null', 'empty', 'own'])
def test_an_adopted_legacy_root_reset_successor_refreshes_once(profile, tmp_path, label):
    """An older build left the canonical row's profile label NULL or empty; the reset child is labelled
    with this store's own name. Both belong to this store, so the successor qualifies."""
    db = profile.db
    root = _legacy(db, profile.epoch, tmp_path, label)
    child = _reset(db, profile.epoch, root)
    assert db.get_session(child)['profile_name'] == 'heartbeat'
    assert db.get_session(root)['profile_name'] == label
    stored = profile.legacy_prompt(child)
    db.set_auto_title(child, AUTO_TITLE, source='llm')
    history = deepcopy(db.get_messages(child))
    child_before, root_before = _snapshot(db, child), _snapshot(db, root)

    profile.soul(ROLE_V2, HOME_V2)
    builds = len(profile.builds)
    agent = profile.turn(child)
    refreshed = db.get_session(child)['system_prompt']
    assert len(profile.builds) == builds + 1
    assert refreshed == agent._cached_system_prompt != stored
    assert refreshed.startswith(ROLE_V2.strip()) and HOME_V1 in refreshed and HOME_V2 not in refreshed
    assert '## Messaging other agents' in refreshed and message_agent_authorized(agent)
    assert profile.turn(child)._cached_system_prompt == refreshed
    assert len(profile.builds) == builds + 1
    assert _snapshot(db, child) == child_before and _snapshot(db, root) == root_before
    assert db.get_messages(child) == history


def test_the_titled_root_keeps_its_own_title_gate(profile, tmp_path):
    db = profile.db
    root = _local(db, profile.epoch, tmp_path, 'bot')
    _canonical(db, root)
    assert is_bot_chat_session(profile.agent(root))


def test_a_later_reset_successor_is_recognized_and_the_superseded_one_is_not(profile, tmp_path):
    db = profile.db
    root = _local(db, profile.epoch, tmp_path, 'bot')
    _canonical(db, root)
    first = _reset(db, profile.epoch, root)
    stale = profile.legacy_prompt(first)
    second = _reset(db, profile.epoch, root)
    profile.legacy_prompt(second)
    profile.soul(ROLE_V2, HOME_V2)
    assert is_bot_chat_session(profile.agent(second))
    assert not is_bot_chat_session(profile.agent(first))
    builds = len(profile.builds)
    assert profile.turn(first)._cached_system_prompt == stale
    assert len(profile.builds) == builds


def _ordinary_auto_titled(profile, tmp_path):
    """A non-Bot-Chat local conversation with an auto title, while the profile does have a Bot Chat."""
    _canonical(profile.db, _local(profile.db, profile.epoch, tmp_path, 'bot'))
    sid = _local(profile.db, profile.epoch, tmp_path, 'scratch')
    profile.db.set_auto_title(sid, AUTO_TITLE, source='llm')
    return sid


def _reset_of_another_root(profile, tmp_path):
    """The routed successor of an ordinary local conversation; the title belongs to a different root."""
    _canonical(profile.db, _local(profile.db, profile.epoch, tmp_path, 'bot'))
    return _reset(profile.db, profile.epoch, _local(profile.db, profile.epoch, tmp_path, 'scratch'))


def _unrelated_descendant(profile, tmp_path):
    """A row that copies the canonical owner's chat, route and principal but is outside its receipt lineage."""
    root = _local(profile.db, profile.epoch, tmp_path, 'bot')
    _canonical(profile.db, root)
    child = _reset(profile.db, profile.epoch, root)
    row = profile.db.get_session(child)
    profile.db.create_session('stray-descendant', 'cli', parent_session_id=child, chat_id=root,
                              session_key=row['session_key'], user_id=row['user_id'])
    return 'stray-descendant'


def _malformed_receipt(profile, tmp_path):
    root = _local(profile.db, profile.epoch, tmp_path, 'bot')
    _canonical(profile.db, root)
    child = _reset(profile.db, profile.epoch, root)
    receipt = _receipt(profile.db, root)
    receipt['lineage'] = [root]  # no longer ends at the routed entry
    profile.db._execute_write(lambda c: c.execute('UPDATE state_meta SET value=? WHERE key=?',
                                                  (json.dumps(receipt), POLICY_PREFIX + root)))
    return child


def _cross_profile_row(profile, tmp_path):
    root = _local(profile.db, profile.epoch, tmp_path, 'bot')
    _canonical(profile.db, root)
    child = _reset(profile.db, profile.epoch, root)
    profile.db._execute_write(lambda c: c.execute("UPDATE sessions SET profile_name='devops' WHERE id=?", (child,)))
    return child


def _route_moved_away(profile, tmp_path):
    root = _local(profile.db, profile.epoch, tmp_path, 'bot')
    _canonical(profile.db, root)
    child = _reset(profile.db, profile.epoch, root)
    entry = dict(_routing(profile.db, root), session_id='elsewhere')
    profile.db._execute_write(lambda c: c.execute(
        "UPDATE gateway_routing SET entry_json=? WHERE scope='' AND session_key=?",
        (json.dumps(entry), _receipt(profile.db, root)['route'])))
    return child


def _rewrite_entries(db, root, receipt_entry=None, routed_entry=None):
    """Rewrite the receipt's entry and/or the route's current entry, leaving their target alone."""
    receipt = _receipt(db, root)
    route = receipt['route']
    routed = _routing(db, root)
    if receipt_entry:
        receipt['entry'] = receipt_entry(deepcopy(receipt['entry']))
    if routed_entry:
        routed = routed_entry(deepcopy(routed))

    def write(conn):
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), POLICY_PREFIX + root))
        conn.execute("UPDATE gateway_routing SET entry_json=? WHERE scope='' AND session_key=?",
                     (json.dumps(routed), route))
    db._execute_write(write)


ABSENT = object()


def _with_origin(**fields):
    def edit(entry):
        entry['origin'].update(fields)
        for name in [name for name, value in fields.items() if value is ABSENT]:
            del entry['origin'][name]
        return entry
    return edit


def _canonical_child(profile, tmp_path, served=None):
    root = _local(profile.db, profile.epoch, tmp_path, 'bot', served)
    _canonical(profile.db, root)
    return root, _reset(profile.db, profile.epoch, root)


def _receipt_names_another_profile(profile, tmp_path):
    root, child = _canonical_child(profile, tmp_path)
    _rewrite_entries(profile.db, root, receipt_entry=_with_origin(profile='devops'))
    return child


def _route_names_another_principal(profile, tmp_path):
    root, child = _canonical_child(profile, tmp_path)
    _rewrite_entries(profile.db, root, routed_entry=_with_origin(user_id='intruder'))
    return child


def _route_names_another_chat(profile, tmp_path):
    root, child = _canonical_child(profile, tmp_path)
    _rewrite_entries(profile.db, root, routed_entry=_with_origin(chat_id='local-elsewhere'))
    return child


def _receipt_entry_on_another_route(profile, tmp_path):
    root, child = _canonical_child(profile, tmp_path)
    _rewrite_entries(profile.db, root, receipt_entry=lambda entry: dict(entry, session_key='local:elsewhere'))
    return child


def _segment_on_another_chat(profile, tmp_path):
    _root, child = _canonical_child(profile, tmp_path)
    profile.db._execute_write(lambda c: c.execute("UPDATE sessions SET chat_id='local-elsewhere' WHERE id=?",
                                                  (child,)))
    return child


def _receipt_origin(**fields):
    def make(profile, tmp_path):
        root, child = _canonical_child(profile, tmp_path)
        _rewrite_entries(profile.db, root, receipt_entry=_with_origin(**fields))
        return child
    make.__name__ = 'receipt_origin_' + '_'.join(f'{k}={v}' for k, v in fields.items())
    return make


def _route_origin(**fields):
    def make(profile, tmp_path):
        root, child = _canonical_child(profile, tmp_path)
        _rewrite_entries(profile.db, root, routed_entry=_with_origin(**fields))
        return child
    make.__name__ = 'route_origin_' + '_'.join(f'{k}={v}' for k, v in fields.items())
    return make


def _rename_route(db, root, route):
    """Move the owner's whole route to *route*, consistently: receipt, both entries, routing row and rows."""
    receipt = _receipt(db, root)
    old, routed = receipt['route'], _routing(db, root)
    receipt['route'] = receipt['entry']['session_key'] = routed['session_key'] = route

    def write(conn):
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), POLICY_PREFIX + root))
        conn.execute("UPDATE gateway_routing SET session_key=?, entry_json=? WHERE scope='' AND session_key=?",
                     (route, json.dumps(routed), old))
        conn.execute('UPDATE sessions SET session_key=? WHERE session_key=?', (route, old))
    db._execute_write(write)


def _whole_route_in_another_namespace(profile, tmp_path):
    """Receipt, entries, routing row and segment agree on a route this store's session store never gives."""
    root, child = _canonical_child(profile, tmp_path)
    _rename_route(profile.db, root, 'agent:devops:local:dm:' + root)
    return child


def _entries_state_different_profiles(profile, tmp_path):
    """The receipt's entry states the launch profile's source and the route's entry the served one's:
    no one authority keys the owner both ways."""
    root, child = _canonical_child(profile, tmp_path)
    _rewrite_entries(profile.db, root, receipt_entry=_with_origin(profile=None),
                     routed_entry=_with_origin(profile='heartbeat'))
    return child


def _legacy_root_with_foreign_label(profile, tmp_path):
    """The adopted legacy root later carries an explicit foreign profile: its successor is not this store's."""
    root = _legacy(profile.db, profile.epoch, tmp_path, None)
    child = _reset(profile.db, profile.epoch, root)
    profile.db._execute_write(lambda c: c.execute("UPDATE sessions SET profile_name='devops' WHERE id=?", (root,)))
    return child


@pytest.mark.parametrize('make', [_ordinary_auto_titled, _reset_of_another_root, _unrelated_descendant,
                                  _malformed_receipt, _cross_profile_row, _route_moved_away,
                                  _receipt_names_another_profile, _route_names_another_principal,
                                  _route_names_another_chat, _receipt_entry_on_another_route,
                                  _segment_on_another_chat, _legacy_root_with_foreign_label,
                                  _receipt_origin(chat_type='group'), _receipt_origin(thread_id='foreign-thread'),
                                  _receipt_origin(platform='telegram'), _receipt_origin(user_name='intruder'),
                                  _route_origin(chat_type='group'), _route_origin(thread_id='foreign-thread'),
                                  _route_origin(platform='telegram'), _route_origin(user_name='intruder'),
                                  _route_origin(profile='devops'), _entries_state_different_profiles,
                                  _whole_route_in_another_namespace],
                         ids=lambda make: make.__name__.lstrip('_'))
def test_non_canonical_sessions_gain_no_bot_chat_capabilities_or_refresh(profile, tmp_path, make):
    sid = make(profile, tmp_path)
    stored = profile.legacy_prompt(sid)
    profile.soul(ROLE_V2, HOME_V2)
    builds = len(profile.builds)
    agent = profile.turn(sid)
    assert agent._cached_system_prompt == stored == profile.db.get_session(sid)['system_prompt']
    assert len(profile.builds) == builds
    assert not is_bot_chat_session(agent)
    assert not message_agent_authorized(agent)


@pytest.mark.parametrize('served', [None, 'heartbeat'], ids=['launch', 'served'])
def test_an_older_receipt_that_omits_the_profile_is_still_recognized(profile, tmp_path, served):
    """Older receipts omit the profile; production fills only that absent field from its own source."""
    root, child = _canonical_child(profile, tmp_path, served)
    _rewrite_entries(profile.db, root, receipt_entry=_with_origin(profile=ABSENT),
                     routed_entry=_with_origin(profile=ABSENT))
    assert is_bot_chat_session(profile.agent(child))


def test_another_profiles_store_cannot_adopt_this_profiles_successor(profile, tmp_path, monkeypatch):
    root = _local(profile.db, profile.epoch, tmp_path, 'bot')
    _canonical(profile.db, root)
    child = _reset(profile.db, profile.epoch, root)
    assert is_bot_chat_session(profile.agent(child))
    other = profile.root / 'profiles' / 'devops'
    other.mkdir(parents=True)
    with closing(SessionDB(db_path=other / 'state.db')) as other_db:
        other_epoch = rt.begin_runtime_epoch(other_db, instance_id='other')
        _canonical(other_db, _local(other_db, other_epoch, tmp_path, 'bot'))
        assert not is_bot_chat_session(profile.agent(child, db=other_db))
