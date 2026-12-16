"""Every message steers (Eric, 2026-11-04; gateway/session_busy_controls.py busy_config): whatever the
surface (TUI, CLI, GUI) and whatever ``display.busy_input_mode`` a profile names, a session reports
``steer``, so typing while the agent works goes into the running turn. Upstream's TUI ``queue`` default
and framework ``interrupt`` default (FINDINGS row 11) are not the fork's."""
import json
from types import SimpleNamespace

from unittest.mock import AsyncMock

import pytest

from gateway.session_contract import SessionRef


def _connection(source, display):
    live = SimpleNamespace(source=SimpleNamespace(platform='local'), busy_input_mode=None)
    authority = SimpleNamespace(sessions={'s': live}, authorize_async=AsyncMock(return_value=None),
                                runner=SimpleNamespace(), profile_id='/nonexistent')
    policy = SimpleNamespace(source=source, config=lambda *a, **k: {'display': display} if display is not None else {})
    return SimpleNamespace(authority=authority, actor=None), policy


@pytest.mark.asyncio
@pytest.mark.parametrize(('source', 'display'), [
    ('tui', None),
    ('tui', {}),
    ('tui', {'busy_input_mode': 'interrupt'}),
    ('tui', {'busy_input_mode': 'steer'}),
    ('cli', None),
    ('gui', {}),
    ('cli', {'busy_input_mode': 'queue'}),
])
async def test_busy_reports_steer_on_every_surface(monkeypatch, source, display):
    from gateway import session_policy
    from gateway.session_busy_controls import busy_config
    connection, policy = _connection(source, display)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, src: policy)
    result = await busy_config(connection, SessionRef('p', 's'), {'session_id': 's', 'key': 'busy'})
    assert result == {'key': 'busy', 'value': 'steer', 'scope': 'session'}, json.dumps(result)
