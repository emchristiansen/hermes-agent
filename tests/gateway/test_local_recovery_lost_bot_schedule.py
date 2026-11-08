"""A restarted owner schedules a session's drain past every lost turn that is no person's to resolve.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

``recover_local_sessions(schedule=True)`` skips a session holding an ``unknown`` turn only a person may
resolve: one a person submitted. Every unattended ``unknown`` row boot left behind (a lost correlated Bot
Chat delivery, or a lost message whose copy or settlement boot could not write) is the drain's to recover:
skipping it left a message queued behind it before the restart waiting for new input (G3A-BOOT-01).
"""
import pytest

from gateway.session_local_recovery import _awaits_a_person
from hermes_state_runtime import OWNER_RESTART

BOT = {'admission_id': 'a', 'status': 'unknown', 'outcome': None, 'request_id': 'bot:' + 'a' * 32,
       'principal_id': 'uid:1000', 'payload': {'text': 'x', 'local_automation_v1': {'identity': 'bot:' + 'a' * 32}}}
PERSON = {'admission_id': 'p', 'status': 'unknown', 'outcome': None, 'request_id': 'person-turn',
          'principal_id': 'uid:1000', 'payload': {'text': 'x'}}
UNATTENDED = {
    'bot-chat-delivery': BOT,
    'route-wake': {**PERSON, 'principal_id': 'automation:route-1', 'request_id': 'wake'},
    'process-completion': {**PERSON, 'payload': {'text': 'x', 'local_automation_v1': {'identity': 'done-1'}}},
    'webhook': {**PERSON, 'payload': {'text': 'x', 'native_text_v1': {'webhook_delivery': {'id': 'w'}}}},
}


@pytest.mark.parametrize('status', ['queued', 'started', 'terminal'])
def test_a_row_that_is_not_unknown_never_holds_the_drain(status):
    assert _awaits_a_person({**PERSON, 'status': status}) is False


def test_an_owed_owner_restart_result_does_not_hold_the_drain():
    assert _awaits_a_person({**PERSON, 'outcome': OWNER_RESTART}) is False


@pytest.mark.parametrize('kind', UNATTENDED)
def test_a_lost_unattended_row_does_not_hold_the_drain(kind):
    assert _awaits_a_person(UNATTENDED[kind]) is False


def test_a_persons_unknown_turn_still_holds_the_drain():
    assert _awaits_a_person(PERSON) is True
