"""A managed worker ends its own conversation in place through the owner, as the store's own verb does."""
import pytest

from persistence import AuthorityRefusal
from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def _conversation(holder, sid):
    append_messages_batch(holder, sid, [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}])


def test_worker_store_ends_the_conversation_exactly_as_the_owner_does(worker):
    persistence, store = worker
    holder = persistence.holder()
    create_session(holder, 'twin', 'cli', system_prompt='prefix')
    _conversation(holder, 'owned')
    _conversation(holder, 'twin')
    store.end_conversation_in_place('owned')
    persistence.messages.end_conversation_in_place('twin')

    def state(sid):
        row = get_session(holder, sid)
        return (row['system_prompt'], [(m['role'], m['content']) for m in get_messages(holder, sid)],
                [(m['role'], m['content']) for m in get_messages(holder, sid, include_inactive=True)],
                (row['message_count'], row['tool_call_count']))
    ended = state('owned')
    assert ended == state('twin')
    assert ended[0] is None and ended[1] == [] and ended[2] == [('user', 'q'), ('assistant', 'a')]
    assert ended[3] == (0, 0)


def test_worker_cannot_end_a_conversation_outside_its_lineage(worker):
    persistence, store = worker
    holder = persistence.holder()
    _conversation(holder, 'foreign')
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        store.end_conversation_in_place('foreign')
    assert [m['content'] for m in get_messages(holder, 'foreign')] == ['q', 'a']
    assert get_session(holder, 'foreign')['system_prompt'] == 'secret'


def test_owner_end_of_an_unknown_session_is_a_no_op(worker):
    persistence, _store = worker
    persistence.messages.end_conversation_in_place('absent')
    assert get_session(persistence.holder(), 'absent') is None
