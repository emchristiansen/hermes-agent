"""The managed-worker reset path under receipt failure, a lost acknowledgement and a failed resume selection."""
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages, resolve_resume_session_id
from persistence.sqlite.conversation._store.sessions import create_session, end_session, get_session
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import

# The resume selection's per-node message probe (``resolve_resume_session_id``).
_SELECTION_PROBE = 'SELECT 1 FROM messages WHERE session_id = ? LIMIT 1'


def seed(holder, sid='owned'):
    append_messages_batch(holder, sid, [{'role': 'user', 'content': 'before reset'}])


class _FailingConnection:
    """A connection whose resume-selection probe fails; every other statement runs."""

    def __init__(self, conn, failures=None):
        self.conn, self.failures = conn, failures

    def execute(self, sql, params=()):
        if sql == _SELECTION_PROBE:
            if self.failures is not None:
                self.failures.append(params)
            raise sqlite3.OperationalError('injected resume-selection read failure')
        return self.conn.execute(sql, params)


def _fail_receipt_view_selection(monkeypatch, failures=None):
    """The worker receipt's read view (``workers._compression._ReceiptView``) fails the selection probe."""
    from persistence.sqlite.workers import _compression
    real_read = _compression._ReceiptView._read_ctx

    @contextmanager
    def failing_read(view):
        with real_read(view) as conn:
            yield _FailingConnection(conn, failures)
    monkeypatch.setattr(_compression._ReceiptView, '_read_ctx', failing_read)


def test_receipt_insert_failure_rolls_back_reset(worker):
    persistence, store = worker
    holder = persistence.holder()
    seed(holder)
    before = get_session(holder, 'owned')
    holder._execute_write(lambda c: c.execute("CREATE TRIGGER reject_receipt BEFORE INSERT ON worker_receipts BEGIN SELECT RAISE(ABORT, 'injected receipt failure'); END"))
    with pytest.raises(sqlite3.IntegrityError, match='injected receipt failure'):
        store.end_conversation_in_place('owned')
    assert get_session(holder, 'owned') == before
    assert [m['content'] for m in get_messages(holder, 'owned')] == ['before reset']
    assert not holder._read_all('SELECT * FROM worker_receipts')
    assert holder._read_one('SELECT last_sequence FROM worker_executions')[0] == 0
    holder._execute_write(lambda c: c.execute('DROP TRIGGER reject_receipt'))
    store.retry_pending()
    assert get_messages(holder, 'owned') == []
    assert get_session(holder, 'owned')['system_prompt'] is None
    assert len(holder._read_all('SELECT * FROM worker_receipts')) == 1


def test_lost_ack_exact_replay_preserves_new_rows(worker):
    persistence, store = worker
    holder = persistence.holder()
    seed(holder)
    rpc = store.rpc

    def lose_ack(method, **params):
        rpc(method, **params)  # the owner commits; only the acknowledgement is lost
        raise TimeoutError('injected lost ack after commit')
    store.rpc = lose_ack
    with pytest.raises(TimeoutError):
        store.end_conversation_in_place('owned')
    seed(holder)
    store.rpc = rpc
    store.retry_pending()
    assert [m['content'] for m in get_messages(holder, 'owned')] == ['before reset']
    assert len(holder._read_all('SELECT * FROM worker_receipts')) == 1
    assert holder._read_one('SELECT last_sequence FROM worker_executions')[0] == 1


def test_strict_worker_resume_must_raise_on_selection_read_failure(worker, monkeypatch):
    persistence, store = worker
    holder = persistence.holder()
    seed(holder)
    _fail_receipt_view_selection(monkeypatch)
    # The owner contract really is strict under the identical SQL failure, and lenient without it.
    owner_read = holder._read_ctx

    @contextmanager
    def failing_owner_read():
        with owner_read() as conn:
            yield _FailingConnection(conn)
    with monkeypatch.context() as owner_patch:
        owner_patch.setattr(holder, '_read_ctx', failing_owner_read)
        with pytest.raises(sqlite3.OperationalError, match='injected resume-selection read failure'):
            resolve_resume_session_id(holder, 'owned', strict=True)
        assert resolve_resume_session_id(holder, 'owned') == 'owned'
        with pytest.raises(Exception, match='injected resume-selection read failure'):
            persistence.lineage.resolve_resume_target('owned', strict=True)
    with pytest.raises(sqlite3.OperationalError, match='injected resume-selection read failure'):
        store.resolve_resume_session_id('owned', strict=True)


def test_forget_stored_prompt_refuses_failed_resume_selection(worker, monkeypatch):
    from agent.home_guidance import forget_stored_prompt
    persistence, store = worker
    holder = persistence.holder()
    seed(holder)
    failures = []
    _fail_receipt_view_selection(monkeypatch, failures)
    try:
        forget_stored_prompt(SimpleNamespace(_session_db=store, session_id='owned'))
    except sqlite3.OperationalError:
        assert get_messages(holder, 'owned')
    else:
        pytest.fail(f'reset reported success after {len(failures)} failed selection reads; '
                    f'active_messages={len(get_messages(holder, "owned"))}')


def test_strict_worker_resume_normal_path(worker):
    persistence, store = worker
    seed(persistence.holder())
    assert store.resolve_resume_session_id('owned', strict=True) == 'owned'


@pytest.mark.parametrize('through', ['worker', 'interface'])
def test_forget_stored_prompt_ends_an_ordinary_and_a_compression_lineage_conversation(worker, through):
    """The same reset through a managed worker's client store and through the storage interface handle (ACP)."""
    from agent.home_guidance import forget_stored_prompt
    from persistence_assembly import Persistence
    persistence, store = worker
    holder = persistence.holder()
    # An agent's storage interface handle on this same store (what ACP hands its agents).
    handle = Persistence(persistence.scope, read_only=False, bind=lambda: persistence, release=lambda: None)
    agent = SimpleNamespace(_session_db=store if through == 'worker' else handle, session_id='owned')
    seed(holder)
    forget_stored_prompt(agent)
    assert get_messages(holder, 'owned') == []
    # A compressed conversation: the session every resume reads is the tip, and it ends too.
    seed(holder)
    end_session(holder, 'owned', 'compression')
    create_session(holder, 'tip', 'cli', parent_session_id='owned', system_prompt='tip prompt')
    seed(holder, 'tip')
    forget_stored_prompt(agent)
    assert get_messages(holder, 'owned') == [] and get_messages(holder, 'tip') == []
    assert get_session(holder, 'tip')['system_prompt'] is None
