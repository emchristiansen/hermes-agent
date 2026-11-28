"""Retained opaque roots are disjoint from real owner-minted child trees.

A compute root's id may contain the child separator (an id an earlier allocator accepted): its child capacity, its
depth, its policy root and its finish are read from the stored ``worker_executions`` rows, never from the id's
spelling. Every worker row is written by the storage interface's own verbs (``worker_executions.register``,
``reserve_child``, ``finish``) on a real SQLite store.
"""
import os
from types import SimpleNamespace

import psutil
import pytest

from hermes_cli.process_identity import worker_birth
from persistence.conversation.sessions import NewSession
from persistence.workers.executions import WorkerKind
from tests.fixtures.storage_read import session_row

FOREIGN_ROOT = 'worker/child:foreign'


@pytest.fixture
def ledger(backend, scope_a):
    """``(store, epoch)``: sessions ``parent`` and ``other``, the plain compute root ``worker`` on ``parent``."""
    store = backend.open(scope_a)
    for session_id in ('parent', 'other'):
        store.sessions.create(NewSession(session_id=session_id, source='test'))
    epoch = store.runtime.begin_epoch(instance_id='retained-owner')
    _register(store, epoch, 'worker', 'parent')
    return store, epoch


def _register(store, epoch, execution_id, session_id):
    store.worker_executions.register(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=0,
                                     kind=WorkerKind.COMPUTE, adoption_secret='retained-fixture')


@pytest.mark.parametrize('root', ['worker', FOREIGN_ROOT])
def test_opaque_root_spelling_changes_neither_child_capacity_nor_depth(ledger, root):
    store, epoch = ledger
    _register(store, epoch, FOREIGN_ROOT, 'other')
    reserved = store.worker_executions.reserve_child(
        epoch=epoch, execution_id=root, session_id='parent' if root == 'worker' else 'other', generation=0,
        sequence=1, secret='retained-fixture-child-secret', profile_id='fixture', pid=os.getpid(),
        birth=worker_birth(psutil.Process()), principal='local', max_concurrent_children=1, max_spawn_depth=1)
    assert reserved.refused is None and reserved.child is not None


def test_root_policy_lookup_stops_at_actual_foreign_compute_root(ledger, monkeypatch):
    import gateway.session_policy as policy
    from gateway.session_worker_child import delegation_limits
    store, epoch = ledger
    _register(store, epoch, FOREIGN_ROOT, 'other')
    configs = {'parent': {'delegation': {'max_concurrent_children': 1, 'max_spawn_depth': 1}},
               'other': {'delegation': {'max_concurrent_children': 3, 'max_spawn_depth': 4}}}
    monkeypatch.setattr(policy, 'policy_for_source', lambda runner, source:
                        SimpleNamespace(config=lambda owner: configs[source]))
    authority = SimpleNamespace(persistence=store, sessions={sid: SimpleNamespace(source=sid) for sid in configs},
                                logical_owner=lambda sid: sid, runner=object())
    assert delegation_limits(authority, FOREIGN_ROOT, 'other') == (3, 4)


@pytest.mark.parametrize('root', ['worker', 'worker/child:opaque'])
def test_finishing_compute_root_never_ends_its_session_by_spelling(backend, scope_a, root):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id='root', source='test'))
    epoch = store.runtime.begin_epoch(instance_id='root-owner')
    store.worker_executions.register(epoch=epoch, execution_id=root, session_id='root', generation=0,
                                     kind=WorkerKind.COMPUTE, adoption_secret='root-fixture')
    store.worker_executions.finish(epoch=epoch, execution_id=root, session_id='root', generation=0, sequence=1)
    assert session_row(store, 'root')['ended_at'] is None
