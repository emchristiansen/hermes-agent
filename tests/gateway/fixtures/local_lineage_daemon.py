"""Pause only after real rotation/reset publication and durable queued admission."""
import copy
import asyncio
import runpy
from types import SimpleNamespace

from agent.conversation_compression import _publish_rotated_compaction
from gateway.session_authority import SessionAuthority, admission_row
from tests.fixtures.storage_read import conversation

schedule = SessionAuthority._schedule


def boundary(self, ref):
    store = self.persistence
    pending = [admission_row(record) for record in store.admissions.list(session_id=ref.session_id)]
    text = pending[-1]['payload'].get('text') if pending else None
    if text in {'RECOVER_RESET', 'TAMPERED_QUEUE'}:
        return
    if text == 'RECOVER_SAFE':
        from gateway.session_runtime_workers import track_mutation
        rotations = [(agent, live.route) for logical_id, live in self.sessions.items()
                     if (agent := self.agent(SimpleNamespace(session_id=logical_id))) is not None]
        track_mutation(self, asyncio.to_thread(publish, store, self.runner.session_store, rotations))
        return
    return schedule(self, ref)


def publish(store, session_store, rotations):
    for agent, route in rotations:
        if agent.model == 'frozen-reset':
            session_store.reset_session(route)
            continue
        old = agent.session_id
        holder = 'lineage-fixture'
        assert store.coordination.try_acquire_compression_lock(session_id=old, holder=holder)
        try:
            history = conversation(store, old)
            _publish_rotated_compaction(agent, history, copy.deepcopy(history),
                new_system_prompt=agent._cached_system_prompt or '',
                lease=SimpleNamespace(holder=holder, ttl=300, watermark=None),
                old_session_id=old, compressed_user_turn_outcome='already_present')
        finally:
            store.coordination.release_compression_lock(session_id=old, holder=holder)


SessionAuthority._schedule = boundary
runpy.run_module('gateway.run', run_name='__main__')
