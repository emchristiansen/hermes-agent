"""Submit read-only SQLite verbs independently of transactions waiting for a writer."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakKeyDictionary, WeakValueDictionary

from ._state.readpool import _READ_POOL_MAX, _READ_POOL_PROCESS_MAX

# Only verified read-only verbs run on the reader executor.
_READS = {
    "sessions": """get owns_session store_owner resolve_id is_kanban_owned declared_scope_identity get_title
        get_title_source get_by_title resolve_by_title next_title_in_lineage title_holder get_model_config_value
        session_ids_with_model_config_key prompt_refresh_epoch count_with_stored_prompt delete_targets
        is_empty_candidate count_empty lifecycle_statuses descendants first_session_started_at longest_session_id
        sessions_in_workspace picker_session_facts subagent_session_ids records_created_surface last_active
        list_sessions search_sessions list_row summary search_by_id count_sessions count_at_least count_by_source
        list_gateway_sessions list_recent_sessions list_cron_job_runs cron_run_identity list_skill_scaffolded_sessions
        list_unlinked_telegram_sessions distinct_session_cwds roster_sessions live_listing_facts""",
    "messages": """read_transcript active_message_ids active_watermark count_all display_count conversation_revision
        read_conversation read_resume_conversations assert_resume_safe read_around read_anchored_view find_pr_url_hits
        latest_todo_result read_session_timeline read_prompt_page latest_conversation_role latest_dialogue_message
        message_storage_state latest_row_id message_role resolve_active_row_id rewritten_held_row_ids
        plan_user_turn_rewind has_platform_message_id has_gateway_input_owner latest_conversation_boundary
        read_compression_cooldown read_compression_cooldown_snapshot blocked_tool_result_payloads has_any_message
        spillover_reference_rows display_index_complete display_generations transcript_segment_page transcript_handoff_rows
        transcript_handoffs_shown_before transcript_tool_calls_before transcript_cursor_state""",
    "state_meta": "get list_prefix",
    "admissions": """find match list get owes_redelivery latest_admission settled_result retired_replay pending_targets
        list_unknown has_pending ledger_busy webhook_ingress_payloads unfinalized_webhook_admissions terminal_ids
        api_compaction_candidates history_mentions settled_media retired_candidates unheld_media""",
    "bindings": """target_has_history receipt local_session_ids list_lineages binding_marks lineage_owner conversation_ids
        validate_lineage compression_adoptable restorable authorize_history api_binding declared_session legacy_adoption_scan
        history_binding handoff_head boot_session_ids""",
    "runtime": """current_epoch has_mutation_receipt deferred_pick prepare_chat_pick policy_picks retired_session
        first_generation expiring_retirements viewer_close viewer_closes pending_ledger_status delete_footprint""",
    "coordination": """get_compression_lock_holder turn_lease_expires_at get_handoff
        list_pending_handoffs has_pending_handoffs get_delegation list_finished_delegations list_inflight_delegations
        has_replayable_completions list_orphan_completion_owners list_orphan_completions list_orphan_completion_offers
        get_admitted_completion""",
    "worker_executions": "verify_claim execution_session execution_root_session has_live_worker claim_origin publication_target pending_delegation_event",
    "routing": """route_retired load_routing_entries routing_entry_for_session latest_session_for_peer session_for_origin
        orphaned_sessions never_active_keyed_sessions is_topic_mode_enabled get_topic_binding list_topic_bindings_for_chat
        get_topic_binding_for_session is_session_linked_to_topic""",
    "lineage": """tip lineage chain conversation_root tool_rotation_root is_fork_child is_compression_child
        resolve_resume_target resume_lineage_ids delegated_child_lineage_ids delegate_descendant_ids current_segments
        ancestor_display_prefix compression_fallback_streak compression_ineffective_count compression_overload_streak
        compression_recovery_deadline""",
    "health": "storage_state probe",
    "usage": "recent_route usage_totals auxiliary_usage_by_task prompt_cache_clock prompt_cache_generation",
    "usage_analytics": """daily_usage session_usage_by_model session_usage_totals session_usage_by_route
        session_tool_calls_by_route call_usage_by_route auxiliary_usage_by_model_task insight_sessions
        insight_tool_result_counts insight_tool_call_payloads insight_skill_call_payloads insight_message_stats
        insight_model_usage""",
    "search": "search_messages any_term_query search_index_rebuild_status",
    "maintenance": """list_prune_candidates count_prune_matches count_open_prune_matches prune_reclaim_estimate
        list_idle_archive_candidates assert_export_safe session_projection_digest retained_tree_is_live tree_served_sessions""",
    "hosted_room_driver": "get_task list_tasks room_task_summary room_change_rows get_task_for_turn",
    "hosted_room_attachments": "read describe read_range read_viewer",
    "hosted_room_replicas": "replica_state",

    "hosted_room_peers": """room_has_peer_obligations owes_room_grant_revokes
        list_room_link_records room_grant_is_revoked peer_room_grant_is_current probe_peer_room_reservation remote_run_receipt""",
    "hosted_rooms": """owner owned_rooms probe_room_owner member_homes attempt_home stopping_attempt_homes transport_binding
        member_authorized list_rooms room_state read_events probe_hosted_room latest_event_payload event_by_id
        handed_room_ids""",
}
READ_VERBS = {repo: frozenset(names.split()) for repo, names in _READS.items()}

_lock = threading.Lock()
_executors = {}
_slots = WeakKeyDictionary()
_read_thread = threading.local()


def on_async_reader():
    return getattr(_read_thread, "active", False)


def _read(call):
    _read_thread.active = True
    try:
        return call()
    finally:
        _read_thread.active = False


def _gate(slots, key, permits):
    gate = slots.get(key)
    if gate is None:
        gate = slots[key] = asyncio.Semaphore(permits)
    return gate


async def submit_bounded(path, call, *, receipt=False):
    return await _submit(path, call, "receipt" if receipt else "read")


async def submit_worker_check(path, call):
    """Do not queue authentication or receipt lookup behind readers or fresh projections."""
    return await _submit(path, call, "worker")


async def submit_replay(path, call):
    """Keep large committed results off both the preparation and mutation executors."""
    return await _submit(path, call, "replay")


async def _submit(path, call, lane):
    loop = asyncio.get_running_loop()
    with _lock:
        executor = _executors.get(lane)
        if executor is None:
            executor = _executors[lane] = ThreadPoolExecutor(
                _READ_POOL_PROCESS_MAX, thread_name_prefix=f"hermes-sqlite-store-{lane}")

        slots = _slots.setdefault(loop, WeakValueDictionary())
        gate = _gate(slots, (lane, path), _READ_POOL_MAX)
        capacity = _gate(slots, (lane, None), _READ_POOL_PROCESS_MAX)
    # Keep excess work on the event loop, so one saturated file cannot occupy the whole reader pool.
    await gate.acquire()
    try:
        await capacity.acquire()
    except BaseException:
        gate.release()
        raise

    def release(_=None):
        capacity.release()
        gate.release()

    try:
        work = loop.run_in_executor(executor, _read, call) if lane == "read" else loop.run_in_executor(executor, call)
    except BaseException:
        release()
        raise
    # A cancelled caller cannot release either slot while the thread is still reading.
    work.add_done_callback(release)
    return await asyncio.shield(work)
