"""The worker family's shared vocabulary: the execution-id separator, the message fields the worker wire carries, the row annotation keys, the sidecar and constructor key sets and the receipt bounds.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from persistence.core.errors import AuthorityRefusal

__all__ = [
    "ADMISSION_WORKER_PREFIX",
    "CHILD_SEPARATOR",
    "CLAIM_SUFFIX",
    "HANDOFF_MESSAGE_FIELDS",
    "RECEIPT_PAYLOAD_MAX_BYTES",
    "ROW_ANNOTATION_KEYS",
    "SIDECAR_KEYS",
    "TRANSCRIPT_BATCH_MAX",
    "WORKER_CONSTRUCTOR_CONFIG_KEYS",
    "WORKER_MESSAGE_FIELDS",
    "WorkerOwnershipConflict",
    "admission_worker_execution_ids",
    "row_annotations",
]

#: A delegated child's execution id is its parent's id, this separator and a random suffix, so every descendant of an execution shares one id prefix.
CHILD_SEPARATOR = "/child:"

#: The execution-id prefix of an admission's private compute worker. Spelling is not ownership: legacy admission ids are arbitrary text, including ``:g2``; the reservation commits exact owner and claim links with each new execution (``persistence.sqlite.workers._admission_workers``).
ADMISSION_WORKER_PREFIX = "admission-worker:"

#: The suffix of a later claim's execution id (``admission-worker:<id>:g<generation>``), the rerun of a lost turn after an owner kill.
CLAIM_SUFFIX = ":g"


def admission_worker_execution_ids(admission_id: str, generation: int) -> tuple[str, str]:
    """Preferred spellings (first claim, later claim at *generation*), not an ownership proof or an exhaustive reader."""
    first = ADMISSION_WORKER_PREFIX + admission_id
    return first, f"{first}{CLAIM_SUFFIX}{generation}"


class WorkerOwnershipConflict(AuthorityRefusal):
    """Unreadable retained worker proof, never a queued input's policy verdict.

    The wire refusal stays ``admission_conflict``; the drain tells by the type whose conflict this is, so an
    independent accepted input stays queued.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("admission_conflict", field="worker_ownership", detail=detail)

#: The persistence-only keys every persisted message dict may carry (agent/message_metadata.py:42-52): row identity, repair bookkeeping and the alternation repair's row counts.
_PERSISTENCE_ONLY_FIELDS = frozenset({
    "timestamp", "display_kind", "display_metadata", "_row_id", "_submit_row_session_id", "_merged_turn_prefix",
    "message_uid", "_absorbed_message_uids", "_tool_call_uids", "_tool_call_uid",
    "_merged_durable_rows", "_unnamed_durable_rows", "_retired_durable_rows",
    "_db_row_snapshot", "_canonical_row", "_restored_from_store",
})

#: The keys a transcript row on the worker wire may carry; the owner refuses any other key.
WORKER_MESSAGE_FIELDS = frozenset({
    "role", "content", "tool_name", "tool_calls", "tool_call_id", "token_count",
    "finish_reason", "reasoning", "reasoning_content", "reasoning_details",
    "codex_reasoning_items", "codex_message_items", "platform_message_id", "message_id",
    "observed", "effect_disposition", "_compressed_summary", "timestamp", "api_content",
    "display_kind", "display_metadata", "_row_id", "_canonical_content", "_db_row_snapshot", "_canonical_row", "data_use",
}) | _PERSISTENCE_ONLY_FIELDS | {"_absorbed_row_ids"}

#: Compaction and publication handoff rows also carry the summary's user-turn flag.
HANDOFF_MESSAGE_FIELDS = WORKER_MESSAGE_FIELDS | {"_compressed_summary_has_user_turn"}

#: The row state the owner stamps on each written message and returns to the worker, ``None`` meaning absent.
ROW_ANNOTATION_KEYS = ("_row_id", "timestamp", "_db_row_snapshot", "_canonical_row", "message_uid", "_tool_call_uids", "_tool_call_uid")

#: The ``model_config`` keys a worker may patch (``patch_session_sidecars`` and a compaction's ``model_config_patch``).
SIDECAR_KEYS = frozenset({"_usage_anchor", "_proactive_prune_rearm_tokens", "_proactive_prune_cold_credit",
                          "_anthropic_rejected_thinking"})

#: The ``model_config`` keys the worker's constructor upsert accepts.
WORKER_CONSTRUCTOR_CONFIG_KEYS = frozenset({"max_iterations", "max_tokens", "reasoning_config", "yolo_mode"})

#: The largest encoded payload one worker receipt accepts.
RECEIPT_PAYLOAD_MAX_BYTES = 4 * 1024 * 1024

#: The most rows one transcript batch carries.
TRANSCRIPT_BATCH_MAX = 1000


def row_annotations(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The annotation of each written message dict: its :data:`ROW_ANNOTATION_KEYS` values, ``None`` where absent."""
    return [{key: message.get(key) for key in ROW_ANNOTATION_KEYS} for message in messages]
