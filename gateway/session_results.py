"""Exact execution results commit with settlement, before delivery/publication."""
from contextvars import ContextVar

execution_result: ContextVar[dict | None] = ContextVar("execution_result", default=None)


def record_unexecuted_failure(reply, reason=None, error=None):
    """The admitted turn never ran because it failed (agent initialization raised, history
    unreadable): commit a failed result for the executing admission, so no surface settles it
    ``completed`` with the apology as the turn's output. A *reason* is stamped as the turn's
    non-retryable failure code, so clients render that code's card. *error* replaces the reply
    as the result's ``error`` (the raw cause a local client shows as its details line).
    Returns ``reply`` unchanged."""
    captured = execution_result.get()
    if captured is not None and 'result' not in captured:
        captured['result'] = {'final_response': '', 'messages': [], 'failed': True, 'completed': False,
                              'error': str(error or reply or 'The admitted turn failed.')}
        if reason:
            from agent.turn_failure_copy import stamp_failure
            stamp_failure(captured['result'], reason, False)
    return reply


def record_terminal_failure(result):
    """Retain an owner-side failure even if an abandoned executor returns while delivery unwinds."""
    captured = execution_result.get()
    if captured is not None:
        captured['terminal_result'] = result
    return result


def _redacted(value):
    """The stored result is a state.db copy of the model's answer and history: redacted at this
    storage boundary like every transcript row (``security.redact_secrets``). The live viewer
    prints the completion event, never this copy."""
    if isinstance(value, str):
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        return {k: _redacted(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redacted(v) for v in value]
    return value


def retain_result(store, *, epoch, row, result):
    from gateway.session_authority import admission_row
    return admission_row(store.admissions.settle(epoch=epoch, admission_id=row['admission_id'],
                                                 generation=row['generation'], outcome='completed',
                                                 result=_redacted(result)))


def prepare_result(row, response, outcome, result=None):
    """``(outcome, stored_result)``: the outcome the result's own flags imply and the compact,
    redacted copy settlement stores. Pure CPU work, safe off-loop and outside the stream lock."""
    if result is None:
        result = {'result': {'final_response': response or '', 'messages': []}, 'usage': {}}
    value = result['result']
    if value.get('interrupted'):
        outcome = 'interrupted'
    elif value.get('failed') or value.get('error'):
        outcome = 'failed'
    if outcome in ('failed', 'interrupted'):
        value['failed' if outcome == 'failed' else 'interrupted'] = True
        value['completed'] = False
    # Compact before redacting, so the walk covers this turn's output, not every earlier turn.
    from session_rules.results import compact_result
    return outcome, _redacted(compact_result(result, user_message=row['payload'].get('text')))


def finish_result(store, *, epoch, row, response, outcome, result=None, prepared=None, transfers=None):
    """Delivery failure cannot rewrite an already committed execution outcome.

    `store` is the profile's storage interface handle.
    `result` is the exact structured result captured in-process; the managed
    worker path commits its own before this runs and is read back here.
    `prepared` is ``prepare_result``'s output computed before the caller took a lock.
    `transfers` are the queued steers handed to this claim; they settle in the same write.
    """
    from gateway.session_authority import admission_row
    from persistence.authority.admissions import TurnBoundary
    current = store.admissions.settled_result(admission_id=row['admission_id'], epoch=epoch,
                                              generation=row['generation'])
    if current.result is not None:
        # A retry that reads the committed row back publishes the notice that write committed, derived
        # from DURABLE state only (the stored result's own cause, the durable row, the owed-redelivery
        # marker), never from this call's capture, which may differ or be missing (MR-NOTICE-05).
        settled = admission_row(current.record)
        settled['owner_stop_notice'] = committed_owner_stop_notice(
            settled, current.result, owed=store.admissions.owes_redelivery(admission_id=row['admission_id']))
        return settled, current.result['result'].get('final_response') or ''
    outcome, stored = prepared or prepare_result(row, response, outcome, result)
    # A turn the owner's restart/stop interrupted: its reason commits as a Hermes transcript notice
    # in this same write, so a viewer that reconnects after the restart reads why (#134889 GW-21);
    # the live ``message.complete.warning`` carries the same copy. A retry that finds the row
    # terminal returns above, so the notice is written once.
    # A gateway-owned refusal (a message typed into a cron session) commits its explanation and
    # error card as the transcript's failed-turn boundary in this same write too: the admission
    # result is not history, so a reopened chat would otherwise show nothing about the refusal.
    from gateway.session_message_redelivery import owner_stop_cause, redelivery_notice
    from gateway.session_settlement_recovery import gateway_refusal_boundary, owner_stop_notice
    notice = stop_notice = owner_stop_notice(result, outcome, row)
    display_metadata = None
    if notice is None and (refusal := gateway_refusal_boundary(result, outcome)) is not None:
        notice, display_metadata = refusal
    # A person's message whose turn the owner's stop cut short before any tool step runs again at the next
    # owner (at least once): the settlement decides that in its own write (the store owes the redelivery
    # when the turn is redeliverable) and the boundary then says so.
    owner_stopped = owner_stop_cause(notice)
    boundary = None if notice is None else TurnBoundary(
        notice=notice, replace_after=row.get('transcript_mark'), display_metadata=display_metadata,
        redelivery_notice=redelivery_notice(notice) if owner_stopped else None)
    settled = store.admissions.settle(epoch=epoch, admission_id=row['admission_id'], generation=row['generation'],
                                      outcome=outcome, result=stored, transfers=transfers, boundary=boundary)
    settled = admission_row(settled)
    # The live warning of this settlement: the owner-stop decision committed above, else the owner-stop copy
    # (automation) or None. A refusal's notice is a transcript boundary only, never the live warning. The
    # transcript boundary and the live warning (``_publish_completion`` reads ``settled['owner_stop_notice']``)
    # say the same.
    if owner_stopped:
        try:
            if store.admissions.owes_redelivery(admission_id=row['admission_id']):
                stop_notice = redelivery_notice(notice)
        except Exception:
            # The settlement committed; only its decision could not be read back. Never claim the turn will
            # not run again.
            import logging
            from gateway.session_settlement_recovery import unconfirmed_notice
            logging.getLogger(__name__).exception('Redelivery decision of admission %s could not be read',
                                                  row['admission_id'])
            stop_notice = unconfirmed_notice(stop_notice)
    settled['owner_stop_notice'] = stop_notice
    return settled, response


def committed_owner_stop_notice(current, stored_result, *, owed=False):
    """The live notice a committed settlement made, from durable state: the stored result's interrupt cause and
    the durable row (``owner_stop_notice``), then ``owed``, whether this settlement's owed-redelivery marker
    is still in the store (``admissions.owes_redelivery``): an owed owner-stop turn says it runs again."""
    from gateway.session_message_redelivery import owner_stop_cause, redelivery_notice
    from gateway.session_settlement_recovery import owner_stop_notice
    import json
    durable_row = dict(current)
    if 'payload' not in durable_row and durable_row.get('payload_json'):
        durable_row['payload'] = json.loads(durable_row['payload_json'])
    stop = owner_stop_notice(stored_result, current['outcome'], durable_row)
    if owed and owner_stop_cause(stop):
        return redelivery_notice(stop)
    return stop


def admission_result(store, admission_id, *, persistence=None):
    """The stored result of a terminal admission, else None. *store* is the profile's storage interface
    handle (*persistence*, when given, is used instead); a caller that passes only its ``state.db`` has
    no handle to read through: ``StoreUnavailable``."""
    store = persistence if persistence is not None else store
    if not hasattr(store, 'admissions'):
        from persistence.core.errors import StoreUnavailable
        raise StoreUnavailable('no storage interface handle for the admission result')
    saved = store.admissions.settled_result(admission_id=admission_id)
    return None if saved is None else saved.result
