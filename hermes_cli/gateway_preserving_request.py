"""Explicit, single-request client for a continuity-preserving gateway pause."""


def request_preserving_pause(_args=None) -> None:
    """Request admission only; never escalate or retry an ambiguous response."""
    from gateway.control_socket import identify_gateway, pause_gateway_preserving_active
    from hermes_constants import get_process_hermes_home

    home = get_process_hermes_home()
    identity = identify_gateway(home)
    pid = identity.get("pid") if identity else None
    started = identity.get("start_time") if identity else None
    if type(pid) is not int or pid <= 0 or type(started) is not int:
        print("Gateway identity is unknown; no pause request was sent.")
        raise SystemExit(1)
    reply = pause_gateway_preserving_active(home, expected_pid=pid, expected_start_time=started)
    if (reply and reply.get("pausing") is True and reply.get("pid") == pid
            and isinstance(reply.get("attempt_id"), str) and reply["attempt_id"]):
        print(f"Preserving pause request admitted (attempt {reply['attempt_id']}, PID {pid}).")
        print("Admission is not proof of exit, restart or completion; inspect the gateway separately.")
        return
    if reply and reply.get("request_outcome") == "identity_mismatch":
        print("Gateway identity changed; the preserving pause was refused.")
        raise SystemExit(1)
    print("Preserving pause outcome is unknown or not admitted; it may still execute.")
    print("Do not retry or force a stop without reconciling the original request.")
    raise SystemExit(1)
