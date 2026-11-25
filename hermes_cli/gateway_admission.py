"""Gateway CLI admission before supervisor handoff, attach or replacement."""
import os

from gateway.installation_admission import admitted_cli_startup


@admitted_cli_startup
def run_command(args):
    from hermes_cli import gateway
    if gateway._maybe_redirect_run_to_s6_supervision(args):
        return
    if getattr(args, "external_supervisor", False):
        os.environ[gateway.EXTERNAL_GATEWAY_SUPERVISOR_ENV] = "1"
    gateway.run_gateway(
        getattr(args, "verbose", 0), quiet=getattr(args, "quiet", False),
        replace=getattr(args, "replace", False), force=getattr(args, "force", False),
        idle_exit=getattr(args, "idle_exit", False),
    )
