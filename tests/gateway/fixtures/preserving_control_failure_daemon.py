"""Raise after a partial effect during a real preserving-control handoff."""
import runpy

from gateway.run_shutdown import GatewayShutdownMixin


def fail_request(self, **_kwargs):
    self._draining = True
    raise OSError("injected partial request failure")


GatewayShutdownMixin.request_restart = fail_request
runpy.run_module("gateway.run", run_name="__main__")
