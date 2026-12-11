"""Retry a route read before committing a producer admission."""
import asyncio

from persistence.core.errors import AuthorityRefusal
from tools.bot_failure_reasons import UNKNOWN_ADMISSION_OWNER


class RouteAdvanced(AuthorityRefusal):
    def __init__(self):
        super().__init__('session_busy', field='route')


class OwnerReadAdvanced(RouteAdvanced):
    """A profile read lost its durable version before the ownership decision finished."""


class UnknownAdmissionOwner(AuthorityRefusal):
    """A derived retry needs a fresh delivery when the original epoch was never recorded."""

    def __init__(self):
        super().__init__(UNKNOWN_ADMISSION_OWNER, field='admitted_target')


class DifferentRouteOwner(AuthorityRefusal):
    """Durable evidence identifies another owner on the still-current route."""

    def __init__(self):
        super().__init__('admission_conflict', field='route')


async def read_stable_route(read, *args, advanced=RouteAdvanced):
    """Re-resolve the route and verify ownership before using an invalidated binding, lineage or envelope.
    Exhaustion before admission leaves the ID retryable; only a verified different owner settles its refusal.
    """
    for delay in (0.01, 0.02):
        try:
            return await read(*args)
        except advanced:
            await asyncio.sleep(delay)
    return await read(*args)


async def read_owner_version(read, *args):
    """Repeat only a read invalidated by a concurrent commit, off the owner loop."""
    return await read_stable_route(asyncio.to_thread, read, *args, advanced=OwnerReadAdvanced)
