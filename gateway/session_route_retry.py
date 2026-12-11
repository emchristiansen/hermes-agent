"""Retry a route read before committing a producer admission."""
import asyncio

from persistence.core.errors import AuthorityRefusal


class RouteAdvanced(AuthorityRefusal):
    def __init__(self):
        super().__init__('session_busy', field='route')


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
