"""The ordinary daemon with the legacy Bot-ticket rescan window at zero.

The fork (415d766e27) skips ``_migrate``'s whole-mailbox scan on a delivery while this home's last scan, younger than
``_LEGACY_RESCAN_SECONDS``, found nothing to migrate; a ticket a foreign process drops after that scan is migrated by
the first delivery once the window ends. bot_authority_peer drops its legacy tickets right after a clean scan, so the
window is zero here: the migration itself is unchanged and still asserted."""
import runpy

import gateway.session_bot as session_bot

session_bot._LEGACY_RESCAN_SECONDS = 0
runpy.run_module('gateway.run', run_name='__main__')
