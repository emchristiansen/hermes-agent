"""The placement offered to a Kanban worker choosing a new Muninn cockpit."""
import json
import re
import subprocess

ORDINARY = '/home/eric/cockpits'
NATIVE = '/home/eric/cockpits/native'
ROOT_ENV = 'COCKPIT_NEW_MUNINN_ROOT'
ERROR_ENV = 'COCKPIT_PLACEMENT_ERROR'


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('cockpit placement returned a duplicate field')
    return obj


def _read(*args):
    result = subprocess.run(['cockpit', *args], text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f'cockpit {" ".join(args)} exited {result.returncode}: {result.stderr.strip()}')
    return result.stdout


def new_muninn_root():
    help_text = _read('--help')
    commands = re.search(r'^Commands:[ \t]*\n(.*?)^Options:', help_text, re.MULTILINE | re.DOTALL)
    if commands is None:
        raise ValueError('cockpit --help has no complete command list')
    names = {line.split()[0] for line in commands[1].splitlines() if line.split()}
    if not {'create', 'add'} <= names:
        raise ValueError('cockpit --help did not list the cockpit create and add commands')
    if 'close-owned' not in names:
        raise ValueError('cockpit cannot close worker-owned checkouts: missing close-owned command')
    if 'placement' not in names:
        return ORDINARY
    answer = json.loads(_read('placement'), object_pairs_hook=_unique_object)
    for backend, root in (('ordinary', ORDINARY), ('native-zfs', NATIVE)):
        if answer == {'backend': backend, 'root': root}:
            return root
    raise ValueError(f'unsupported cockpit placement result: {answer!r}')


def worker_env():
    try:
        return {ROOT_ENV: new_muninn_root()}
    except (OSError, ValueError) as exc:
        # A placement failure leaves the new Muninn root unset; the assigned workspace remains usable.
        return {ERROR_ENV: str(exc)}


def worker_context(env):
    muninn = env.get(ROOT_ENV) or f'unavailable ({env[ERROR_ENV]})'
    return (f'Root for a newly chosen muninnai/muninn cockpit: {muninn}\n'
            f'Root for newly chosen cockpits in other repositories: {ORDINARY}')
