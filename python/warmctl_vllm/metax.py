"""The MetaX GPU-state mechanism as a worker and the plugin call it: a
replay binary (named by $WARMCTL_METAX_REPLAY, which warmctl sets for MetaX
engines from the snapshot's recorded path) moves this process's GPU state.

The binary's contract (docs/metax.md, internal/metax/lib.go):

  <binary> checkpoint <pid>   dump <pid>'s GPU state to host memory; print
                              one JSON line to stdout and exit 0, or exit
                              non-zero with the reason on stderr.
  <binary> restore <pid>      replay it, the same shape.

A checkpoint answers {"state": "checkpointed_cold", "version": ...,
"seconds": ..., "max_wptr": ...}; a restore {"state": "restored",
"version": ..., "seconds": ...}. The dumped state must live under a tree
the snapshot carries (the process's own host memory, or $WARMCTL_METAX_STATE
under /workspace).

Nothing is preloaded or linked, as libkfdreplay is on AMD: the worker runs
the binary itself, so an absent or failing binary fails the checkpoint
loudly, never a silent no-op."""
from __future__ import annotations

import json
import os
import subprocess
import time

from .primitives import require

# The environment variable warmctl sets for MetaX engines from the
# snapshot's recorded replay binary (the manifest's process.gpu_lib.path);
# a research build overrides it. Matches internal/metax/lib.go.
ENV = 'WARMCTL_METAX_REPLAY'
# Where the binary is when the env is unset: the pinned release's, pending
# the environment session's release layout (TODO-METAX).
DEFAULT = '/opt/warmctl/metax/replay'
# One process's dump can take minutes on a big engine.
TIMEOUT = 30 * 60


def active():
    """A MetaX engine (warmctl set the env); NVIDIA and AMD engines never
    have it, so the worker keeps AMD's libkfdreplay path untouched."""
    return os.environ.get(ENV, '') != ''


def binary():
    """The replay binary: $WARMCTL_METAX_REPLAY, else the default path.
    Raises when neither is a file: the checkpoint must fail loudly, never
    pass as a no-op."""
    path = os.environ.get(ENV, '') or DEFAULT
    if not os.path.isfile(path):
        raise RuntimeError('the MetaX replay binary %s is not present (set %s): this engine cannot checkpoint or '
                           'restore its GPU state' % (path, ENV))
    return path


def _run(operation, pid, version):
    """Run the replay binary for one process and return its JSON row."""
    path = binary()
    started = time.monotonic()
    try:
        proc = subprocess.run([path, operation, str(pid)], capture_output=True, text=True, timeout=TIMEOUT)
    except OSError as e:
        raise RuntimeError('could not run the MetaX replay binary %s: %s' % (path, e)) from None
    except subprocess.TimeoutExpired:
        raise RuntimeError('the MetaX replay binary %s did not finish %s in %.0fs'
                           % (path, operation, TIMEOUT)) from None
    if proc.returncode != 0:
        reason = (proc.stderr or proc.stdout or '').strip()
        raise RuntimeError('the MetaX replay binary %s could not %s this process (exit %d)%s'
                           % (path, operation, proc.returncode, ': ' + reason if reason else ''))
    try:
        row = json.loads(proc.stdout)
    except ValueError as e:
        raise RuntimeError('the MetaX replay binary %s printed no JSON row: %s (stdout: %r)'
                           % (path, e, proc.stdout[:200])) from None
    require(isinstance(row, dict) and isinstance(row.get('state'), str),
            'the MetaX replay binary %s answered %r, want a row with "state"' % (path, row))
    require(not version or row.get('version', '') == version,
            'this process runs the MetaX replay mechanism %r, warmctl expects %r' % (row.get('version', ''), version))
    row['seconds'] = row.get('seconds', time.monotonic() - started)
    return row


def checkpoint(rank, pid, version=''):
    """Cold checkpoint of this worker's GPU state, on the sleeping engine:
    GPU memory dumped to host memory, the devices released, so that
    DMTCP can snapshot the process. The per-worker row matches AMD's."""
    row = _run('checkpoint', pid, version)
    require(row['state'] == 'checkpointed_cold',
            'the MetaX replay binary is %s after the checkpoint, want checkpointed_cold' % row['state'])
    return {'rank': rank, 'pid': pid, 'version': row.get('version', ''), 'state': row['state'],
            'seconds': row['seconds'], 'max_wptr': int(row.get('max_wptr', 0))}


def restore(rank, pid, version=''):
    """Replay this restored worker's GPU state, before anything uses the
    GPU (the engine is still asleep)."""
    row = _run('restore', pid, version)
    require(row['state'] == 'restored',
            'the MetaX replay binary is %s after the restore, want restored' % row['state'])
    return {'rank': rank, 'pid': pid, 'version': row.get('version', ''), 'state': row['state'],
            'seconds': row['seconds']}


def state(rank):
    """What a worker reports of the mechanism, as warmctl_gpu_state."""
    try:
        path = binary()
    except RuntimeError as e:
        return {'rank': rank, 'loaded': False, 'binary': '', 'error': str(e)}
    return {'rank': rank, 'loaded': True, 'binary': path, 'version': ''}


# The plugin's protocol for the engine's other processes: whether the
# signal checkpointed this one, so its restore signal replays it (workers
# answer "skipped" and restore when the host asks them through the engine).
_plugin_checkpointed = False


def plugin_checkpoint():
    """Cold checkpoint of this process's GPU state, as the plugin's signal
    asks; the status to report to the agent's status directory."""
    global _plugin_checkpointed
    try:
        row = _run('checkpoint', os.getpid(), '')
    except RuntimeError as e:
        return 'error: %s' % e
    if row['state'] != 'checkpointed_cold':
        return 'error: the MetaX replay binary reports %s after the checkpoint' % row['state']
    _plugin_checkpointed = True
    return 'checkpointed'


def plugin_restore():
    """Replay this process's GPU state if the signal checkpointed it."""
    global _plugin_checkpointed
    if not _plugin_checkpointed:
        return 'skipped'
    try:
        row = _run('restore', os.getpid(), '')
    except RuntimeError as e:
        return 'error: %s; this process cannot use the GPU' % e
    if row['state'] != 'restored':
        return 'error: the MetaX replay binary reports %s after the restore' % row['state']
    _plugin_checkpointed = False
    return 'restored'
