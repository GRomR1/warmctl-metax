"""warmctl's vLLM general plugin (entry point vllm.general_plugins), loaded by
vLLM in every process of the engine: the API server, the engine core and the
workers.

On AMD and MetaX, processes other than the workers initialize the GPU
runtime too: vLLM 0.33's API server and engine core import kernels that
probe the GPU (aiter, Triton's AMD target, flash-linear-attention; on MetaX
the MACA runtime). Their runtime then holds the devices, which a snapshot
must release. The workers checkpoint their GPU state when the host asks them
through the engine (worker.py); this plugin lets every other process do the
same on a signal from warmctl's agent:

  CHECKPOINT_SIGNAL   checkpoint this process's GPU state, then "checkpointed"
  RESTORE_SIGNAL      restore a process the signal checkpointed, then
                      "restored"; any other process answers "skipped"

each written to <$WARMCTL_KFDR_STATUS>/<pid> on AMD, or
<$WARMCTL_METAX_STATUS>/<pid> on MetaX ("error: <reason>" on failure). The
constants match internal/rocm/signal.go and internal/metax/proc.go. Without
either status directory, which warmctl sets only for AMD and MetaX engines,
the plugin does nothing."""
from __future__ import annotations

import os
import signal
import sys

from . import kfdr, metax

# SIGRTMIN+6 and SIGRTMIN+7 of glibc.
CHECKPOINT_SIGNAL = 40
RESTORE_SIGNAL = 41
STATUS_ENV = 'WARMCTL_KFDR_STATUS'
METAX_ENV = 'WARMCTL_METAX_STATUS'

_checkpointed = False


def register():
    """vLLM calls this once per process, before the engine starts."""
    if not (os.environ.get(STATUS_ENV) or os.environ.get(METAX_ENV)):
        return False
    try:
        signal.signal(CHECKPOINT_SIGNAL, _on_checkpoint)
        signal.signal(RESTORE_SIGNAL, _on_restore)
    except ValueError:
        # Not the main thread: this process cannot be asked.
        return False
    return True


def _report(state):
    directory = os.environ.get(STATUS_ENV) or os.environ.get(METAX_ENV) or ''
    name = os.path.join(directory, str(os.getpid()))
    try:
        os.makedirs(directory, exist_ok=True)
        with open(name + '.tmp', 'w') as f:
            f.write(state + '\n')
        os.replace(name + '.tmp', name)
    except OSError as e:
        sys.stderr.write('warmctl: cannot report GPU state %r to %s: %s\n' % (state, name, e))


def _metax():
    """A MetaX engine: the plugin runs the replay binary (metax) instead of
    libkfdreplay."""
    return os.environ.get(METAX_ENV, '') != ''


def checkpoint(lib=None):
    """Cold checkpoint of this process's GPU state; the status to report."""
    global _checkpointed
    if _metax():
        state = metax.plugin_checkpoint()
        if state == 'checkpointed':
            _checkpointed = True
        return state
    lib = lib if lib is not None else kfdr.Library()
    if not lib.loaded:
        return 'error: libkfdreplay is not loaded in process %d' % os.getpid()
    state = lib.state()
    if state != 'running':
        return 'error: libkfdreplay is %s, not running' % state
    if lib.checkpoint() != 0:
        return 'error: ' + (lib.last_error() or 'refused, no reason given')
    _checkpointed = True
    return 'checkpointed'


def restore(lib=None):
    """Replay this process's GPU state if the signal checkpointed it."""
    global _checkpointed
    if not _checkpointed:
        return 'skipped'
    if _metax():
        state = metax.plugin_restore()
        if state == 'restored':
            _checkpointed = False
        return state
    lib = lib if lib is not None else kfdr.Library()
    if lib.restore() != 0:
        return 'error: ' + (lib.last_error() or 'no reason given') + '; this process cannot use the GPU'
    _checkpointed = False
    return 'restored'


def _on_checkpoint(signum, frame):
    _report(checkpoint())


def _on_restore(signum, frame):
    _report(restore())
