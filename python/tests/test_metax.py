"""The MetaX side of the adapter, without a GPU: the replay binary's
contract as the worker and the plugin call it, through a stand-in binary
that answers the JSON rows docs/metax.md defines, and the worker's dispatch
(AMD's libkfdreplay path untouched when $WARMCTL_METAX_REPLAY is unset)."""
import os
import signal
import sys
import tempfile
import unittest
from unittest import mock

from warmctl_vllm import metax, plugin
from warmctl_vllm.worker import Extension

# A stand-in replay binary: answers the rows the contract defines, and can
# refuse or fail with a reason on stderr, controlled by FAKE_METAX_* env.
FAKE_REPLAY = '''#!/usr/bin/env python3
import json, os, sys
op, pid = sys.argv[1], sys.argv[2]
if op == "checkpoint":
    if os.environ.get("FAKE_METAX_REFUSE") == "1":
        sys.stderr.write("REFUSE: queue 3 is busy\\n")
        sys.exit(1)
    print(json.dumps({"state": "checkpointed_cold",
                      "version": os.environ.get("FAKE_METAX_VERSION", ""),
                      "seconds": 0.5,
                      "max_wptr": int(os.environ.get("FAKE_METAX_MAX_WPTR", "41467"))}))
elif op == "restore":
    if os.environ.get("FAKE_METAX_FAIL_RESTORE") == "1":
        sys.stderr.write("queue 3: fast-forward stalled\\n")
        sys.exit(1)
    print(json.dumps({"state": "restored",
                      "version": os.environ.get("FAKE_METAX_VERSION", ""),
                      "seconds": 0.25}))
else:
    sys.stderr.write("unknown operation %s\\n" % op)
    sys.exit(2)
'''


class Rank(Extension):
    def __init__(self, rank=0):
        self.rank = rank

    def _warmctl_rank(self):
        return self.rank


class MetaxTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.bin = os.path.join(self.dir, 'replay')
        with open(self.bin, 'w') as f:
            f.write(FAKE_REPLAY)
        os.chmod(self.bin, 0o755)
        patcher = mock.patch.dict(os.environ, {metax.ENV: self.bin}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cold_cycle(self):
        out = metax.checkpoint(0, os.getpid())
        self.assertEqual((out['state'], out['rank'], out['pid'], out['max_wptr']),
                         ('checkpointed_cold', 0, os.getpid(), 41467))
        self.assertGreater(out['seconds'], 0)
        out = metax.restore(0, os.getpid())
        self.assertEqual((out['state'], out['rank'], out['pid']), ('restored', 0, os.getpid()))
        self.assertGreater(out['seconds'], 0)
        st = metax.state(0)
        self.assertEqual((st['rank'], st['loaded'], st['binary']), (0, True, self.bin))

    def test_max_wptr_comes_from_the_binary(self):
        with mock.patch.dict(os.environ, {'FAKE_METAX_MAX_WPTR': '7'}, clear=False):
            out = metax.checkpoint(0, os.getpid())
        self.assertEqual(out['max_wptr'], 7)

    def test_absent_binary_is_loud(self):
        with mock.patch.dict(os.environ, {metax.ENV: os.path.join(self.dir, 'missing')}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'not present'):
                metax.checkpoint(0, os.getpid())
            self.assertEqual(metax.state(0)['loaded'], False)

    def test_refusal_surfaces_the_reason(self):
        with mock.patch.dict(os.environ, {'FAKE_METAX_REFUSE': '1'}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE: queue 3 is busy'):
                metax.checkpoint(0, os.getpid())

    def test_failed_restore_surfaces_the_reason(self):
        with mock.patch.dict(os.environ, {'FAKE_METAX_FAIL_RESTORE': '1'}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'fast-forward stalled'):
                metax.restore(0, os.getpid())

    def test_nonzero_exit_without_stderr_is_loud(self):
        bad = os.path.join(self.dir, 'bad')
        with open(bad, 'w') as f:
            f.write('#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n')
        os.chmod(bad, 0o755)
        with mock.patch.dict(os.environ, {metax.ENV: bad}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'exit 3'):
                metax.checkpoint(0, os.getpid())

    def test_garbage_stdout_is_loud(self):
        bad = os.path.join(self.dir, 'garbage')
        with open(bad, 'w') as f:
            f.write('#!/usr/bin/env python3\nprint("not json")\n')
        os.chmod(bad, 0o755)
        with mock.patch.dict(os.environ, {metax.ENV: bad}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'no JSON row'):
                metax.checkpoint(0, os.getpid())

    def test_version_mismatch(self):
        with mock.patch.dict(os.environ, {'FAKE_METAX_VERSION': '0.2.0'}, clear=False):
            with self.assertRaisesRegex(ValueError, "warmctl expects '0.1.0'"):
                metax.checkpoint(0, os.getpid(), version='0.1.0')

    def test_wrong_state_is_refused(self):
        bad = os.path.join(self.dir, 'odd')
        with open(bad, 'w') as f:
            f.write('#!/usr/bin/env python3\nprint(\'{"state": "running"}\')\n')
        os.chmod(bad, 0o755)
        with mock.patch.dict(os.environ, {metax.ENV: bad}, clear=False):
            with self.assertRaisesRegex(ValueError, 'checkpointed_cold'):
                metax.checkpoint(0, os.getpid())

    def test_worker_dispatches_to_the_binary(self):
        # On a MetaX engine the worker runs the replay binary; AMD's kfdr
        # path is not touched.
        out = Rank(0).warmctl_gpu_checkpoint(version='')
        self.assertEqual(out['state'], 'checkpointed_cold')
        out = Rank(0).warmctl_gpu_restore(version='')
        self.assertEqual(out['state'], 'restored')

    def test_worker_state(self):
        self.assertEqual(Rank(0).warmctl_gpu_state()['loaded'], True)


class PluginMetaXTest(unittest.TestCase):
    """Processes other than the workers checkpoint and restore their GPU
    state on the agent's signals, through the replay binary."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.bin = os.path.join(self.dir, 'replay')
        with open(self.bin, 'w') as f:
            f.write(FAKE_REPLAY)
        os.chmod(self.bin, 0o755)
        metax._plugin_checkpointed = False
        plugin._checkpointed = False
        self.addCleanup(setattr, metax, '_plugin_checkpointed', False)
        self.addCleanup(setattr, plugin, '_checkpointed', False)

    def env(self, **kw):
        base = {metax.ENV: self.bin, plugin.METAX_ENV: os.path.join(self.dir, 'status')}
        base.update(kw)
        return mock.patch.dict(os.environ, base, clear=False)

    def test_cycle(self):
        with self.env():
            self.assertEqual(plugin.checkpoint(), 'checkpointed')
            self.assertEqual(plugin.restore(), 'restored')

    def test_a_process_the_signal_did_not_checkpoint_skips(self):
        # A worker: the host restores it through the engine.
        with self.env():
            self.assertEqual(plugin.restore(), 'skipped')

    def test_refusal_and_failure_carry_the_reason(self):
        with self.env(FAKE_METAX_REFUSE='1'):
            self.assertIn('REFUSE: queue 3 is busy', plugin.checkpoint())
        with self.env(FAKE_METAX_FAIL_RESTORE='1'):
            # The checkpoint succeeds; the restore's binary run fails.
            self.assertEqual(plugin.checkpoint(), 'checkpointed')
            self.assertIn('fast-forward stalled', plugin.restore())

    def test_register_needs_a_status_directory(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            self.assertFalse(plugin.register())
        with self.env():
            self.assertTrue(plugin.register())

    def test_without_the_metax_env_the_kfdr_path_answers(self):
        # The AMD path is untouched: no MetaX status directory, libkfdreplay.
        with mock.patch.dict('os.environ', {}, clear=True):
            with mock.patch.object(plugin.kfdr.ctypes, 'CDLL', lambda name: object()):
                self.assertIn('not loaded', plugin.checkpoint())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'real-time signals are Linux\'s')
    def test_signals_report_to_the_status_directory(self):
        status = os.path.join(self.dir, 'status')
        with self.env():
            old = signal.getsignal(plugin.CHECKPOINT_SIGNAL), signal.getsignal(plugin.RESTORE_SIGNAL)
            try:
                self.assertTrue(plugin.register())
                os.kill(os.getpid(), plugin.CHECKPOINT_SIGNAL)
                with open(os.path.join(status, str(os.getpid()))) as f:
                    self.assertEqual(f.read(), 'checkpointed\n')
                os.kill(os.getpid(), plugin.RESTORE_SIGNAL)
                with open(os.path.join(status, str(os.getpid()))) as f:
                    self.assertEqual(f.read(), 'restored\n')
            finally:
                signal.signal(plugin.CHECKPOINT_SIGNAL, old[0])
                signal.signal(plugin.RESTORE_SIGNAL, old[1])


class MetaXRuntimeNameTest(unittest.TestCase):
    def test_metax_runtime(self):
        from warmctl_vllm import worker

        # A plain /opt/maca directory reports nothing; a +metax torch does.
        with mock.patch('warmctl_vllm.worker.os.path.realpath', lambda p: '/opt/maca'):
            with mock.patch.dict(sys.modules, {'torch': mock.Mock(__version__='2.10.0+metax.3.9.1.6')}):
                self.assertEqual(worker.metax_runtime(), 'torch 2.10.0+metax.3.9.1.6')
        with mock.patch('warmctl_vllm.worker.os.path.realpath', lambda p: '/opt/maca-3.8.2.6'):
            with mock.patch.dict(sys.modules, {'torch': mock.Mock(__version__='2.10.0+metax')}):
                self.assertEqual(worker.metax_runtime(), 'maca 3.8.2.6')


if __name__ == '__main__':
    unittest.main()
