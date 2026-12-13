"""A model call that hangs is killed with its children at the timeout (issue #20)."""

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from voxsilici import adapters


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


class RunGroupTimeoutTest(unittest.TestCase):
    def test_timeout_kills_the_child_and_its_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "grandchild.pid"
            # The "model" starts a grandchild that holds the output pipes open, then waits.
            script = f"sleep 60 & echo $! > {pidfile}; wait"
            t0 = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                adapters._run_group(["sh", "-c", script], input="prompt", timeout=1)
            self.assertLess(time.monotonic() - t0, 10)
            grandchild = int(pidfile.read_text().strip())
            time.sleep(0.2)
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild, 0)

    def test_normal_call_returns_output(self):
        proc = adapters._run_group(["sh", "-c", "cat; echo err >&2"], input="hello", timeout=5)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "hello")
        self.assertEqual(proc.stderr.strip(), "err")


class AdapterTimeoutTest(unittest.TestCase):
    def test_hung_codex_is_recorded_as_a_timeout_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / "codex"
            tool.write_text("#!/bin/sh\nsleep 60 &\nwait\n")
            tool.chmod(0o755)
            t0 = time.monotonic()
            with mock.patch("voxsilici.adapters.find_binary", return_value=str(tool)):
                result = adapters.invoke_model(adapters.parse_model_spec("codex"), "prompt", timeout_s=1)
            self.assertFalse(result.ok)
            self.assertIn("timed out", result.error)
            self.assertLess(time.monotonic() - t0, 10)


if __name__ == "__main__":
    unittest.main()
