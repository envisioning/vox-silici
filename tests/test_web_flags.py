"""The CLI flags each subscription adapter sends for closed-book and web-enabled runs."""

import subprocess
import unittest
from unittest import mock

from voxsilici import adapters


def _capture(run_fn, allow_web):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    with mock.patch("voxsilici.adapters.find_binary", return_value="/bin/tool"), mock.patch("voxsilici.adapters._run_group", fake_run):
        run_fn("prompt", None, 30, allow_web=allow_web)
    return seen["cmd"]


class WebFlagsTest(unittest.TestCase):
    def test_claude_closed_book_has_no_tools(self):
        cmd = _capture(adapters._run_claude, False)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertNotIn("--allowedTools", cmd)

    def test_claude_web_gets_only_web_tools(self):
        cmd = _capture(adapters._run_claude, True)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "WebSearch,WebFetch")
        self.assertEqual(cmd[cmd.index("--allowedTools") + 1], "WebSearch,WebFetch")
        self.assertIn("--strict-mcp-config", cmd)

    def test_codex_web_modes(self):
        self.assertIn('web_search="disabled"', _capture(adapters._run_codex, False))
        self.assertIn('web_search="live"', _capture(adapters._run_codex, True))

    def test_codex_never_asks_for_approval(self):
        self.assertIn('approval_policy="never"', _capture(adapters._run_codex, False))


if __name__ == "__main__":
    unittest.main()
