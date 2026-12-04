"""Tests for the HTTP (Anthropic-compatible) adapter, the workspace paths and the MCP server."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from voxsilici import mcp, paths
from voxsilici.adapters import OPINION_CONTRACT, invoke_model, parse_model_spec


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


GOOD = {
    "distribution": {"strongly_oppose": 0.1, "oppose": 0.2, "neutral": 0.2, "support": 0.3, "strongly_support": 0.2},
    "salience": 0.6,
    "primary_frames": ["economic_security"],
    "top_for": ["a"],
    "top_against": ["b"],
    "tipping_point": "c",
    "uncertainty_note": "d",
}


class TestHttpAdapter(unittest.TestCase):
    def test_minimax_tool_call_is_unwrapped(self) -> None:
        body = {
            "model": "MiniMax-M4",
            "content": [{"type": "thinking", "thinking": "..."}, {"type": "tool_use", "name": "respond", "input": GOOD}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        sent = {}

        def fake_urlopen(req, timeout):
            sent["url"] = req.full_url
            sent["body"] = json.loads(req.data)
            return _FakeResponse(json.dumps(body).encode())

        with mock.patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"}), \
                mock.patch("urllib.request.urlopen", fake_urlopen):
            res = invoke_model(parse_model_spec("minimax"), "prompt", contract=OPINION_CONTRACT)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.resolved_model, "MiniMax-M4")
        self.assertEqual(sent["url"], "https://api.minimax.io/anthropic/v1/messages")
        self.assertEqual(sent["body"]["model"], "MiniMax-M4")
        self.assertEqual(sent["body"]["tool_choice"], {"type": "tool", "name": "respond"})
        self.assertNotIn("test-key", res.raw_text)

    def test_missing_key_fails_closed(self) -> None:
        with mock.patch.dict(os.environ, {"MINIMAX_API_KEY": ""}), \
                mock.patch("voxsilici.adapters._http_api_key", return_value=None):
            res = invoke_model(parse_model_spec("minimax:MiniMax-M4"), "prompt")
        self.assertFalse(res.ok)
        self.assertIn("No API key", res.error or "")


class TestWorkspaceAndMcp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"VOX_HOME": self.tmp.name})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def call(self, name: str, args: dict | None = None) -> dict:
        reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})
        assert reply is not None
        self.assertFalse(reply["result"]["isError"], reply["result"]["content"][0]["text"])
        return json.loads(reply["result"]["content"][0]["text"])

    def test_workspace_shadows_examples(self) -> None:
        self.assertEqual(paths.resolve_study("rate_example").parent, paths.EXAMPLES_DIR / "studies")
        own = Path(self.tmp.name) / "studies"
        own.mkdir()
        (own / "rate_example.toml").write_text((paths.EXAMPLES_DIR / "studies" / "rate_example.toml").read_text())
        self.assertEqual(paths.resolve_study("rate_example").parent, own.resolve())

    def test_initialize_and_list(self) -> None:
        init = mcp.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        assert init is not None
        self.assertEqual(init["result"]["serverInfo"]["name"], "vox-silici")
        tools = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tools is not None
        names = {t["name"] for t in tools["result"]["tools"]}
        self.assertTrue({"doctor", "run_study", "run_status", "get_run", "calibrate"} <= names)
        self.assertIsNone(mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        inputs = self.call("list_inputs")
        self.assertIn("rate_example", [s["name"] for s in inputs["studies"]])

    def test_run_study_job_with_mocks(self) -> None:
        job = self.call("run_study", {"study": "rate_example", "models": ["mock:claude", "mock:gemini"]})
        deadline = time.time() + 60
        status = self.call("run_status", {"job_id": job["job_id"]})
        while status["state"] == "running" and time.time() < deadline:
            time.sleep(0.2)
            status = self.call("run_status", {"job_id": job["job_id"]})
        self.assertEqual(status["state"], "done", status)
        self.assertTrue(status["run_dir"].startswith(str(Path(self.tmp.name).resolve())))
        runs = self.call("list_runs", {"kind": "rate"})["runs"]
        self.assertEqual(runs[0]["run_id"], status["run_id"])
        analysis = json.loads(self.call("get_run", {"run": status["run_id"]})["analysis"])
        self.assertEqual(analysis["kind"], "rate")


if __name__ == "__main__":
    unittest.main()
