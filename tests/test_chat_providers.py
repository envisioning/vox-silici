import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from voxsilici import adapters as a


def answer():
    result = a.invoke_model(a.parse_model_spec("mock:test"), "sample")
    data = {"model": "served-version", "choices": [{"message": {
        "content": "```json\n" + json.dumps(result.normalized) + "\n```"
    }}]}
    return io.BytesIO(json.dumps(data).encode())


def error(status, body):
    return urllib.error.HTTPError("https://example.org", status, "error", {}, io.BytesIO(body))


@patch.dict(os.environ, {"DEFTROUTER_API_KEY": "fixture"}, clear=True)
class ChatProviders(unittest.TestCase):
    def test_schema_and_model_provenance(self):
        prompt = "研究 🌱 " * 500
        with patch.object(a, "_chat_open", return_value=answer()) as send:
            result = a.invoke_model(a.parse_model_spec("deftrouter:gpt-6.3-astra"), prompt)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.resolved_model, "served-version")
        self.assertIn("json_schema", result.stderr)
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.deftrouter.com/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer fixture")
        body = json.loads(req.data)
        self.assertEqual(body["messages"][-1]["content"], prompt)
        self.assertEqual(body["response_format"]["json_schema"]["schema"], a.RESPONSE_JSON_SCHEMA)
        self.assertNotIn("tools", body)
        self.assertNotIn("fixture", repr(result))

    def test_local_prompt_after_schema_rejection(self):
        rejected = error(400, b'{"error":{"param":"response_format","code":"unsupported_value"}}')
        with patch.object(a, "_chat_open", side_effect=[rejected, answer()]) as send:
            result = a.invoke_model(a.parse_model_spec("ollama:lab:small"), "hello")
        self.assertTrue(result.ok, result.error)
        self.assertIn("prompt", result.stderr)
        req = send.call_args.args[0]
        self.assertFalse(req.has_header("Authorization"))
        body = json.loads(req.data)
        self.assertEqual(body["model"], "lab:small")
        self.assertNotIn("response_format", body)
        self.assertNotIn("tools", body)
        self.assertIn("distribution", body["messages"][0]["content"])

    def test_unrelated_errors_do_not_trigger_fallback(self):
        for status in (400, 401):
            with patch.object(a, "_chat_open", side_effect=error(status, b"fixture")) as send:
                result = a.invoke_model(a.parse_model_spec("deftrouter"), "hello")
            self.assertFalse(result.ok)
            self.assertNotIn("fixture", repr(result))
            self.assertEqual(send.call_count, 1)

    def test_custom_endpoint_and_backoff(self):
        os.environ.update(VOX_OPENAI_BASE_URL="https://example.org/prefix/v1/",
                          VOX_OPENAI_API_KEY="custom", VOX_CHAT_FORMAT="prompt")
        with patch.object(a, "_chat_open", side_effect=[error(429, b""), answer()]) as send, \
                patch.object(a.time, "sleep") as sleep:
            result = a.invoke_model(a.parse_model_spec("openai-compat:lab/model"), "hi")
        self.assertTrue(result.ok, result.error)
        sleep.assert_called_once_with(a.HTTP_BACKOFF_S[0])
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.org/prefix/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer custom")
        self.assertNotIn("response_format", json.loads(req.data))

    def test_doctor_and_missing_settings(self):
        os.environ["VOX_OPENAI_BASE_URL"] = "https://example.org/v1?bad=fixture"
        with patch.object(a, "find_binary", return_value=None), patch.object(a.shutil, "which", return_value=None):
            rows = {row["provider"]: row for row in a.doctor_report()}
        self.assertTrue(rows["deftrouter"]["available"])
        self.assertFalse(rows["openrouter"]["available"])
        self.assertFalse(rows["openai-compat"]["available"])
        self.assertIn("vllm", rows)
        self.assertNotIn("fixture", repr(rows))
        with patch.object(a, "_chat_open") as send:
            for spec in ("openrouter:chat", "openai-compat:chat", "vllm"):
                result = a.invoke_model(a.parse_model_spec(spec), "test")
                self.assertFalse(result.ok)
                self.assertNotIn("fixture", repr(result))
        send.assert_not_called()
