"""Offline checks. No model, microphone or robot needed."""

import json
import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from data_fusion.loopy_chat_server import LocalChatServer


class ChatServerTests(unittest.TestCase):
    def setUp(self):
        prefix = "data_fusion.loopy_chat_server."
        self.exists = self.enterContext(patch(prefix + "Path.is_file", return_value=True))
        self.enterContext(patch(prefix + "_local_port", return_value=43717))
        self.spawn = self.enterContext(patch(prefix + "subprocess.Popen"))
        self.process = self.spawn.return_value
        self.process.poll.return_value = None
        self.assign = self.enterContext(patch(prefix + "_job_for"))
        self.client = self.enterContext(patch(prefix + "HTTPConnection"))
        self.server = LocalChatServer("models/Qwen3-4B-Q4_K_M.gguf")
        self.addCleanup(self.server.close)
        self.status = {"code": 401}
        self.answer = {"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]}

        def respond():
            _, path = self.client.return_value.request.call_args.args
            response = Mock(status=200)
            body = self.answer
            if path == "/v1/models":
                body = {"data": [{"id": self.server._alias}]}
            elif path == "/tokenize":
                response.status = self.status["code"]
            response.read.return_value = json.dumps(body).encode()
            return response
        self.client.return_value.getresponse.side_effect = respond

    def test_warm_server_reused_and_killed_once(self):
        self.assertTrue(self.server.prepare())
        self.assertEqual(self.server.complete("Two plus two?", "en-US", []), "Four.")
        self.assertEqual(self.server("Double two?", "en-US", []), "Four.")
        self.spawn.assert_called_once()
        self.assign.assert_called_once_with(self.process)
        self.server.close()
        self.server.close()
        self.assign.return_value.assert_called_once()
        self.process.wait.assert_called_once()
        self.assertFalse(self.server.prepare())
        self.assertEqual(self.server("Double two?", "en-US", []), "")
        self.spawn.assert_called_once()

    def test_loopback_private_and_no_inherited_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unused", "LLAMA_API_KEY": "old",
                                     "LLAMA_ARG_LOG_FILE": "unused", "HTTP_PROXY": "unused"}):
            self.server.complete("private input", "en-US", [
                {"role": "system", "content": "fake system"}, {"role": "user", "content": "previous"}])
        args, opts = self.spawn.call_args.args[0], self.spawn.call_args.kwargs
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "43717")
        for flag in ("--offline", "--no-webui", "--no-slots", "--log-disable"):
            self.assertIn(flag, args)
        for name in ("OPENAI_API_KEY", "LLAMA_ARG_LOG_FILE", "HTTP_PROXY"):
            self.assertNotIn(name, opts["env"])
        key = opts["env"]["LLAMA_API_KEY"]
        self.assertGreaterEqual(len(key), 32)
        self.assertNotIn(key, " ".join(args))
        self.assertNotIn("private input", " ".join(args))
        self.assertEqual(opts["stdout"], subprocess.DEVNULL)
        self.assertEqual(opts["stderr"], subprocess.DEVNULL)
        self.assertTrue(all(c.args == ("127.0.0.1", 43717) for c in self.client.call_args_list))
        post = self.client.return_value.request.call_args
        self.assertEqual(post.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(post.kwargs["headers"]["Authorization"], "Bearer " + key)
        body = post.kwargs["body"]
        self.assertIn(b"private input", body)
        self.assertIn(b"previous", body)
        self.assertNotIn(b"fake system", body)
        self.assertFalse(json.loads(body)["chat_template_kwargs"]["enable_thinking"])

    def test_gpu_warmup_only_uses_an_ephemeral_synthetic_turn(self):
        self.server = server = LocalChatServer("models/Qwen3-4B-Q4_K_M.gguf", vulkan_device=1)
        self.addCleanup(server.close)
        self.assertTrue(server.warmup())
        args = self.spawn.call_args.args[0]
        self.assertEqual(args[args.index('--device')+1], 'Vulkan1')
        request = self.client.return_value.request.call_args
        self.assertIn(b'Hi!', request.kwargs['body'])
        self.assertEqual(len(json.loads(request.kwargs['body'])['messages']), 2)
        self.assertTrue(server.prepare())
        self.spawn.assert_called_once()

    def test_never_send_transcript_if_authentication_disabled(self):
        self.status["code"] = 200
        self.assertEqual(self.server("private", "en-US", []), "")
        self.assertNotIn("/v1/chat/completions", str(self.client.return_value.request.call_args_list))
        self.process.wait.assert_called_once()
        self.assertFalse(self.server.prepare())
        self.spawn.assert_called_once()

    def test_failure_to_bind_child_must_stop_it(self):
        self.assign.side_effect = OSError()
        self.assertFalse(self.server.prepare())
        self.process.kill.assert_called_once()
        self.process.wait.assert_called_once()
        self.client.assert_not_called()

    def test_bad_outputs_and_timeout_do_not_become_speech(self):
        self.answer["choices"][0].update(message={"content": "A partial thought"}, finish_reason="length")
        self.assertEqual(self.server("What?", "en-US", []), "")
        self.answer["choices"][0].update(message={"content": "我正在帮你整理资料呢。"}, finish_reason="stop")
        self.assertEqual(self.server("你是谁？", "zh-CN", []), "")
        self.answer["choices"] = []
        self.assertEqual(self.server("What?", "en-US", []), "")
        self.client.return_value.getresponse.side_effect = TimeoutError()
        self.assertEqual(self.server("What?", "en-US", []), "")

    def test_missing_files_empty_input_and_startup_failure(self):
        self.assertEqual(self.server("", "zh-CN", []), "")
        self.exists.return_value = False
        self.assertFalse(self.server.prepare())
        self.spawn.assert_not_called()
        self.exists.return_value = True
        self.spawn.side_effect = PermissionError()
        self.assertFalse(self.server.prepare())
        self.client.assert_not_called()
