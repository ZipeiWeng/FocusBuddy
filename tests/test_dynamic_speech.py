"""Synthetic dynamic speech tests: no real model, API, playback or microphone."""
import base64
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import wave

from data_collection.Camera.dynamic_speech import (
    DynamicSpeechService, FastEnglishSpeechWorker, JsonLineSpeechWorker, MAX_CHUNKS, MAX_RECORDS,
    play_wav_chunks, segment_text, wav_duration,
)


def pcm(seconds=.1):
    data = io.BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x10\x00" * int(seconds * 24000))
    return data.getvalue()


def profile(language="en-US", version="v1"):
    return {"profile_id": "cosyvoice-native" if language == "en-US" else "c-bright",
        "profile_version": version, "reference_sha256": "a" * 64,
        "reference_text": "Synthetic reference", "supported_languages": [language],
        "python_executable": sys.executable}


class FakeWorker:
    def __init__(self, language, selected, gate=None, audio=None, error=None):
        self.language, self.profile = language, selected
        self.gate, self.audio, self.error = gate, audio or pcm(), error
        self.calls, self.closed = [], False
        self.entered = threading.Event()

    def synthesize(self, text, language, *, max_duration_seconds, timeout_seconds):
        self.calls.append((text, language, max_duration_seconds))
        self.entered.set()
        if self.gate is not None:
            if not self.gate.wait(2.):
                raise TimeoutError("Fake blocked synthesis")
        if self.error:
            raise self.error
        return self.audio

    def close(self):
        self.closed = True
        if self.gate is not None:
            self.gate.set()


class DynamicSpeechTests(unittest.TestCase):
    def service(self, **options):
        workers = []
        def factory(language, selected):
            worker = FakeWorker(language, selected)
            workers.append(worker)
            return worker
        values = dict(enabled=True, profile_resolver=profile, static_resolver=lambda *_: {}, worker_factory=factory)
        values.update(options)
        service = DynamicSpeechService(**values)
        self.addCleanup(service.close)
        return service, workers

    def test_disabled_requests_and_peeks_do_no_io_or_process(self):
        forbidden = Mock(side_effect=AssertionError("Disabled speech must do no IO"))
        speech = DynamicSpeechService(profile_resolver=forbidden, static_resolver=forbidden, worker_factory=forbidden)
        self.addCleanup(speech.close)
        with patch("builtins.open", forbidden), patch.object(Path, "open", forbidden), patch("subprocess.Popen", forbidden):
            request = speech.request("Private reply", "en-US")
            self.assertEqual(speech.poll(request).state, "disabled")
            self.assertIsNone(speech.resolve_question("Private reply", "en-US"))
            self.assertEqual(speech.speak(request, enable=True)["status"], "disabled")
        forbidden.assert_not_called()

    def test_nonblocking_exact_dedup_and_ready_only_question_peek(self):
        gate = threading.Event()
        worker = FakeWorker("en-US", profile(), gate=gate)
        speech, _ = self.service(worker_factory=lambda *_: worker)
        start = time.monotonic()
        first = speech.request_question("A novel question?", "en-US")
        self.assertLess(time.monotonic() - start, .2)
        self.assertTrue(worker.entered.wait(1.))
        self.assertEqual(first, speech.request_question("A novel question?", "en-US"))
        self.assertIsNone(speech.resolve_question("A novel question?", "en-US"))
        gate.set()
        self.assertEqual(speech.wait(first, timeout=2).state, "ready")
        ready = speech.resolve("A novel question?", "en-US")
        self.assertEqual(ready["wav_bytes"], pcm())
        self.assertEqual(ready["profile_id"], "cosyvoice-native")
        self.assertTrue(ready["dynamic_speech"])
        self.assertIsNone(speech.resolve_question("A different question?", "en-US"))
        self.assertEqual(len(worker.calls), 1)

    def test_arbitrary_new_text_not_seven_phrases_and_one_model_per_language(self):
        speech, workers = self.service()
        for language, text in (("en-US", "This sentence has never been cached."),
                               ("en-US", "A second novel sentence follows."),
                               ("zh-CN", "这是一句全新的动态回复。")):
            request = speech.request(text, language)
            self.assertEqual(speech.wait(request, timeout=2).state, "ready")
        self.assertEqual([len(worker.calls) for worker in workers], [2, 1])
        self.assertEqual({worker.language for worker in workers}, {"en-US", "zh-CN"})

    def test_static_exact_audio_wins_without_starting_worker(self):
        factory = Mock(side_effect=AssertionError("Exact cache must win"))
        static = Mock(return_value={"status": "ready", "wav_bytes": pcm()})
        speech, _ = self.service(worker_factory=factory, static_resolver=static)
        request = speech.request_question("Cached exact phrase?", "en-US")
        result = speech.wait(request, timeout=2)
        self.assertEqual(result.state, "ready")
        self.assertEqual(result.metadata["audio_source"], "exact_text_cache")
        static.assert_called_once()
        factory.assert_not_called()

    def test_questions_retain_240_character_and_7_5_second_caps(self):
        worker = FakeWorker("en-US", profile(), audio=pcm(7.6))
        speech, _ = self.service(worker_factory=lambda *_: worker)
        invalid = speech.request_question("x" * 241, "en-US")
        self.assertEqual(speech.poll(invalid).state, "failed")
        request = speech.request_question("One overly long spoken question?", "en-US")
        self.assertEqual(speech.wait(request, timeout=2).state, "failed")
        self.assertIsNone(speech.resolve_question("One overly long spoken question?", "en-US"))
        self.assertTrue(worker.closed)

    def test_answer_segmentation_preserves_text_and_all_chunks_bounded(self):
        text = "The device can help with this task. " * 20
        chunks = segment_text(text, "en-US")
        self.assertEqual("".join(chunks), text)
        self.assertTrue(1 < len(chunks) <= MAX_CHUNKS)
        self.assertTrue(all(len(chunk) <= 220 for chunk in chunks))
        speech, workers = self.service()
        result = speech.wait(speech.request(text, "en-US"), timeout=2)
        self.assertEqual(result.state, "ready")
        self.assertEqual(len(result.audio_chunks), len(chunks))
        self.assertTrue(all(call[2] == 25 for call in workers[0].calls))
        with self.assertRaises(ValueError):
            segment_text("x" * 2401, "en-US")

    def test_queue_is_bounded_and_failure_does_not_reuse_other_text(self):
        gate = threading.Event()
        worker = FakeWorker("en-US", profile(), gate=gate)
        speech, _ = self.service(worker_factory=lambda *_: worker, max_pending=2)
        first = speech.request("First reply.", "en-US")
        self.assertTrue(worker.entered.wait(1.))
        second = speech.request("Second reply.", "en-US")
        overflow = speech.request("Third reply.", "en-US")
        self.assertEqual(speech.poll(overflow).error, "speech_queue_full")
        gate.set()
        self.assertEqual(speech.wait(first, timeout=2).state, "ready")
        self.assertEqual(speech.wait(second, timeout=2).state, "ready")
        self.assertEqual([call[0] for call in worker.calls], ["First reply.", "Second reply."])

    def test_profile_change_during_inference_cannot_adopt_stale_audio(self):
        gate, selected = threading.Event(), {"version": "v1"}
        worker = FakeWorker("en-US", profile(), gate=gate)
        speech, _ = self.service(worker_factory=lambda *_: worker,
            profile_resolver=lambda language: profile(language, selected["version"]))
        request = speech.request_question("Is this current?", "en-US")
        self.assertTrue(worker.entered.wait(1.))
        selected["version"] = "v2"
        gate.set()
        result = speech.wait(request, timeout=2)
        self.assertEqual(result.state, "cancelled")
        self.assertEqual(result.error, "voice_profile_changed")
        self.assertFalse(result.audio_chunks)

    def test_profile_change_after_ready_invalidates_question(self):
        selected = {"version": "v1"}
        speech, _ = self.service(profile_resolver=lambda language: profile(language, selected["version"]))
        request = speech.request_question("Current profile?", "en-US")
        self.assertEqual(speech.wait(request, timeout=2).state, "ready")
        selected["version"] = "v2"
        self.assertIsNone(speech.resolve_question("Current profile?", "en-US"))
        self.assertEqual(speech.poll(request).error, "voice_profile_changed")

    def test_profile_switch_request_does_not_wait_for_child_shutdown(self):
        selected, closing, released = {"version": "v1"}, threading.Event(), threading.Event()
        worker = FakeWorker("en-US", profile())
        def slow_close():
            closing.set()
            released.wait(2.)
            worker.closed = True
        worker.close = slow_close
        self.addCleanup(released.set)
        speech, _ = self.service(profile_resolver=lambda language: profile(language, selected["version"]),
            worker_factory=lambda language, current: worker if current["profile_version"] == "v1" else FakeWorker(language, current))
        old = speech.request("Old profile reply.", "en-US")
        self.assertEqual(speech.wait(old, timeout=2).state, "ready")
        selected["version"] = "v2"
        began = time.monotonic()
        new = speech.request("New profile reply.", "en-US")
        self.assertLess(time.monotonic() - began, .2)
        self.assertTrue(closing.wait(1.))
        self.assertEqual(speech.wait(new, timeout=2).state, "ready")
        released.set()

    def test_ttl_and_record_count_bound_ram_only_results(self):
        now = [0.]
        speech, _ = self.service(clock=lambda: now[0], ttl_seconds=1)
        request = speech.request_question("Short lived?", "en-US")
        self.assertEqual(speech.wait(request, timeout=2).state, "ready")
        now[0] = 2.
        self.assertEqual(speech.poll(request).state, "unavailable")
        for _ in range(MAX_RECORDS + 10):
            speech.request("", "en-US")
        self.assertLessEqual(len(speech._jobs), MAX_RECORDS)

    def test_expiry_stops_owned_inference_before_queuing_next_reply(self):
        now, gate = [0.], threading.Event()
        worker = FakeWorker("en-US", profile(), gate=gate)
        speech, _ = self.service(clock=lambda: now[0], ttl_seconds=1, worker_factory=lambda *_: worker)
        request = speech.request("An expired reply.", "en-US")
        self.assertTrue(worker.entered.wait(1.))
        now[0] = 2.
        self.assertEqual(speech.poll(request).state, "unavailable")
        self.assertTrue(gate.wait(1.))
        self.assertTrue(worker.closed)

    def test_expiring_cancelled_request_preserves_exact_retry_dedup(self):
        now = [0.]
        speech, workers = self.service(clock=lambda: now[0], ttl_seconds=1)
        first = speech.request("An exact retried reply.", "en-US")
        self.assertEqual(speech.wait(first, timeout=2).state, "ready")
        speech.cancel(first)
        now[0] = .5
        retry = speech.request("An exact retried reply.", "en-US")
        self.assertNotEqual(first, retry)
        self.assertEqual(speech.wait(retry, timeout=2).state, "ready")
        now[0] = 1.1
        self.assertEqual(speech.request("An exact retried reply.", "en-US"), retry)
        self.assertEqual(len(workers[0].calls), 2)

    def test_cancel_and_close_terminate_only_owned_worker_and_clear_buffers(self):
        worker = FakeWorker("en-US", profile(), gate=threading.Event())
        speech, _ = self.service(worker_factory=lambda *_: worker)
        request = speech.request("Cancel this private reply.", "en-US")
        self.assertTrue(worker.entered.wait(1.))
        speech.cancel(request)
        self.assertTrue(worker.closed)
        self.assertEqual(speech.poll(request).state, "cancelled")
        speech.close()
        self.assertFalse(speech._jobs)
        self.assertFalse(speech._workers)

    def test_timeout_does_not_fallback_to_system_or_leak_private_error(self):
        worker = FakeWorker("en-US", profile(), error=TimeoutError("SECRET reply text"))
        speech, _ = self.service(worker_factory=lambda *_: worker)
        result = speech.wait(speech.request("SECRET reply text", "en-US"), timeout=2)
        self.assertEqual(result.error, "speech_preparation_timeout")
        self.assertNotIn("SECRET", repr(result))
        self.assertEqual(speech.speak(result.request_id, enable=True)["status"], "unavailable")

    def test_dynamic_generation_does_not_write_reply_text_audio_or_logs(self):
        speech, _ = self.service()
        forbidden = Mock(side_effect=AssertionError("Dynamic data must remain in RAM"))
        with patch("builtins.open", forbidden), patch.object(Path, "open", forbidden), patch("subprocess.Popen", forbidden):
            result = speech.wait(speech.request("Private novel reply.", "en-US"), timeout=2)
        self.assertEqual(result.state, "ready")
        self.assertNotIn("Private novel reply", repr(result))
        forbidden.assert_not_called()


class _ReadPipe:
    def __init__(self):
        self.items = queue.Queue()

    def readline(self, maximum):
        return self.items.get(timeout=2.)[:maximum]

    def close(self):
        self.items.put(b"")


class _FakeProcess:
    def __init__(self, wrong_token=False, *, ready=None):
        self.stdout, self.stderr = _ReadPipe(), io.BytesIO()
        self.stdin, self.returncode = self, None
        self.wrong_token, self.commands = wrong_token, []
        self.ready = ready or {"event": "ready"}

    def write(self, value):
        command = json.loads(value)
        self.commands.append(command)
        if command["command"] == "close":
            self.returncode = 0
            self.stdout.close()
            return
        if command["command"] == "initialize":
            result = self.ready
        else:
            result = {"event": "audio", "request_id": "wrong" if self.wrong_token else command["request_id"],
                "wav_base64": base64.b64encode(pcm()).decode("ascii")}
        self.stdout.items.put(json.dumps(result).encode() + b"\n")

    def flush(self):
        pass

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -1
        self.stdout.close()

    kill = terminate

    def wait(self, timeout):
        return self.returncode

    def close(self):
        pass


class SpeechProtocolAndPlaybackTests(unittest.TestCase):
    def test_idle_close_is_graceful_and_forced_close_reclaims_owned_aliases(self):
        process = _FakeProcess()
        worker = JsonLineSpeechWorker("en-US", profile(), popen_factory=lambda *_args, **_kwargs: process)
        worker.synthesize("A local test.", "en-US", max_duration_seconds=7.5, timeout_seconds=2)
        worker.close()
        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.commands[-1]["command"], "close")
        directory = Path(tempfile.mkdtemp(prefix="fb_dynamic_cosy_config_"))
        (directory / "runtime_paths.json").write_text("{}", encoding="utf-8")
        other = JsonLineSpeechWorker("en-US", profile())
        other._record_aliases([str(directory)])
        other._busy = True
        other.close()
        self.assertFalse(directory.exists())
        with self.assertRaises(ValueError):
            other._record_aliases([str(Path(tempfile.gettempdir()).resolve())])

    def test_chinese_token_cap_does_not_adopt_truncated_audio(self):
        from scripts.local_tts_worker import require_qwen_completion
        result = Mock()
        result.sequences.shape = (1, 30)
        result.sequences.__getitem__ = Mock(return_value=Mock())
        result.sequences.__getitem__.return_value.tolist.return_value = [5]
        with self.assertRaises(ValueError):
            require_qwen_completion(result, 9)
        result.sequences.__getitem__.return_value.tolist.return_value = [9]
        self.assertIs(require_qwen_completion(result, 9), result)

    def test_chinese_graph_rejects_token_cap_and_checks_actual_prefill(self):
        from scripts.local_tts_worker import _synthesize_qwen_graph

        prefill = Mock(return_value=12)
        decode = Mock(return_value=(["audio"], 24000))
        graph = Mock(prefill_kv=prefill, max_seq_len=100)
        tokenizer = Mock(decode=decode)
        model = Mock(talker_graph=graph)
        model.model.model.speech_tokenizer = tokenizer
        prompt = [Mock(ref_code=Mock(shape=(10, 16)))]
        codes = Mock(shape=(1, 58, 16))

        def generate(**options):
            self.assertIs(options["voice_clone_prompt"], prompt)
            self.assertTrue(options["non_streaming_mode"])
            self.assertFalse(options["append_silence"])
            graph.prefill_kv("cache")
            return tokenizer.decode({"audio_codes": codes})

        model.generate_voice_clone.side_effect = generate
        self.assertEqual(_synthesize_qwen_graph(model, prompt, "好呀。", 50), (["audio"], 24000))
        self.assertIs(graph.prefill_kv, prefill)
        self.assertIs(tokenizer.decode, decode)
        codes.shape = (1, 60, 16)
        with self.assertRaisesRegex(ValueError, "token bound"):
            _synthesize_qwen_graph(model, prompt, "好呀。", 50)
        prefill.return_value = 50
        with self.assertRaisesRegex(ValueError, "token capacity"):
            _synthesize_qwen_graph(model, prompt, "好呀。", 50)
        decode.assert_called_once()
        self.assertIs(graph.prefill_kv, prefill)
        self.assertIs(tokenizer.decode, decode)

    def test_graph_failure_reuses_original_chinese_recipe(self):
        from scripts.local_tts_worker import _LocalModel

        model = object.__new__(_LocalModel)
        model.language = "zh-CN"
        model.runtime_info = {"accelerator": "qwen_cuda_graphs"}
        model._synthesize_qwen = Mock(side_effect=[RuntimeError("private"), pcm()])
        model._release_qwen_graph = Mock()
        model._load_stock_qwen = Mock(side_effect=lambda: model.runtime_info.update(accelerator="stock"))
        self.assertEqual(model.synthesize("好呀。", 7.5), pcm())
        model._release_qwen_graph.assert_called_once()
        model._load_stock_qwen.assert_called_once()
        self.assertEqual(model._synthesize_qwen.call_count, 2)
        self.assertEqual(model.runtime_info, {"accelerator": "stock", "accelerator_error_type": "RuntimeError"})

    def test_qwen_graph_overlay_requires_explicit_english_option(self):
        enabled = {**profile(), "qwen_graph_package_dir": str(Path.cwd())}
        with self.assertRaisesRegex(ValueError, "requires Mandarin CUDA speech"):
            JsonLineSpeechWorker("zh-CN", enabled)
        with self.assertRaisesRegex(ValueError, "requires Mandarin CUDA speech"):
            JsonLineSpeechWorker("en-US", {**enabled, "device": "cuda"})
        with self.assertRaisesRegex(ValueError, "requires Mandarin CUDA speech"):
            JsonLineSpeechWorker("zh-CN", {**enabled, "device": "cuda", "qwen_graph_package_dir": "relative"})
        worker = JsonLineSpeechWorker("zh-CN", {**enabled, "device": "cuda"})
        self.addCleanup(worker.close)
        self.assertEqual(worker.profile["qwen_graph_package_dir"], str(Path.cwd()))

    def test_fast_english_cuda_uses_qwen_environment_and_keeps_native_profile(self):
        fast_python = str(Path(__file__).resolve())  # The fake process never executes this path.
        supplied = {**profile(), "device": "cuda", "fast_english_qwen": True,
                    "qwen_graph_package_dir": str(Path.cwd()), "fast_english_qwen_model_path": str(Path.cwd()),
                    "fast_english_qwen_python_executable": fast_python}
        ready = {"event": "ready", "device": "cuda", "model_device": "cuda:0", "cuda_version": "12.8",
                 "backend": "qwen3", "accelerator": "qwen_cuda_graphs"}
        child, factory = _FakeProcess(ready=ready), Mock()
        factory.return_value = child
        with self.assertRaisesRegex(ValueError, "Fast English Qwen requires English CUDA speech"):
            JsonLineSpeechWorker("en-US", {**supplied, "device": "cpu"})
        with self.assertRaisesRegex(ValueError, "Fast English Qwen requires English CUDA speech"):
            JsonLineSpeechWorker("zh-CN", supplied)
        with self.assertRaisesRegex(ValueError, "absolute graph and model paths"):
            JsonLineSpeechWorker("en-US", {**supplied, "fast_english_qwen_model_path": "relative"})
        worker = JsonLineSpeechWorker("en-US", supplied, popen_factory=factory)
        self.addCleanup(worker.close)
        self.assertEqual(worker.synthesize("Same Warm B reference.", "en-US", max_duration_seconds=7.5,
                                          timeout_seconds=2.), pcm())
        self.assertEqual(worker.runtime_info["backend"], "qwen3")
        self.assertEqual(child.commands[0]["profile"], supplied)
        self.assertEqual(factory.call_args.args[0][0], fast_python)

    def test_fast_english_rejects_unexpected_model_configuration(self):
        from scripts.local_tts_worker import DeviceUnavailable, _verified_english_qwen_weights

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory)
            with self.assertRaises(DeviceUnavailable):
                _verified_english_qwen_weights(model_path)
            (model_path / "speech_tokenizer").mkdir()
            for artifact in ("model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"):
                (model_path / artifact).touch()
            config = {"model_type": "qwen3_tts", "tts_model_type": "base", "tts_model_size": "0b6",
                      "tokenizer_type": "qwen3_tts_tokenizer_12hz"}
            config_path = model_path / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(_verified_english_qwen_weights(model_path), model_path.resolve())
            config_path.write_text(json.dumps({**config, "tts_model_size": "1b7"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "0.6B Base"):
                _verified_english_qwen_weights(model_path)

    def test_failed_english_graph_falls_back_to_original_fp32(self):
        fast_python = str(Path(__file__).resolve())
        supplied = {**profile(), "device": "cuda", "cuda_mixed_precision": True, "fast_english_qwen": True,
                    "qwen_graph_package_dir": str(Path.cwd()), "fast_english_qwen_model_path": str(Path.cwd()),
                    "fast_english_qwen_python_executable": fast_python}
        cuda = {"event": "ready", "device": "cuda", "model_device": "cuda:0", "cuda_version": "12.8"}
        for startup_fails in (True, False):
            with self.subTest(startup_fails=startup_fails):
                fast = _FakeProcess(wrong_token=True, ready={"event": "error", "reason": "local_fast_english_unavailable",
                    "error_type": "ImportError"} if startup_fails else {**cuda, "backend": "qwen3"})
                native = _FakeProcess(ready={**cuda, "backend": "cosyvoice3", "accelerator": "stock", "precision": "fp32"})

                def spawn(arguments, **_options):
                    if arguments[0] == fast_python:
                        return fast
                    self.assertEqual(arguments[0], sys.executable)
                    self.assertIsNotNone(fast.poll())
                    return native

                factory = Mock(side_effect=spawn)
                worker = FastEnglishSpeechWorker(supplied, popen_factory=factory)
                self.addCleanup(worker.close)
                worker.prewarm(timeout_seconds=2.)
                self.assertEqual(worker.synthesize("A quick test.", "en-US", max_duration_seconds=7.5,
                                                   timeout_seconds=2.), pcm())
                self.assertEqual(worker.synthesize("Still using the original.", "en-US", max_duration_seconds=7.5,
                                                   timeout_seconds=2.), pcm())
                self.assertEqual(factory.call_count, 2)
                native_profile = native.commands[0]["profile"]
                self.assertNotIn("fast_english_qwen", native_profile)
                self.assertNotIn("qwen_graph_package_dir", native_profile)
                self.assertIs(native_profile["cuda_mixed_precision"], False)
                self.assertEqual(worker.runtime_info["accelerator_error_type"], "ImportError" if startup_fails else "ValueError")
                self.assertEqual(worker.runtime_info["backend"], "cosyvoice3")

    def test_jsonl_persistent_child_two_requests_no_text_in_command_line(self):
        process, factory = _FakeProcess(), Mock()
        factory.return_value = process
        worker = JsonLineSpeechWorker("en-US", profile(), popen_factory=factory)
        self.addCleanup(worker.close)
        for text in ("Private first.", "Private second."):
            self.assertEqual(worker.synthesize(text, "en-US", max_duration_seconds=7.5, timeout_seconds=2), pcm())
        factory.assert_called_once()
        self.assertEqual([command["command"] for command in process.commands], ["initialize", "synthesize", "synthesize"])
        self.assertNotIn("Private", repr(factory.call_args.args))

    def test_cuda_is_opt_in_and_demands_confirmed_model_placement(self):
        ready = {"event": "ready", "device": "cuda", "model_device": "cuda:0",
                 "torch_version": "2.test+cu", "cuda_version": "12.8"}
        factory = Mock(return_value=_FakeProcess(ready=ready))
        requested = {**profile(), "device": "cuda", "torch_package_dir": str(Path.cwd())}
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            worker = JsonLineSpeechWorker("en-US", requested, popen_factory=factory)
            self.addCleanup(worker.close)
            worker.prewarm(timeout_seconds=2)
        self.assertEqual(worker.runtime_info["model_device"], "cuda:0")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", factory.call_args.kwargs["env"])
        self.assertEqual(factory.return_value.commands[0]["profile"]["torch_package_dir"], str(Path.cwd()))
        worker.close()

        factory.return_value = _FakeProcess(ready={**ready, "device": "cpu", "model_device": "cpu"})
        wrong_device = JsonLineSpeechWorker("zh-CN", requested, popen_factory=factory)
        with self.assertRaisesRegex(RuntimeError, "did not verify CUDA"):
            wrong_device.prewarm(timeout_seconds=2)
        self.assertEqual(wrong_device.runtime_info, {})

    def test_cpu_hides_cuda_and_rejects_overlays(self):
        factory = Mock(return_value=_FakeProcess())
        worker = JsonLineSpeechWorker("zh-CN", profile(), popen_factory=factory)
        self.addCleanup(worker.close)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            worker.prewarm(timeout_seconds=2)
        self.assertEqual(factory.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        with self.assertRaisesRegex(ValueError, "device configuration"):
            JsonLineSpeechWorker("zh-CN", {**profile(), "torch_package_dir": str(Path.cwd())})

    def test_cuda_needs_real_cuda_build_and_native_model_parameters(self):
        from scripts.local_tts_worker import DeviceUnavailable, _check_torch_device, _model_device

        torch = Mock()
        torch.version.cuda = None
        with self.assertRaises(DeviceUnavailable):
            _check_torch_device(torch, "cuda", None)
        torch.version.cuda = "12.8"
        torch.cuda.is_available.return_value = True
        _check_torch_device(torch, "cuda", None)
        cuda, cpu = (Mock(parameters=lambda device=device: iter([Mock(device=device)]))
                     for device in ("cuda:0", "cpu"))
        self.assertEqual(_model_device((cuda,), "cuda:0"), "cuda:0")
        with self.assertRaises(DeviceUnavailable):
            _model_device((cuda, cpu), "cuda:0")

    def test_ipc_does_not_accept_other_request_audio(self):
        process = _FakeProcess(wrong_token=True)
        worker = JsonLineSpeechWorker("en-US", profile(), popen_factory=lambda *_args, **_kwargs: process)
        self.addCleanup(worker.close)
        with self.assertRaises(ValueError):
            worker.synthesize("An exact private reply.", "en-US", max_duration_seconds=7.5, timeout_seconds=2)
        self.assertEqual(process.returncode, -1)

    def test_playback_explicit_enable_and_separate_generic_chunk_budget(self):
        runner = Mock(return_value=subprocess.CompletedProcess([], 0, '{"status":"completed"}'))
        self.assertEqual(play_wav_chunks((pcm(),), runner=runner)["status"], "disabled")
        runner.assert_not_called()
        result = play_wav_chunks((pcm(9), pcm(.1)), enable=True, runner=runner)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(runner.call_count, 2)
        self.assertNotIn("System.Speech", runner.call_args.args[0][-1])
        runner.reset_mock()
        self.assertEqual(play_wav_chunks((pcm(25.1),), enable=True, runner=runner)["status"], "unavailable")
        self.assertEqual(play_wav_chunks(tuple(pcm(25) for _ in range(5)), enable=True, runner=runner)["status"], "unavailable")
        runner.assert_not_called()

    def test_truncated_and_wrong_pcm_are_never_ready_for_playback(self):
        with self.assertRaises(ValueError):
            wav_duration(pcm()[:-2])
        with self.assertRaises(ValueError):
            wav_duration(pcm(8), 7.5)


if __name__ == "__main__":
    unittest.main()
