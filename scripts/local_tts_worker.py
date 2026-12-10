"""Private JSONL local TTS child. No playback, capture, network or reply files.

Only the parent protocol stream carries generated PCM. Library output (which
can include input text) is discarded before importing either model framework.
Run through DynamicSpeechService rather than launching this as a speech CLI.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import wave

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.dynamic_speech import _qwen_graph_paths, wav_duration, segment_text

EN_REFERENCE_SHA = "d61637c1c59c1c926e31d8b2a6be8bdcdbfa72488d57b4d5ee60492bda94ae2c"
EN_REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
EN_SYSTEM_PREFIX = "You are a helpful assistant. Speak in a warm, cheerful, playfully curious tone."
EN_PROMPT = EN_SYSTEM_PREFIX + "<|endofprompt|>" + EN_REFERENCE_TEXT
EN_SPEAKER_ID = "loopy_warm_b"
ZH_REFERENCE_SHA = "bec2fab17366d0f0f7de98eb60479c65c97810e46a58ec9f2104eabf3acf8727"
ZH_REFERENCE_TEXT = "唔？那是扬声器吗？我有点好奇。"
QWEN_GRAPH_VERSION = "0.2.6"


class DeviceUnavailable(RuntimeError):
    """An explicit device request must never silently run on another device."""


def _configure_torch_import(profile):
    device = profile.get("device", "cpu")
    package_dir = profile.get("torch_package_dir")
    if device not in ("cpu", "cuda") or (package_dir is not None and device != "cuda"):
        raise ValueError("Invalid local speech device configuration")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = None
    if package_dir is not None:
        if not isinstance(package_dir, str) or not Path(package_dir).is_absolute():
            raise DeviceUnavailable("CUDA Torch package directory must be an absolute path")
        root = Path(package_dir).resolve()
        if not (root / "torch" / "__init__.py").is_file():
            raise DeviceUnavailable("CUDA Torch package is missing")
        sys.path.insert(0, str(root))
    return device, root


def _check_torch_device(torch, device, package_root):
    if package_root is not None and not Path(torch.__file__).resolve().is_relative_to(package_root):
        raise DeviceUnavailable("The isolated Torch package was not loaded")
    if device == "cuda" and (not torch.version.cuda or not torch.cuda.is_available()):
        raise DeviceUnavailable("CUDA is not available in the selected Torch package")


def _model_device(modules, expected):
    devices = {str(next(module.parameters()).device) for module in modules}
    if devices != {expected}:
        raise DeviceUnavailable("Speech model did not load on the requested device")
    return expected


def encode_wave(audio, rate, maximum):
    import numpy as np
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if (rate != 24000 or not 0 < len(samples) <= rate * maximum
            or not np.isfinite(samples).all() or float(np.max(np.abs(samples))) < .0001):
        raise ValueError("Generated speech exceeds bounds or is silent")
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(samples, -.999, .999) * 32767).astype("<i2").tobytes())
    data = output.getvalue()
    wav_duration(data, maximum)
    return data


def require_qwen_completion(result, eos_token_id):
    """A token cap must fail rather than turn a truncated reply into READY PCM."""
    sequences = getattr(result, "sequences", None)
    if sequences is None or not sequences.shape[-1]:
        raise ValueError("Chinese generation did not report completion")
    if any(token != eos_token_id for token in sequences[:, -1].tolist()):
        raise ValueError("Chinese generation reached its token bound before completion")
    return result


def _synthesize_qwen_graph(model, prompt, text, token_limit, *, language="Chinese"):
    """Require EOS indirectly with the checked 0.2.6 decoder contract.

    With room for the entire token budget in the prefetched graph, the pinned
    decode loop can stop only at EOS or its token limit. Check the emitted
    codec-frame count before decoding so the limit cannot look like success.
    """
    graph, tokenizer = model.talker_graph, model.model.model.speech_tokenizer
    prefill, decode = graph.prefill_kv, tokenizer.decode
    reference_frames = prompt[0].ref_code.shape[0]

    def bounded_prefill(cache):
        length = prefill(cache)
        if length + token_limit >= graph.max_seq_len:
            raise ValueError("Qwen CUDA graph has insufficient token capacity")
        return length

    def completed_decode(inputs):
        generated_frames = inputs["audio_codes"].shape[1] - reference_frames
        if not 0 < generated_frames < token_limit:
            raise ValueError("Qwen CUDA graph did not finish within its token bound")
        return decode(inputs)

    # This worker serves one request at a time. These instance hooks leave the
    # installed package and the normal Qwen generator untouched.
    graph.prefill_kv, tokenizer.decode = bounded_prefill, completed_decode
    try:
        return model.generate_voice_clone(text=text, language=language, voice_clone_prompt=prompt,
            max_new_tokens=token_limit, non_streaming_mode=True, append_silence=False, temperature=.8, top_p=.9)
    finally:
        graph.prefill_kv, tokenizer.decode = prefill, decode


def _verify_profile(profile, language):
    if not isinstance(profile, dict) or language not in ("en-US", "zh-CN"):
        raise ValueError("Invalid local voice profile")
    if language not in profile.get("supported_languages", []):
        raise ValueError("Voice profile language differs")
    reference = local_path(profile["reference_audio"])
    if reference.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Voice reference exceeds its bound")
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    expected = EN_REFERENCE_SHA if language == "en-US" else ZH_REFERENCE_SHA
    if digest != expected or profile.get("reference_sha256") != expected:
        raise ValueError("Selected original voice reference differs")
    if not isinstance(profile.get("reference_text"), str) or not profile["reference_text"]:
        raise ValueError("Exact reference transcript is required")
    if language == "en-US":
        if (profile.get("profile_id") != "cosyvoice-native"
                or profile.get("profile_version") != "cosyvoice_native_warm_v2"
                or profile.get("system_prefix") != EN_SYSTEM_PREFIX
                or profile.get("reference_text") != EN_REFERENCE_TEXT
                or profile.get("prompt_text") != EN_PROMPT
                or profile.get("rhythm_postprocess", {}).get("method") != "none"
                or profile.get("rhythm_postprocess", {}).get("tempo") != 1.0
                or profile.get("backend", "cosyvoice3") != "cosyvoice3"):
            raise ValueError("English dynamic voice must use the exact accepted warm-B native recipe")
    elif (profile.get("profile_id") != "c-bright"
          or profile.get("generation_model") != "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
          or profile.get("reference_text") != ZH_REFERENCE_TEXT
          or profile.get("backend", "qwen3") != "qwen3"):
        raise ValueError("Chinese dynamic voice must use C Bright Base reference conditioning")
    return reference


def _verified_english_qwen_weights(path):
    path = path.resolve()
    required = ("config.json", "model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors")
    if not all((path / artifact).is_file() for artifact in required):
        raise DeviceUnavailable("Existing local English Qwen Base weights are unavailable")
    config_path = path / "config.json"
    if config_path.stat().st_size > 64 * 1024:
        raise ValueError("Qwen configuration exceeds its bound")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {"model_type": "qwen3_tts", "tts_model_type": "base", "tts_model_size": "0b6",
                "tokenizer_type": "qwen3_tts_tokenizer_12hz"}
    if not isinstance(config, dict) or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Fast English requires the validated Qwen3-TTS 12 Hz 0.6B Base model")
    return path


class _LocalModel:
    def __init__(self, profile, language, report_aliases=None):
        self.profile, self.language = profile, language
        self._owned_aliases = []
        self._alias_reports = None
        self._report_aliases = report_aliases or (lambda paths: None)
        self.reference = _verify_profile(profile, language)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
            os.environ[name] = "1"
        threads = profile.get("threads", 4)
        if type(threads) is not int or not 1 <= threads <= 4:
            raise ValueError("Speech thread count must be 1..4")
        os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        device, package_root = _configure_torch_import(profile)
        import numpy as np
        import torch
        _check_torch_device(torch, device, package_root)
        model_device = "cuda:0" if device == "cuda" else "cpu"
        mixed_precision = profile.get("cuda_mixed_precision", False)
        if type(mixed_precision) is not bool or (mixed_precision and device != "cuda"):
            raise ValueError("Speech mixed precision requires CUDA")
        self.np, self.torch = np, torch
        torch.set_num_threads(threads)
        graph_dir, english_model = _qwen_graph_paths(profile, language, device)
        self.fast_english = english_model is not None
        precision = ("fp16" if language == "en-US" else "bf16") if mixed_precision else "fp32"
        self.runtime_info = {"device": device, "model_device": model_device, "torch_version": str(torch.__version__),
                             "cuda_version": torch.version.cuda, "precision": precision, "accelerator": "stock"}
        self.model = self.voice_prompt = None
        if language == "en-US":
            if self.fast_english:
                self._prepare_qwen(_verified_english_qwen_weights(english_model))
                self._load_qwen_graph(graph_dir.resolve())
            else:
                self._load_native_english(precision=precision)
        else:
            if mixed_precision and not torch.cuda.is_bf16_supported():
                raise DeviceUnavailable("CUDA bfloat16 is unavailable for the selected voice")
            self._prepare_qwen(self._qwen_runtime())
            self.qwen_stock_precision = precision
            if graph_dir is not None:
                self._try_qwen_graph(graph_dir)
            if self.model is None:
                self._load_stock_qwen()
        if device == "cuda":
            torch.cuda.synchronize(model_device)

    def _load_native_english(self, *, precision):
        source, model_path = self._cosy_runtime()
        sys.path[:0] = [str(source), str(source / "third_party/Matcha-TTS")]
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=str(model_path), load_trt=False, load_vllm=False, fp16=precision == "fp16")
        speech = self.model.model
        _model_device((speech.llm, speech.flow, speech.hift), self.runtime_info["model_device"])
        with self.torch.inference_mode():
            self.model.add_zero_shot_spk(EN_PROMPT, str(self.reference), EN_SPEAKER_ID)
        self.runtime_info.update(backend="cosyvoice3", accelerator="stock", precision=precision)

    def _prepare_qwen(self, model_path):
        import soundfile as sf

        samples, rate = sf.read(str(self.reference), dtype="float32")
        if samples.ndim != 1:
            raise ValueError("Qwen voice reference must be mono")
        self.qwen_path = model_path
        self.qwen_reference = (self.np.asarray(samples), rate)

    def _try_qwen_graph(self, graph_dir):
        try:
            self._load_qwen_graph(graph_dir.resolve())
            return
        except Exception as error:
            self.runtime_info["accelerator_error_type"] = type(error).__name__
        self._release_qwen_graph()

    def _qwen_prompt(self, base_model):
        with self.torch.inference_mode():
            return base_model.create_voice_clone_prompt(ref_audio=self.qwen_reference,
                ref_text=self.profile["reference_text"], x_vector_only_mode=False)

    def _load_stock_qwen(self):
        from qwen_tts import Qwen3TTSModel

        torch = self.torch
        precision = self.qwen_stock_precision
        device = self.runtime_info["model_device"]
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.model = Qwen3TTSModel.from_pretrained(str(self.qwen_path), device_map=device, dtype=dtype,
            attn_implementation="sdpa", local_files_only=True)
        talker = self.model.model.talker
        _model_device((talker,), device)
        original_generate = talker.generate
        eos = self.model.model.config.talker_config.codec_eos_token_id

        def completed_generate(*args, **kwargs):
            return require_qwen_completion(original_generate(*args, **kwargs), eos)

        talker.generate = completed_generate
        self.voice_prompt = self._qwen_prompt(self.model)
        self.runtime_info.update(backend="qwen3", accelerator="stock", precision=precision)

    def _load_qwen_graph(self, package_root):
        torch = self.torch
        if not torch.cuda.is_bf16_supported():
            raise DeviceUnavailable("CUDA bfloat16 is unavailable for the Qwen graph")
        if not (package_root / "faster_qwen3_tts" / "__init__.py").is_file():
            raise DeviceUnavailable("The isolated Qwen graph package is missing")
        sys.path.insert(0, str(package_root))
        import faster_qwen3_tts

        if (not Path(faster_qwen3_tts.__file__).resolve().is_relative_to(package_root) or
                importlib.metadata.version("faster-qwen3-tts") != QWEN_GRAPH_VERSION):
            raise DeviceUnavailable("The isolated Qwen graph package differs from the validated version")
        device = self.runtime_info["model_device"]
        self.model = faster_qwen3_tts.FasterQwen3TTS.from_pretrained(str(self.qwen_path),
            device=device, dtype=torch.bfloat16, attn_implementation="sdpa", max_seq_len=512)
        _model_device((self.model.model.model.talker,), device)
        self.voice_prompt = self._qwen_prompt(self.model.model)
        self.runtime_info.update(backend="qwen3", accelerator="qwen_cuda_graphs", precision="bf16")
        # Graph capture and codec preparation run before the first real turn.
        # The bounded synthetic PCM is checked, then immediately discarded.
        warmup = "Right, let's get started." if self.language == "en-US" else "好呀，我们开始吧。"
        self._synthesize_qwen(warmup, 7.5)

    def _release_qwen_graph(self):
        self.model = self.voice_prompt = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def _cosy_runtime(self):
        source = Path(self.profile.get("runtime_source", "__missing__"))
        model = Path(self.profile.get("runtime_model_path", "__missing__"))
        if (source / "cosyvoice/cli/cosyvoice.py").is_file() and (model / "cosyvoice3.yaml").is_file():
            return source, model
        # Existing helper creates copied CPU-compatible source/config plus
        # model hardlinks. Only runtime paths/diffs are written, never text/PCM.
        from tmp.cosyvoice_british.run_experiment import alias_runtime
        self._alias_reports = tempfile.TemporaryDirectory(prefix="fb_dynamic_cosy_config_")
        paths = alias_runtime(Path(self._alias_reports.name), inference_yaml=True)
        runtime = Path(paths["source"]).parent
        temp = Path(tempfile.gettempdir()).resolve()
        runtime.resolve().relative_to(temp)
        if not runtime.name.startswith("fb_cosy3_british_"):
            raise ValueError("Unexpected owned CosyVoice runtime")
        self._owned_aliases.append(runtime)
        self._report_aliases([str(runtime), self._alias_reports.name])
        return Path(paths["source"]), Path(paths["model"])

    def _qwen_runtime(self):
        root = local_path(self.profile["profile_root"])
        candidate = Path(self.profile.get("runtime_model_path", "__missing__"))
        manifest = root / "runtime_model_path.json"
        if not candidate.is_dir() and manifest.is_file():
            if manifest.stat().st_size > 8192:
                raise ValueError("Local model path metadata exceeds bound")
            value = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if value.get("repository") != "Qwen/Qwen3-TTS-12Hz-0.6B-Base":
                raise ValueError("Unexpected Chinese model repository")
            candidate = Path(value["model_path"])
        required = ("config.json", "model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors")
        if all((candidate / name).is_file() for name in required):
            return candidate
        original = root / "model"
        if not all((original / name).is_file() for name in required):
            raise RuntimeError("Existing local Chinese model is unavailable")
        # Owned short aliases avoid Windows/non-ASCII model path limitations.
        # Do not rewrite the profile's persistent model-path metadata.
        temporary = tempfile.TemporaryDirectory(prefix="fb_dynamic_cbright_model_")
        self._alias_reports = temporary
        self._report_aliases([temporary.name])
        candidate = Path(temporary.name)
        for source in original.rglob("*"):
            if source.is_file() and not source.name.startswith(".") and ".partial_" not in source.name:
                target = candidate / source.relative_to(original)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, target)
        return candidate

    def _synthesize_qwen(self, text, maximum):
        torch, np = self.torch, self.np
        torch.manual_seed(303)
        np.random.seed(303)
        random.seed(303)
        token_limit = min(512, max(96, int(maximum * 16)))
        language = "English" if self.language == "en-US" else "Chinese"
        with torch.inference_mode():
            if self.runtime_info["accelerator"] == "qwen_cuda_graphs":
                waves, rate = _synthesize_qwen_graph(self.model, self.voice_prompt, text, token_limit, language=language)
            else:
                waves, rate = self.model.generate_voice_clone(text=text, language=language, voice_clone_prompt=self.voice_prompt,
                    max_new_tokens=token_limit, non_streaming_mode=True, temperature=.8, top_p=.9)
        return encode_wave(waves[0], int(rate), maximum)

    def synthesize(self, text, maximum):
        if (not isinstance(text, str) or not 1 <= len(text) <= 240
                or not text.strip() or any(ord(char) < 32 and char not in "\n\r\t" for char in text)
                or type(maximum) not in (int, float) or not 0 < maximum <= 25):
            raise ValueError("Invalid bounded synthesis request")
        english = self.language == "en-US"
        if self.runtime_info["accelerator"] == "qwen_cuda_graphs":
            try:
                return self._synthesize_qwen(text, maximum)
            except Exception as error:
                # English Qwen and native CosyVoice use different versions of
                # Transformers. The parent switches interpreters on failure.
                if english:
                    raise
                self.runtime_info["accelerator_error_type"] = type(error).__name__
            self._release_qwen_graph()
            self._load_stock_qwen()
        return self._synthesize_native_english(text, maximum) if english else self._synthesize_qwen(text, maximum)

    def _synthesize_native_english(self, text, maximum):
        torch, np = self.torch, self.np
        torch.manual_seed(303)
        np.random.seed(303)
        random.seed(303)
        with torch.inference_mode():
            # Retain the original transcript, speech tokens and native cadence.
            chunks, count = [], 0
            for output in self.model.inference_zero_shot(text, EN_PROMPT, str(self.reference),
                    zero_shot_spk_id=EN_SPEAKER_ID, stream=False, speed=1.0, text_frontend=False):
                samples = output["tts_speech"].detach().cpu().numpy().reshape(-1)
                count += len(samples)
                if count > self.model.sample_rate * maximum:
                    raise ValueError("Generated voice exceeds playback duration")
                chunks.append(samples)
            audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        return encode_wave(audio, int(self.model.sample_rate), maximum)

    def close(self):
        for runtime in getattr(self, "_owned_aliases", ()):
            # Only remove a runtime allocated by this worker and checked above.
            try:
                runtime.resolve().relative_to(Path(tempfile.gettempdir()).resolve())
                if runtime.name.startswith("fb_cosy3_british_"):
                    shutil.rmtree(runtime)
            except OSError:
                pass
        if getattr(self, "_alias_reports", None) is not None:
            self._alias_reports.cleanup()


def main():
    # Keep protocol on a private duplicate. Native and Python model logging can
    # contain synthesized text: discard both stdout/stderr, including C writes.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    with open(os.devnull, "w", encoding="utf-8") as silent:
        os.dup2(silent.fileno(), 1)
        os.dup2(silent.fileno(), 2)
        sys.stdout = sys.stderr = silent
        model = None
        try:
            line = sys.stdin.buffer.readline(65537)
            if not line.endswith(b"\n") or len(line) > 65536:
                raise ValueError("Invalid initialization size")
            value = json.loads(line)
            if value.get("command") != "initialize":
                raise ValueError("Initialize the worker first")
            # Assign before initialization so any partial local aliases are
            # reclaimed even when model loading fails after their allocation.
            model = object.__new__(_LocalModel)
            model.__init__(value["profile"], value["language"], report_aliases=lambda paths:
                protocol.write(json.dumps({"event": "owned_aliases", "paths": paths}) + "\n"))
            protocol.write(json.dumps({"event": "ready", **model.runtime_info}) + "\n")
            while True:
                line = sys.stdin.buffer.readline(65537)
                if not line:
                    break
                if len(line) > 65536 or not line.endswith(b"\n"):
                    raise ValueError("Synthesis command exceeds bound")
                value = json.loads(line)
                if value.get("command") == "close":
                    break
                token = value.get("request_id")
                if value.get("command") != "synthesize" or not isinstance(token, str) or len(token) != 32:
                    raise ValueError("Invalid synthesis command")
                audio = model.synthesize(value["text"], value["maximum_seconds"])
                protocol.write(json.dumps({"event": "audio", "request_id": token,
                    "wav_base64": base64.b64encode(audio).decode("ascii"), "runtime": model.runtime_info},
                    separators=(",", ":")) + "\n")
        except Exception as error:
            # Stable diagnostics only: exception messages can contain private text.
            reason = "local_synthesis_device_unavailable" if isinstance(error, DeviceUnavailable) else "local_synthesis_unavailable"
            result = {"event": "error", "reason": reason}
            if getattr(model, "fast_english", False):
                result.update(reason="local_fast_english_unavailable", error_type=type(error).__name__)
            protocol.write(json.dumps(result, separators=(",", ":")) + "\n")
            return 1
        finally:
            if model is not None:
                model.close()
            protocol.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
