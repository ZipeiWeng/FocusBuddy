"""CPU keyword spotting for Loopy's name using local Sherpa-ONNX files."""

from pathlib import Path
import sys


SAMPLE_RATE = 16000
WAKE_WORDS = {"LOOPY": "en-US", "LOOPY_ZH": "zh-CN"}


class LoopyKeywordSpotter:
    def __init__(self, runtime_dir, *, threshold=0.25, chunk_size=8):
        if not 0.1 <= threshold <= 0.6 or chunk_size not in (8, 16):
            raise ValueError("Invalid Loopy keyword threshold or chunk size")
        runtime = Path(runtime_dir).resolve(strict=True)
        packages = runtime / "packages"
        model = runtime / "model"
        suffix = f"epoch-13-avg-2-chunk-{chunk_size}-left-64.onnx"
        files = {part: model / f"{part}-{suffix}" for part in ("encoder", "decoder", "joiner")}
        files["tokens"] = model / "tokens.txt"
        if not packages.is_dir() or not all(file.is_file() for file in files.values()):
            raise ValueError("The local Loopy wake-word runtime is incomplete")
        sys.path.insert(0, str(packages))
        import numpy as np
        import sherpa_onnx

        if not Path(sherpa_onnx.__file__).resolve().is_relative_to(packages):
            raise RuntimeError("The selected local Sherpa-ONNX package was not loaded")
        self._np = np
        self._spotter = sherpa_onnx.KeywordSpotter(
            **{part: str(file) for part, file in files.items()},
            keywords_file=str(Path(__file__).with_name("loopy_wake_keywords.txt")),
            provider="cpu", num_threads=1, num_trailing_blanks=1,
            keywords_score=1.4, keywords_threshold=threshold,
        )

    def new_stream(self):
        return [(self._spotter.create_stream(), 0), (None, -SAMPLE_RATE)]

    def feed(self, streams, samples):
        pcm = self._np.asarray(samples, dtype=self._np.float32).reshape(-1) / 32768.0
        # Sherpa resets encoder history after prolonged silence. Overlap two
        # staggered streams so one can hear the onset across a reset (#3990).
        for index, (decoder, elapsed) in enumerate(streams):
            start = min(max(-elapsed, 0), pcm.size)
            elapsed += start
            block = pcm[start:]
            if not block.size:
                streams[index] = (decoder, elapsed)
                continue
            if decoder is None or elapsed >= 2 * SAMPLE_RATE:
                decoder, elapsed = self._spotter.create_stream(), 0
            decoder.accept_waveform(SAMPLE_RATE, block)
            streams[index] = (decoder, elapsed + block.size)
            while self._spotter.is_ready(decoder):
                self._spotter.decode_stream(decoder)
                result = self._spotter.get_result(decoder)
                if result in WAKE_WORDS:
                    streams[:] = self.new_stream()
                    return result
        return ""
