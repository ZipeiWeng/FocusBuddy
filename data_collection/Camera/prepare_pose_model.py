"""Explicitly download an official version-1 MediaPipe Pose Landmarker asset."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


MODEL_VARIANTS = {
    "lite": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
             "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"),
    "full": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
             "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"),
    "heavy": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
              "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"),
}
DEFAULT_VARIANT = "full"
MODEL_URL, MODEL_SHA256 = MODEL_VARIANTS[DEFAULT_VARIANT]
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / f"pose_landmarker_{DEFAULT_VARIANT}.task"


def prepare(output: Path | None = None, *, variant: str = DEFAULT_VARIANT) -> str:
    model_url, expected_sha = MODEL_VARIANTS[variant]
    output = Path(output) if output is not None else DEFAULT_MODEL.with_name(f"pose_landmarker_{variant}.task")
    if output.exists():
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise ValueError(f"Existing model does not match the official {variant} v1 checksum; retained without overwrite")
        print(f"Existing model retained: {output}\nSHA256: {digest}")
        return digest
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(model_url, timeout=30) as response, tempfile.NamedTemporaryFile(
                dir=output.parent, prefix="pose_download_", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("Pose model checksum mismatch; no model installed")
        # Exclusive create also protects a model installed concurrently.
        created = False
        try:
            with output.open("xb") as target, temporary.open("rb") as source:
                created = True
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        except BaseException:
            if created:
                output.unlink(missing_ok=True)
            raise
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        print(f"Downloaded official Pose {variant} model: {output}\nSHA256: {digest}")
        return digest
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(MODEL_VARIANTS), default=DEFAULT_VARIANT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    prepare(args.output, variant=args.variant)
