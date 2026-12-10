"""Create a disposable CPU-only CosyVoice trial environment.

The existing Camera and Qwen environments are read-only dependency sources.
This script installs only into the dedicated TEMP environment; it does not
download model weights, generate/play audio, record a microphone or call an API.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


ENV_NAME = "focusbuddy_cosyvoice3_british_20261208"
SOURCE_ENV_NAME = "focusbuddy_monster_tts_20261208"
DEPENDENCIES = (
    "HyperPyYAML==1.2.3",
    "diffusers==0.29.0",
    "conformer==0.3.2",
    "inflect==7.3.1",
    "x-transformers==2.11.24",
    "modelscope==1.20.0",
    "transformers==4.51.3",
    "hydra-core==1.3.2",
    "omegaconf==2.3.0",
    "einops==0.8.0",
    "pydantic==2.7.0",
    "pyarrow==18.1.0",
    "rich==13.7.1",
)
WHISPER = "openai-whisper==20231117"


def run(argv):
    subprocess.run([str(part) for part in argv], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--source", type=Path, help="Optional official CosyVoice source path for import-only validation")
    parser.add_argument("--probe-reference", type=Path, help="Optional existing WAV for CPU resample/fbank checks; never played")
    args = parser.parse_args(argv)
    temporary = Path(tempfile.gettempdir()).resolve()
    environment = temporary / ENV_NAME
    borrowed = temporary / SOURCE_ENV_NAME
    source_python = borrowed / "Scripts" / "python.exe"
    if not source_python.is_file():
        raise FileNotFoundError("The read-only existing TTS environment is required")
    # Reject path surprises before creating anything in TEMP.
    if environment.parent.resolve() != temporary or environment.name != ENV_NAME:
        raise ValueError("Unexpected environment destination")
    if not (environment / "pyvenv.cfg").exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=False).create(environment)
    python = environment / "Scripts" / "python.exe"
    site = environment / "Lib" / "site-packages"
    inherited = json.loads(subprocess.check_output([
        str(source_python), "-c",
        "import json,sys;print(json.dumps([p for p in sys.path if p.endswith('site-packages')]))",
    ], text=True))
    paths = [str(Path(path).resolve()) for path in inherited if Path(path).is_dir()]
    # New packages take precedence; the borrowed paths are appended, never
    # installed into. In particular this avoids downloading Torch/CUDA again.
    (site / "focusbuddy_readonly_tts_runtime.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")
    if args.install:
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile", *DEPENDENCIES])
        # Whisper's old build requires pkg_resources. Use the isolated env's
        # explicit build tools instead of an unpinned disposable build env.
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile", "setuptools==80.9.0", "wheel==0.45.1"])
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile", "--no-build-isolation", WHISPER])
    packages = ["torch", "torchaudio", "numpy", "transformers", "HyperPyYAML",
                "diffusers", "conformer", "inflect", "x-transformers", "modelscope",
                "openai-whisper", "omegaconf", "hydra-core", "pyarrow", "pydantic", "setuptools"]
    probe = """import importlib.metadata as m,json,sys
packages=json.loads(sys.argv[1])
versions={}
for package in packages:
 try: versions[package]=m.version(package)
 except m.PackageNotFoundError: versions[package]=None
import torch,torchaudio
torch.set_num_threads(4)
print(json.dumps({'python':sys.executable,'versions':versions,'torch_path':torch.__file__,
'torchaudio_path':torchaudio.__file__,'cuda_available':torch.cuda.is_available()},indent=2))
"""
    report = subprocess.check_output([str(python), "-c", probe, json.dumps(packages)], text=True)
    (environment / "environment_report.json").write_text(report, encoding="utf-8")
    print(report)
    if args.source:
        source = args.source.resolve(strict=True)
        imports = """import os,sys
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,sys.argv[2])
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import hyperpyyaml,diffusers,conformer,inflect,x_transformers,modelscope,whisper
from cosyvoice.cli.cosyvoice import CosyVoice3
import cosyvoice.flow.flow_matching,cosyvoice.flow.DiT.dit
import cosyvoice.hifigan.f0_predictor,cosyvoice.transformer.upsample_encoder
import cosyvoice.tokenizer.tokenizer,matcha.utils.audio
print('CosyVoice3 and inference YAML component imports passed; no models loaded')
"""
        run([python, "-c", imports, source, source / "third_party" / "Matcha-TTS"])
    if args.probe_reference:
        reference = args.probe_reference.resolve(strict=True)
        audio_probe = """import json,sys,soundfile as sf,torch,torchaudio
torch.set_num_threads(4)
audio,rate=sf.read(sys.argv[1],dtype='float32',always_2d=True)
waveform=torch.from_numpy(audio.T.copy()).mean(dim=0,keepdim=True)
resampled=torchaudio.functional.resample(waveform,rate,16000)
features=torchaudio.compliance.kaldi.fbank(resampled,num_mel_bins=80,sample_frequency=16000,dither=0)
assert bool(torch.isfinite(features).all())
print(json.dumps({'sample_rate':rate,'input_shape':list(waveform.shape),
'resampled_shape':list(resampled.shape),'fbank_shape':list(features.shape),'finite':True}))
"""
        run([python, "-c", audio_probe, reference])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
