"""One-off removal of reviewed, abandoned audition audio; never delete directories."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_profiles import dynamic_voice_profile
from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker

DEMO = ROOT / "data/Camera/voice_demos"
AUDIO = {".wav", ".ogg", ".mp3", ".m4a", ".flac", ".aac", ".opus", ".aif", ".aiff", ".wma"}
SKIP = {"_env", "vendor", "model", "models", "site-packages", ".git", "__pycache__"}
KEEP = {
    "cosyvoice/cosyvoice3_05b_en_natural_official.wav",
    "cosyvoice_british/experiments/20261208T205309Z_reference_clone_a02359fd/original_reference_speaker_question.wav",
    "cosyvoice_british/experiments/20261208T212031Z_prosody_799e2df4/b_warm_prefix.wav",
    "cosyvoice_british/experiments/20261208T212513Z_long_warm_2078ff75/b_warm_prefix_long.wav",
    "local_monster/20261208T184120Z_eef45ca0/c_bright_playful_zh.wav",
}
SIMPLE = {"character_effects", "cosyvoice", "cosyvoice_rhythm", "creature_reactions",
          "kokoro", "kokoro_british", "nonverbal_cc0", "qwen"}


def relative(path):
    return Path(str(path).removeprefix("\\\\?\\")).relative_to(ROOT).as_posix()


def audio_files(base):
    for folder, dirs, names in os.walk(local_path(base)):
        dirs[:] = [d for d in dirs if d not in SKIP and not (Path(folder)/d).is_junction()]
        for name in names:
            path = Path(folder)/name
            if path.suffix.lower() in AUDIO:
                yield path


def digest(path):
    return hashlib.sha256(local_path(path).read_bytes()).hexdigest()


def check_target(path):
    plain = Path(str(path).removeprefix("\\\\?\\"))
    rel = plain.resolve().relative_to(DEMO.resolve())
    assert rel.as_posix() not in KEEP
    assert path.suffix.lower() in AUDIO and not path.is_symlink()
    for parent in [plain, *plain.parents]:
        if parent == ROOT:
            break
        assert not parent.is_symlink() and not parent.is_junction()
    parts = rel.parts
    assert (parts[0] in SIMPLE or
            (parts[0] == "cosyvoice_british" and parts[1] == "experiments") or
            (parts[0] == "local_monster" and parts[1].startswith("20261208T")))
    return rel


def validate_active():
    result = {}
    for language in ("zh-CN", "en-US"):
        profile = dynamic_voice_profile(language)
        base = local_path(profile["profile_root"])
        speaker = CachedVoiceSpeaker(profile_id=profile["profile_id"])
        count = 0
        for entry in (base/"cache"/profile["profile_id"]).iterdir():
            meta_path = entry/"metadata.json"
            if not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            if meta.get("profile_version") != profile["profile_version"]:
                continue
            response = speaker.resolve(meta["text"], language)
            assert response["status"] == "ready", response.get("reason")
            count += 1
        assert count == 7, (language, count)
        result[language] = {"profile_version": profile["profile_version"], "valid_cache_entries": count}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    protected = {}
    candidates = []
    for path in audio_files(DEMO):
        rel = relative(path).removeprefix("data/Camera/voice_demos/")
        if rel in KEEP:
            protected[relative(path)] = digest(path)
            continue
        check_target(path)
        candidates.append({"path": relative(path), "bytes": path.stat().st_size, "sha256": digest(path)})
    assert len(protected) == len(KEEP)
    for path in audio_files(ROOT/"data/Camera/voice_profiles"):
        protected[relative(path)] = digest(path)
    for rel in ("data_collection/Camera/voice_profile.json",
                "data/Camera/voice_profiles/c_bright/profile.json",
                "data/Camera/voice_profiles/cosyvoice_native/profile.json"):
        protected[rel] = digest(ROOT/rel)
    active = validate_active()
    total = sum(item["bytes"] for item in candidates)
    print(json.dumps({"apply": args.apply, "candidate_files": len(candidates), "bytes": total,
                      "groups": dict(Counter(item["path"].split('/')[3] for item in candidates)),
                      "active_profiles": active}, ensure_ascii=False))
    if not args.apply:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = local_path(ROOT/"data/Camera/cleanup_manifests")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination/f"voice_demo_cleanup_{stamp}_{uuid.uuid4().hex[:8]}.json"
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "reviewed abandoned voice auditions only; no directory/model/environment deletion",
              "planned": candidates, "protected_sha256": protected, "deleted": [], "status": "started"}
    def save():
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save()
    try:
        for item in candidates:
            path = local_path(ROOT/item["path"])
            check_target(path)
            assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
            path.unlink()
            report["deleted"].append(item["path"])
            save()
        assert all(digest(ROOT/rel) == sha for rel, sha in protected.items())
        report["active_profiles_after"] = validate_active()
        report["protected_files_unchanged"] = len(protected)
        report["deleted_bytes"] = total
        report["status"] = "completed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = type(error).__name__+": "+str(error)
        raise
    finally:
        save()
        print("MANIFEST", relative(manifest))


if __name__ == "__main__":
    main()
