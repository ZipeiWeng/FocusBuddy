"""Build a LOCAL_REVIEW_REQUIRED source-only reproduction ZIP; never upload.

An allowlist and a limited credential-pattern scan reduce accidental disclosure.
They are NOT a complete privacy review. Sensor records, personal configurations,
model weights and media are never eligible. Source changes trigger a fresh
snapshot attempt; observed old/new mixed snapshots are never published.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re
import stat
from uuid import uuid4
import zipfile


VERSION="focusbuddy_local_reproduction_bundle_v1"
ROOTS=("data_collection","data_fusion","scripts","tests","docs")
ROOT_FILES=("README.md",".gitignore")
EXTENSIONS={".py",".js",".cjs",".html",".css",".md",".txt"}
EXTENSION_MANIFESTS={"data_collection/PC/browser/extension/manifest.json",
    "data_collection/PC/browser/extension_firefox/manifest.json",
    "data_collection/PC/browser/extension_safari_source/manifest.json"}
VOICE_CONFIG="data_collection/Camera/voice_profile.json"
PC_CONFIG="data_collection/PC/pc_logger_config.json"
JSON_ALLOWLIST=EXTENSION_MANIFESTS|{VOICE_CONFIG,PC_CONFIG}
EXCLUDED_PARTS={"data","private","personal","memory","recognition_memory","ai_discovery_memory","verification",
    "models","model_versions","weights","media","camera_test_media","screenshots","snapshots","recordings",
    "voice_demos","audio","video","videos","images","cache","__pycache__","node_modules",".git",".codex",".venv","venv",
    "ledgers","ledger","logs","datasets","training_data"}
MAX_FILE_BYTES=2*1024*1024
OUTPUT_BASE=Path("data/Camera/comparison_exports")
TOKEN_PATTERN=re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")
URL_PATTERN=re.compile(r"https?://[^\s\\\"'<>`]+",re.I)
AUTH_QUERY=re.compile(r"(?:\?|&|&amp;)(?:key|api_key|access_key|token|access_token|authorization)=([^&#\s]+)",re.I)
PLACEHOLDERS={"YOUR_ACCESS_KEY","YOUR_API_KEY","ACCESS_KEY","API_KEY","REDACTED","REPLACE_ME","EXAMPLE","PLACEHOLDER"}
# Exact pre-existing redaction-test lines, separately reviewed as fabricated.
# An edited line loses this exception; neither tests generally nor API prefixes
# are exempt. Only hashes/locations, never values, appear in scan reports.
AUDITED_SYNTHETIC_LINES={
    "tests/test_ai_pose_client.py":{160:"b1f24e9ed29d7ae2ef4a3f63898694453bee1057078c210fbecada3b9429cb87"},
    "tests/test_ai_tab_metadata.cjs":{54:"fc51ab90ab95642171e6a66f53a3919aa045e1780805e407fbe38d3e2bc6fa1a"},
}
REVIEW_NOTICE=("# LOCAL_REVIEW_REQUIRED\n\nThis is a local source-only review bundle, NOT approved for publication.\n"
    "No camera observations, private media, personal memory, ledgers, credentials, trained weights or supplied PDFs are included.\n"
    "The allowlist and credential-pattern scan are limited checks, not a complete privacy/security review.\n"
    "Review every included file, licensing and document content before manually sharing. Nothing is uploaded or committed.\n\n"
    "For the no-device/no-key/no-private-image software demonstration, run:\n\n"
    "```text\npython scripts/run_camera_ai_value_synthetic_demo.py\n```\n\n"
    "Python and NumPy are required. All generated demo pixels, detections and checkpoint bytes are explicitly synthetic.\n"
    "Optional real camera/voice execution requires separately installed local models and reference audio, which are excluded from this ZIP.\n"
    "The demo is not accuracy evidence and never runs real YOLO training or a cloud API.\n")


def _local(value):
    path=Path(value).absolute();text=str(path)
    if os.name=="nt"and not text.startswith("\\\\?\\"):
        return Path("\\\\?\\UNC\\"+text[2:]if text.startswith("\\\\")else"\\\\?\\"+text)
    return path

def _stamp():return datetime.now(timezone.utc).isoformat()
def _sha(data):return hashlib.sha256(data).hexdigest()
def _json_new(path,value):
    with path.open("x",encoding="utf-8")as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)

def _linklike(path):
    return path.is_symlink()or(getattr(path,"is_junction",lambda:False)())

def _safe(path,root):
    if not path.resolve().is_relative_to(root.resolve()):raise ValueError("source_path_outside_workspace")
    current=path
    while current!=root:
        if _linklike(current):raise ValueError("source_symlink_or_junction_not_allowed")
        current=current.parent
    if _linklike(root):raise ValueError("workspace_symlink_not_allowed")


class SourceChanged(Exception):
    def __init__(self,paths):self.paths=sorted(set(paths));super().__init__("Source changed; fresh snapshot required")


def _inventory(root):
    selected=[];excluded=0
    for name in ROOT_FILES:
        path=root/name
        if path.exists():_safe(path,root);selected.append(path)
    for name in ROOTS:
        base=root/name
        if not base.exists():continue
        _safe(base,root)
        for folder,dirs,files in os.walk(base,followlinks=False):
            parent=Path(folder)
            for child in list(dirs):
                path=parent/child;_safe(path,root)
                if child.casefold()in EXCLUDED_PARTS:dirs.remove(child);excluded+=1
            for filename in files:
                path=parent/filename;_safe(path,root)
                relative=path.relative_to(root).as_posix()
                if (filename.startswith(".")or any(part.casefold()in EXCLUDED_PARTS for part in path.relative_to(root).parts[:-1])or
                        (path.suffix.casefold()in(".txt",".md")and re.search(r"(?:^|[_.-])(?:env|secrets?|credentials?|private_key|api_key|access_key)(?:[_.-]|$)",filename,re.I))or
                        not(path.suffix.casefold()in EXTENSIONS or relative in JSON_ALLOWLIST)):
                    excluded+=1;continue
                selected.append(path)
    return sorted(selected,key=lambda p:p.relative_to(root).as_posix()),excluded


def _read_checked(path,root):
    _safe(path,root);before=path.stat()
    if not stat.S_ISREG(before.st_mode):raise ValueError("non_regular_source_file")
    if before.st_size>MAX_FILE_BYTES:raise ValueError("source_file_exceeds_2MiB")
    data=path.read_bytes();after=path.stat();again=path.read_bytes()
    if (before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns or _sha(data)!=_sha(again)):
        raise SourceChanged([path.relative_to(root).as_posix()])
    if len(data)>MAX_FILE_BYTES:raise ValueError("source_file_exceeds_2MiB")
    return data


def _placeholder(value):
    value=value.strip(".,;)`")
    return (value.upper()in PLACEHOLDERS or re.fullmatch(r"\$?\{[A-Za-z_][A-Za-z0-9_]*\}",value)is not None or
        re.fullmatch(r"(?:YOUR|REPLACE|EXAMPLE)_[A-Z_]+",value)is not None or
        re.fullmatch(r"%7[Bb][A-Za-z_][A-Za-z0-9_]*%7[Dd]",value)is not None)


def _scan(relative,data):
    try:text=data.decode("utf-8-sig")
    except UnicodeDecodeError:return [{"path":relative,"reason":"source_not_utf8_requires_review"}]
    findings=[]
    for number,line in enumerate(text.splitlines(),1):
        audited=_sha(line.encode("utf-8"))==AUDITED_SYNTHETIC_LINES.get(relative,{}).get(number)
        for token in TOKEN_PATTERN.finditer(line):
            # The exception requires an explicit label and a named fake prefix,
            # and is available only in test source. No actual token is printed.
            synthetic=(relative.startswith("tests/")and(audited or "BUNDLE_SYNTHETIC_FIXTURE"in line and
                re.match(r"sk-(?:test|fake|synthetic)-",token.group(),re.I)is not None))
            if not synthetic:findings.append({"path":relative,"line":number,"reason":"literal_api_token_pattern"})
        for url in URL_PATTERN.finditer(line):
            for value in AUTH_QUERY.finditer(url.group()):
                if not _placeholder(value.group(1))and not(relative.startswith("tests/")and audited):
                    findings.append({"path":relative,"line":number,"reason":"url_authentication_value_requires_review"})
    if relative in JSON_ALLOWLIST:
        try:
            config=json.loads(text)
            if relative in EXTENSION_MANIFESTS:
                allowed={"manifest_version","name","version","description","permissions","host_permissions","optional_host_permissions",
                    "action","background","browser_specific_settings","content_scripts","icons","web_accessible_resources"}
                if (not isinstance(config,dict)or set(config)-allowed or config.get("manifest_version")not in(2,3)or
                        not str(config.get("name","")).startswith("FocusBuddy")):raise ValueError("not_static_extension_manifest")
            elif relative==VOICE_CONFIG:
                allowed={"selected_profile","selected_profiles_by_language","approved_english_profiles","selection","cache_policy","cache_miss",
                    "dynamic_speech_enabled","dynamic_audio_storage","english_selection_review","chinese_selection_review","system_voice_override","experimental_creature_calls_enabled"}
                profiles={"system","c-bright","cosyvoice-english","cosyvoice-native"}
                languages=config.get("selected_profiles_by_language")or{}
                if (not isinstance(config,dict)or set(config)-allowed or config.get("selected_profile")not in profiles or
                        not isinstance(languages,dict)or set(languages)-{"en-US","zh-CN"}or any(v not in profiles for v in languages.values())or
                        any(v not in profiles for v in config.get("approved_english_profiles",[]))):raise ValueError("not_voice_selection_config")
            else:
                titles=config.get("window_title")or{}
                processes=titles.get("processes")or{}
                if (set(config)!={"window_title"}or not isinstance(titles,dict)or set(titles)-{"enabled","default","processes"}or
                        type(titles.get("enabled"))is not bool or type(titles.get("default"))is not bool or not isinstance(processes,dict)or
                        any(not re.fullmatch(r"[A-Za-z0-9+_.-]+\.exe",k)or type(v)is not bool for k,v in processes.items())):
                    raise ValueError("not_static_pc_switch_config")
        except(ValueError,TypeError,AttributeError):findings.append({"path":relative,"reason":"unapproved_source_config_shape"})
    return findings


def _validate_snapshot(root,snapshot):
    paths,_=_inventory(root);current={p.relative_to(root).as_posix():p for p in paths}
    changed=set(current)^set(snapshot)
    for relative,(data,digest)in snapshot.items():
        if relative in current:
            try:now=_read_checked(current[relative],root)
            except(FileNotFoundError,SourceChanged):changed.add(relative);continue
            if _sha(now)!=digest:changed.add(relative)
    if changed:raise SourceChanged(changed)


def build_bundle(workspace_root=None,*,max_attempts=3):
    """Return paths/status only. Ineligible source or credentials => no archive."""
    root=_local(workspace_root or Path(__file__).resolve().parents[1]);_safe(root,root)
    if type(max_attempts)is not int or not 1<=max_attempts<=10:raise ValueError("Bounded snapshot attempts required")
    directory=root/OUTPUT_BASE/("reproduction_bundle_"+uuid4().hex[:12]);directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_bytes(b"*\n")
    (directory/"LOCAL_REVIEW_REQUIRED.md").write_text(REVIEW_NOTICE,encoding="utf-8")
    attempts=[];partial=directory/"source_bundle.partial";archive=directory/"focusbuddy_source_review.zip"
    for attempt in range(1,max_attempts+1):
        try:
            paths,excluded=_inventory(root);snapshot={};findings=[]
            for path in paths:
                relative=path.relative_to(root).as_posix()
                try:data=_read_checked(path,root)
                except(FileNotFoundError,SourceChanged):raise SourceChanged([relative])from None
                except ValueError as error:
                    findings.append({"path":relative,"reason":str(error)});continue
                findings.extend(_scan(relative,data));snapshot[relative]=(data,_sha(data))
            if findings:
                report={"schema_version":VERSION,"status":"STOPPED_SOURCE_SCAN","findings":findings,"archive_created":False,
                    "uploaded":False,"committed":False,"scan_is_complete_privacy_review":False}
                _json_new(directory/"build_report.json",report)
                return {"directory":str(directory),**report}
            if not snapshot:raise ValueError("No eligible source files")
            notice=REVIEW_NOTICE.encode("utf-8");entries={**snapshot,"LOCAL_REVIEW_REQUIRED.md":(notice,_sha(notice))}
            with zipfile.ZipFile(partial,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6)as zipped:
                for relative,(data,_)in sorted(entries.items()):
                    info=zipfile.ZipInfo(relative,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                    info.external_attr=0o100644<<16;zipped.writestr(info,data)
            _validate_snapshot(root,snapshot)
            os.replace(partial,archive)
            manifest={"schema_version":VERSION,"status":"LOCAL_REVIEW_REQUIRED","created_at_utc":_stamp(),
                "source_roots":list(ROOTS),"root_files":list(ROOT_FILES),"max_source_file_bytes":MAX_FILE_BYTES,
                "source_file_count":len(snapshot),"excluded_ineligible_entries":excluded,"attempt":attempt,"previous_source_changes":attempts,
                "archive":archive.name,"archive_sha256":_sha(archive.read_bytes()),
                "files":[{"path":relative,"bytes":len(data),"sha256":digest}for relative,(data,digest)in sorted(entries.items())],
                "uploaded":False,"committed":False,"private_data_or_media_eligible":False,"scan_is_complete_privacy_review":False,
                "limited_scan":"literal long API tokens and URL authentication values; test-only synthetic exceptions require BUNDLE_SYNTHETIC_FIXTURE or an exact audited line SHA",
                "audited_synthetic_fixture_lines":[{"path":path,"line":line,"line_sha256":digest,"reason":"reviewed_fabricated_redaction_test"}
                    for path,lines in AUDITED_SYNTHETIC_LINES.items()if path in snapshot for line,digest in lines.items()
                    if _sha(snapshot[path][0].decode("utf-8-sig").splitlines()[line-1].encode("utf-8"))==digest],
                "snapshot_limit":"Repeated hashes/inventory detect observed concurrent changes; this is not a filesystem-wide atomic snapshot.",
                "recommended_command":"python scripts/run_camera_ai_value_synthetic_demo.py"}
            _json_new(directory/"source_manifest.json",manifest)
            checked=verify_bundle(directory)
            return {"directory":str(directory),"archive":str(archive),"manifest":str(directory/"source_manifest.json"),
                "status":"LOCAL_REVIEW_REQUIRED","files_verified":checked["files_verified"],"source_file_count":len(snapshot),
                "attempt":attempt,"uploaded":False,"committed":False}
        except SourceChanged as error:
            partial.unlink(missing_ok=True);archive.unlink(missing_ok=True);(directory/"source_manifest.json").unlink(missing_ok=True)
            attempts.append({"attempt":attempt,"reason":"source_changed_retry","paths":error.paths})
            print(json.dumps(attempts[-1],ensure_ascii=False))
        except ValueError as error:
            partial.unlink(missing_ok=True);archive.unlink(missing_ok=True);(directory/"source_manifest.json").unlink(missing_ok=True)
            report={"schema_version":VERSION,"status":"STOPPED_SOURCE_POLICY","reason":str(error),"archive_created":False,
                "uploaded":False,"committed":False,"scan_is_complete_privacy_review":False}
            _json_new(directory/"build_report.json",report);return {"directory":str(directory),**report}
    report={"schema_version":VERSION,"status":"STOPPED_SOURCE_CHANGED","attempts":attempts,"archive_created":False,"uploaded":False,"committed":False}
    _json_new(directory/"build_report.json",report);return {"directory":str(directory),**report}


def verify_bundle(directory,*,extract_to=None):
    directory=_local(directory);manifest=json.loads((directory/"source_manifest.json").read_text(encoding="utf-8"))
    archive=directory/manifest["archive"]
    if _sha(archive.read_bytes())!=manifest["archive_sha256"]:raise ValueError("Archive SHA mismatch")
    expected={item["path"]:item for item in manifest["files"]}
    if len(expected)!=len(manifest["files"]):raise ValueError("Duplicate manifest path")
    destination=_local(extract_to)if extract_to is not None else None
    if destination is not None:destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive)as zipped:
        if len(zipped.namelist())!=len(expected)or set(zipped.namelist())!=set(expected):raise ValueError("Archive inventory differs")
        for name,item in expected.items():
            path=PurePosixPath(name)
            if path.is_absolute()or ".."in path.parts or "\\"in name or ":"in name:raise ValueError("Unsafe archive entry")
            info=zipped.getinfo(name)
            if info.file_size>MAX_FILE_BYTES or info.file_size!=item["bytes"]:raise ValueError("Archive file size differs")
            data=zipped.read(name)
            if _sha(data)!=item["sha256"]:raise ValueError("Archive source SHA differs")
            if destination is not None:
                target=destination.joinpath(*path.parts);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
                if _sha(target.read_bytes())!=item["sha256"]:raise ValueError("Extracted source SHA differs")
    return {"status":"LOCAL_REVIEW_REQUIRED","files_verified":len(expected),"extracted":destination is not None,"uploaded":False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--workspace-root",type=Path)
    parser.add_argument("--max-attempts",type=int,default=3);options=parser.parse_args(argv)
    result=build_bundle(options.workspace_root,max_attempts=options.max_attempts)
    print(json.dumps(result,ensure_ascii=False));return result


if __name__=="__main__":main()
