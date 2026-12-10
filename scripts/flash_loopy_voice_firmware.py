"""Compile the checked local voice firmware and, if requested, upload it without erasing NVS."""

from argparse import ArgumentParser
from getpass import getpass
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory, gettempdir


SKETCH = 'Loopy_ESP32_v12_3'
FQBN = 'esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app'
CLI = Path('C:/Program Files/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe')
_LEGACY_PREFLIGHT = 'focusbuddy_loopy_guard_compile_check_v1'
_CONVERSATION_PREFLIGHT = 'focusbuddy_loopy_conversation_feedback_v2'


def with_credentials(header, credentials):
    for name, value in credentials.items():
        if not re.fullmatch(r'[ -~]{1,128}', value):
            raise ValueError('Invalid network credential format')
        original = re.compile(r'(?m)^(const char ' + name + r'\[\]\s*=\s*)"[^"\r\n]*"(\s*;)')
        header, count = original.subn(lambda match: match[1] + json.dumps(value) + match[2], header)
        if count != 1:
            raise ValueError('The WiFiSettings.h declaration differs from the checked v12.3 sketch')
    return header


def tool(args, credentials, *, timeout):
    result = subprocess.run([str(CLI), *args], capture_output=True, text=True, encoding='utf-8',
                            errors='replace', timeout=timeout, check=False)
    for line in (result.stdout + result.stderr).splitlines():
        for secret in credentials.values():
            line = line.replace(secret, '<redacted>').replace(json.dumps(secret)[1:-1], '<redacted>')
        print(line, flush=True)
    if result.returncode:
        raise RuntimeError(f'Arduino CLI {args[0]} exited with code {result.returncode}')


def compile_board(workspace, sketch, credentials, args, *, restore_template=None):
    header = sketch / 'WiFiSettings.h'
    template = restore_template if restore_template is not None else header.read_bytes()
    build = workspace / 'build'
    header.write_text(with_credentials(template.decode('utf-8-sig'), credentials), encoding='utf-8')
    try:
        firmware = build / f'{SKETCH}.ino.bin'
        firmware.unlink(missing_ok=True)
        tool(['compile', '--fqbn', FQBN, '--build-path', str(build), str(sketch)], credentials, timeout=1500)
        if not firmware.is_file() or not 0 < firmware.stat().st_size < 3 * 1024 * 1024:
            raise RuntimeError('The firmware image does not fit the checked 3 MiB app partition')
        print(json.dumps({'compile': 'ok', 'app_bytes': firmware.stat().st_size,
                          'app_sha256': sha256(firmware.read_bytes()).hexdigest()}), flush=True)
        if args.upload:
            # Preserve the board's NVS; do not request a chip erase.
            tool(['upload', '--fqbn', FQBN, '--port', args.port, '--input-dir', str(build), '--verify', str(sketch)],
                 credentials, timeout=180)
            print(json.dumps({'upload': 'verified', 'port': args.port}), flush=True)
    finally:
        header.write_bytes(template)
        if args.work_tree and build.is_dir() and build.resolve().parent == workspace:
            # This dedicated preflight build may now contain real network data.
            shutil.rmtree(build)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--port', default='COM5')
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--work-tree', type=Path, help='Reuse the validated dedicated Arduino preflight tree')
    parser.add_argument('--resume-aborted', action='store_true', help='Resume the same interrupted private board build')
    args = parser.parse_args(argv)
    if not re.fullmatch('COM[1-9][0-9]*', args.port):
        parser.error('Specify the existing Loopy COM port')
    source = args.stage.resolve() / SKETCH
    receipt = json.loads((args.stage / 'voice_build_receipt.json').read_text(encoding='utf-8'))
    if (receipt.get('fqbn') != FQBN or receipt.get('voice_pack') != 'cosyvoice-native' or
            receipt.get('voice_language') != 'en-GB' or receipt.get('complete') is not True or
            len(receipt.get('alternate_chinese_assets', [])) != len(receipt['assets'])):
        parser.error('A complete verified bilingual Loopy pack is required, with English as default')
    if not CLI.is_file() or not source.is_dir():
        parser.error('The local Arduino CLI or staged sketch is unavailable')
    prompts = (('WIFI_SSID', 'Current Wi-Fi network: '), ('WIFI_PASSWORD', 'Current Wi-Fi password: '),
               ('CONTROL_TOKEN', 'Current Loopy control token: '))
    if args.resume_aborted and not args.work_tree:
        parser.error('The interrupted build must be in the checked preflight tree')
    credentials = None if args.resume_aborted else {name: getpass(label) for name, label in prompts}
    if args.work_tree:
        workspace = args.work_tree.resolve(strict=True)
        if (workspace.parent != Path(gettempdir()).resolve() or
                workspace.name not in (_LEGACY_PREFLIGHT, _CONVERSATION_PREFLIGHT) or
                args.resume_aborted and workspace.name != _LEGACY_PREFLIGHT):
            parser.error('The build cache must be the dedicated local Loopy preflight tree')
        sketch = workspace / SKETCH
        template = (source / 'WiFiSettings.h').read_bytes()
        if args.resume_aborted:
            interrupted_header = (sketch / 'WiFiSettings.h').read_bytes()
            if interrupted_header == template:
                parser.error('No private settings remain in the interrupted build')
            private = interrupted_header.decode('utf-8-sig')
            fields = dict(re.findall(r'(?m)^const char (WIFI_SSID|WIFI_PASSWORD|CONTROL_TOKEN)\[\]\s*=\s*("(?:[^"\\\r\n]|\\.)*")\s*;', private))
            if len(fields) != 3:
                parser.error('The network settings of the interrupted build are incomplete')
            credentials = {name: json.loads(fields[name]) for name, _ in prompts}
        refreshed = ('VoiceAssets.h', 'RobotApp.h', 'ControlPage.h', 'AudioIO.h')
        if workspace.name == _CONVERSATION_PREFLIGHT:
            refreshed = ('AudioSynth.h', 'Expression.h', 'EyeService.h', 'LoopyState.h', 'LoopyTypes.h', 'RobotApp.h')
        for file in source.rglob('*'):
            relative = file.relative_to(source)
            if file.is_file() and file.name not in (*refreshed, 'WiFiSettings.h'):
                if (sketch / relative).read_bytes() != file.read_bytes():
                    parser.error('The cached sketch differs beyond the checked audio and platform glue changes')
        saved = {}
        if workspace.name == _CONVERSATION_PREFLIGHT:
            original = workspace / 'build' / f'{SKETCH}.ino.bin'
            preserved = workspace / 'verified_conversation_preflight.bin'
            if original.is_file() and not preserved.exists():
                shutil.copy2(original, preserved)
            saved = {changed: (sketch / changed).read_bytes() for changed in refreshed}
        try:
            for changed in refreshed:
                if (source / changed).read_bytes() != (sketch / changed).read_bytes():
                    shutil.copyfile(source / changed, sketch / changed)
            compile_board(workspace, sketch, credentials, args, restore_template=template)
        finally:
            for changed, contents in saved.items():
                (sketch / changed).write_bytes(contents)
    else:
        with TemporaryDirectory(prefix='loopy_private_board_build_') as temp:
            workspace = Path(temp).resolve()
            sketch = shutil.copytree(source, workspace / SKETCH)
            compile_board(workspace, sketch, credentials, args)


if __name__ == '__main__':
    main()
