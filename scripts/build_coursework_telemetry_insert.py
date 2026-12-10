"""Render a short, silent insert from the installed Loopy board's recorded replies."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

import cv2

from build_coursework_demo_cut import DEFAULT_OUTPUT, FPS, HEIGHT, WIDTH, card, local, render_card


DEPLOYMENT = Path('data/Fusion/loopy_deployment_20261210')
CAPTION = 'Physical ESP32 state readback · silent injected-input test'


def verified_usage(output, pattern):
    match = re.search(pattern, output)
    if match is None:
        raise ValueError('Compiler usage figures are absent from the upload receipt')
    amount, percent = (int(value.replace(',', '')) for value in match.groups())
    return f'{amount:,} bytes ({percent}%)'


def verified_cards(receipt, upload):
    result = receipt['results']
    settings = result['bilingual_defaults_and_guard']
    verified_writes = upload.count('Hash of data verified')
    if not (receipt['outcome'] == 'completed' and receipt['restored']
            and not receipt['physical_audio_requested'] and not receipt['motion_authorized']
            and settings['english_default'] and settings['wake_mode_default']
            and settings['servo_calibration_preserved'] and settings['guard_available']
            and verified_writes and 'Hard resetting' in upload):
        raise ValueError('A completed, muted device check and verified upload are required')
    evidence = {state: result[f'evidence_{state}'] for state in ('pending', 'related', 'unrelated')}
    timer = result['timer_fired']
    faces = [result['presence_transitions']['away_face'], result['presence_transitions']['return_face'],
             *(value['face'] for value in evidence.values()), timer['face']]
    if not (faces == ['asleep', 'waking', 'suspicious', 'daily', 'angry', 'alarm']
            and all(value['accepted'] and value['motion_idle'] for value in evidence.values())
            and result['stale_evidence_rejected'] and result['wrong_task_revision_rejected']
            and timer['motion_idle'] and result['timer_cancelled']):
        raise ValueError('The required board state readbacks are incomplete')

    flash = verified_usage(upload, r'Sketch uses ([0-9,]+) bytes \(([0-9]+)%\)')
    ram = verified_usage(upload, r'Global variables use ([0-9,]+) bytes \(([0-9]+)%\)')
    banks = ' and '.join(settings['language_banks'])
    segments = [
        (8, 'The bilingual firmware was installed', [
            ('Upload verified', f'{verified_writes} writes passed hash verification. The ESP32 reset and answered the state request.'),
            ('Resource use', f'Application flash: {flash}. Static RAM: {ram}.'),
            ('Default after restart', f'English and wake mode. Available voice banks: {banks}.'),
        ]),
        (7, 'Presence commands reached the renderer', [
            ('Set presence to absent', f'The board reported the rendered face state “{faces[0]}”.'),
            ('Set presence to present', f'The board reported “{faces[1]}”. These inputs were sent directly to the device.'),
        ]),
        (8, 'Evidence changed the device state', [
            ('Accepted inputs', f'Pending → {faces[2]}; related → {faces[3]}; unrelated → {faces[4]}.'),
            ('Rejected inputs', 'Stale evidence and an incorrect task revision both failed the device check.'),
        ]),
        (7, 'The timer fired and cleared', [
            ('Timer became active', f'The board reported the rendered state “{faces[5]}” before cancellation.'),
            ('Motion stayed idle at the checks', 'The arm guard was active. Timer cancellation and return to the saved settings were reported.'),
        ]),
        (6, 'What the readback establishes', [
            ('Test scope', 'The installed ESP32 accepted controlled inputs and reported transitions from its display renderer.'),
            ('Evidence boundary', 'This is device telemetry with sound and arm motion disabled. A live film can measure heard cues and physical response separately.'),
        ]),
    ]
    return segments


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-directory', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    shown_path = local(DEPLOYMENT / 'rendered_faces.json')
    upload_path = local(DEPLOYMENT / 'compile_upload.log')
    receipt_bytes = shown_path.read_bytes()
    upload_bytes = upload_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    segments = verified_cards(receipt, upload_bytes.decode('utf-8-sig', errors='replace'))

    output = local(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    video = output / 'Loopy_rendered_state_telemetry_36s.mp4'
    info = output / 'telemetry_insert_receipt.json'
    pending = output / 'Loopy_rendered_state_telemetry_pending.mp4'
    if any(path.exists() for path in (video, info, pending)):
        raise FileExistsError('Choose an empty output location to preserve the existing insert')
    writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError('Could not open the local insert output')
    try:
        for duration, title, items in segments:
            render_card(writer, card(title, CAPTION, items), duration)
    finally:
        writer.release()

    duration = sum(seconds for seconds, _, _ in segments)
    capture = cv2.VideoCapture(str(pending))
    frames = 0
    try:
        while capture.grab():
            ok, frame = capture.retrieve()
            if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError('The insert failed a frame decode check')
            frames += 1
    finally:
        capture.release()
    if duration != 36 or frames != duration * FPS:
        raise RuntimeError('The insert does not match the reserved 36-second slot')
    pending.rename(video)
    info.write_text(json.dumps({
        'state': 'device_render_telemetry_silent_injected_input',
        'duration_seconds': duration,
        'decoded_frames': frames,
        'overlay': CAPTION,
        'matrix': [{'seconds': seconds, 'title': title} for seconds, title, _ in segments],
        'rendered_face_receipt_sha256': sha256(receipt_bytes).hexdigest(),
        'private_upload_output_sha256': sha256(upload_bytes).hexdigest(),
        'video_sha256': sha256(video.read_bytes()).hexdigest(),
    }, indent=2) + '\n', encoding='utf-8')
    print(f'{video.name}: {duration} s, {frames} decoded frames')


if __name__ == '__main__':
    main()
