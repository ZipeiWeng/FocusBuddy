"""Render the local FocusBuddy evidence cut from verified recordings and receipts."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 720, 20
BACKGROUND, PANEL, INK = '#122128', '#1d333b', '#f7faf5'
ACCENT, MUTED, WARNING = '#9ce7ce', '#c3d3d1', '#ffe1a1'
STUDIES = Path('data/Camera/cameraActivityDataCollection/ai_value_studies/studies')
FUSION = Path('data/Fusion/live_acceptance')
DEFAULT_OUTPUT = Path('data/Fusion/coursework_video_20261210')
FONT_DIRECTORY = Path('C:/Windows/Fonts')


def local(path):
    """Keep long Windows capture paths accessible to OpenCV and file I/O."""
    import os

    absolute = ROOT / path
    if os.name == 'nt' and not str(absolute).startswith('\\\\?\\'):
        absolute = Path('\\\\?\\' + str(absolute))
    return absolute


def font(size, bold=False):
    path = FONT_DIRECTORY / ('seguisb.ttf' if bold else 'segoeui.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def read_json(path):
    return json.loads(local(path).read_text(encoding='utf-8'))


def source_path(capture):
    clips = list(local(STUDIES / 'ai_value_1c759f9e3bb547aa' / 'captures' / capture / 'media/comparison').rglob('preview.avi'))
    if len(clips) != 1:
        raise RuntimeError(f'Expected exactly one comparison recording for {capture}')
    return clips[0]


def heading(title, source):
    image = Image.new('RGB', (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((48, 33), source, font=font(21, True), fill=ACCENT)
    draw.text((46, 72), title, font=font(48, True), fill=INK)
    draw.line((48, 146, WIDTH - 48, 146), width=1, fill='#597473')
    return image, draw


def card(title, source, items):
    image, draw = heading(title, source)
    top = 174
    for label, detail in items:
        body_font = font(26)
        lines = textwrap.wrap(detail, 81)
        height = 64 + 33 * len(lines)
        draw.rounded_rectangle((48, top, WIDTH - 48, top + height), radius=13, fill=PANEL)
        draw.text((69, top + 12), label, fill=INK, font=font(29, True))
        draw.multiline_text((69, top + 52), '\n'.join(lines), fill=MUTED, font=body_font, spacing=3)
        top += height + 13
    if top > HEIGHT + 8:
        raise RuntimeError(f'Card content exceeds the frame: {title}')
    return image


def title_card():
    image, draw = heading('FocusBuddy and Loopy', 'SENSING AND INTERNET OF THINGS')
    draw.text((52, 219), 'A desk companion that uses context to decide when to intervene.', fill=INK, font=font(38))
    draw.text((52, 320), 'Four sensing streams  /  Task relevance  /  Physical feedback', fill=ACCENT, font=font(30, True))
    draw.multiline_text((52, 435),
        'This evidence cut separates recorded results, offline replay,\nand a slot for the final live hardware run.', fill=MUTED, font=font(28), spacing=9)
    return image


def fusion_timeline(receipt):
    image, draw = heading('One alert flag in the controlled replay', 'RECORDED BROWSER TEST  /  OFFLINE REPLAY  /  10 DEC 2026')
    phases = receipt['phase_results']
    sustained = phases['sustained']
    shown = datetime.fromisoformat(sustained['phase_shown_utc'])
    alert = datetime.fromisoformat(sustained['alert_window_ends_utc'][0])
    difference = (alert - shown).total_seconds()
    summary = [('work', 'Course notes'), ('sustained', 'Unrelated page'), ('unknown', 'Unclassified page'), ('recover', 'Return to work')]
    for i, (phase, label) in enumerate(summary):
        result = phases[phase]
        x = 48 + 296 * i
        colour = WARNING if result['observed_alerts'] else ACCENT
        draw.rounded_rectangle((x, 189, x + 275, 345), radius=12, fill=PANEL)
        draw.text((x + 12, 207), label, fill=INK, font=font(23, True))
        draw.text((x + 12, 254), f"{result['relation_matches']}/{result['complete_windows']} windows match", fill=MUTED, font=font(23))
        draw.text((x + 12, 299), f"{result['observed_alerts']} alert flag(s)", fill=colour, font=font(23, True))
    draw.text((50, 395), f'{difference:.3f} s from unrelated page opening to the third eligible window', fill=INK, font=font(31, True))
    draw.text((50, 458), f"{sustained['participant_activity_count']} recorded scrolls or item expansions in the unrelated phase.", fill=MUTED, font=font(26))
    draw.multiline_text((50, 525),
        'The trace measures the policy timestamp. It contains no robot audio timing.\nThe phone supplied no fresh events during this replay.', fill=MUTED, font=font(26), spacing=10)
    return image


def f1_chart(main, new_scene):
    image, draw = heading('Recognition improved on the reviewed frames', 'HUMAN REVIEW  /  MICRO F1 OF PER-FRAME CLASS SETS')
    names = ('A   Local baseline', 'B   Local + feedback', 'C   Cloud + feedback')
    for i, (arm, name) in enumerate(zip('ABC', names)):
        by_arm = main['metrics'][arm]['micro']
        value = by_arm['f1']
        y = 195 + 103 * i
        draw.text((49, y + 10), name, fill=INK, font=font(29, True))
        draw.rounded_rectangle((379, y, 1080, y + 54), radius=9, fill=PANEL)
        draw.rounded_rectangle((379, y, 379 + round(701 * value), y + 54), radius=9, fill=ACCENT if arm == 'C' else '#698b8e')
        draw.text((1100, y + 9), f'{value:.2%}', fill=INK, font=font(26, True))
        draw.text((381, y + 59), f"{by_arm['true_positive']} correct, {by_arm['false_positive']} extra, {by_arm['false_negative']} missed class occurrences", fill=MUTED, font=font(20))
    delta = new_scene['metrics']['C']['micro']['f1'] - new_scene['metrics']['A']['micro']['f1']
    draw.text((49, 530), f"Main study: {main['frame_count']} reviewed frames across three rounds.", fill=INK, font=font(30))
    draw.multiline_text((49, 585), f"Phone-camera check: {new_scene['frame_count']} reviewed frames, C minus A {delta * 100:+.2f} percentage points.\nThese are scene-specific object scores. Task relevance has a separate evaluation.", fill=MUTED, font=font(24), spacing=7)
    return image


def camera_chrome(title, note):
    image, draw = heading(title, 'RECORDED CAMERA SESSION  /  10 DEC 2026')
    draw.multiline_text((658, 205), '\n'.join(textwrap.wrap(note, 35)), fill=INK, font=font(37), spacing=13)
    draw.multiline_text((662, 523), 'Original experiment preview\nwith its source frame and boxes.\nThe capture has no audio track.', fill=MUTED, font=font(24), spacing=8)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def render_card(writer, image, seconds):
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    for _ in range(seconds * FPS):
        writer.write(frame)


def render_excerpt(writer, source, clip_start, seconds, base):
    capture = cv2.VideoCapture(str(source))
    created = 0
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or source_fps <= 0 or clip_start + seconds > count / source_fps:
            raise RuntimeError(f'Recording is too short or unavailable: {source.name}')
        previous_number = -1
        capture.set(cv2.CAP_PROP_POS_MSEC, clip_start * 1000)
        for number in range(seconds * FPS):
            frame_number = int(number * source_fps / FPS)
            if frame_number != previous_number:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'Recording stopped at {number / FPS:.2f} s: {source.name}')
                zoom = min(586 / frame.shape[1], 490 / frame.shape[0])
                resized = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
                result = base.copy()
                result[174:174 + resized.shape[0], 48:48 + resized.shape[1]] = resized
                previous_number = frame_number
            writer.write(result)
            created += 1
    finally:
        capture.release()
    return created


def relative(path):
    return str(path.relative_to(local(Path('.')))).replace('\\', '/')


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-directory', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    output = local(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / '.gitignore').write_text('*\n', encoding='utf-8')
    video = output / 'FocusBuddy_evidence_cut_local.mp4'
    receipt_file = output / 'cut_receipt.json'
    if video.exists() or receipt_file.exists():
        raise FileExistsError('Choose a new output directory to preserve the previous cut')
    first = source_path('run_4d6111c0bc59')
    third = source_path('run_682831530b98')
    main_score = STUDIES / 'ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/summary.json'
    scene_score = STUDIES / 'ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/evaluations/quick_evaluation_89993f3b68de/summary.json'
    fusion_score = FUSION / 'four_sources_20261210_02/acceptance_score.json'
    first_fusion = FUSION / 'four_sources_20261210_01/acceptance_score.json'
    segments = [
        (14, 'Opening', title_card()),
        (24, 'Signal paths', card('From observations to a task decision', 'SYSTEM ARCHITECTURE', [
            ('Observe', 'ESP32 camera detects objects and reliable hand regions. PC activity, Chrome metadata and iPhone app events provide context.'),
            ('Decide', 'Align fresh observations in five-second windows. Keep unknown when evidence is weak or conflicting.'),
            ('Respond', 'A sustained unrelated episode yields one alert event. Object corrections and intervention feedback are stored separately.'),
        ])),
        (18, 'Recorded vision, round 1 from 05.0 s', (first, 5, camera_chrome('One camera, shared source frames', 'Local object and pose evidence remains available while candidate verification runs.'))),
        (18, 'Initial receiver and overlap evidence', card('Can the four sources be read together?', 'RECORDED FOUR-SOURCE CHECK  /  10 DEC 2026', [
            ('3 of 26 replay windows had all four sources fresh', 'The first session included camera, PC, browser and real iPhone app reports. Their sampling patterns differ.'),
            ('Why a second run?', 'Repeated clicks changed normal behaviour. The follow-up used scrolling and item expansions with separate event markers.'),
        ])),
        (28, 'Recorded fusion replay', fusion_timeline(read_json(fusion_score))),
        (36, 'Replace with verified live robot insert', card('Loopy hardware demonstration', 'EDITING SLOT  /  LIVE CLIP TO INSERT', [
            ('Keep the robot and the FocusBuddy state visible together.', 'Show the declared task and a sustained unrelated action, then capture the physical reminder in the same shot.'),
            ('Capture the original sound.', 'Keep the speaker audible. Show the device acknowledgement beside the event where available.'),
            ('Time slot: 01:42–02:18', 'Replace this card with the genuine hardware clip before sharing the assessed version.'),
        ])),
        (20, 'Recorded feedback, round 3 from 11.0 s', (third, 11, camera_chrome('Resolving uncertain object labels', 'An object question references a shown target. A confirmed label and an approved training box have different evidence requirements.'))),
        (25, 'Reviewed recognition scores', f1_chart(read_json(main_score), read_json(scene_score))),
        (22, 'Failure and iteration', card('What failed during development', 'RECORDED STUDY LIMITATIONS', [
            ('A question can lose its target.', 'Earlier questions went stale before playback. Bind the displayed target first and let the live camera keep updating.'),
            ('Speech and training need their own checks.', 'Five of eight automatic conversations yielded adopted answers in the three-round rerun. Training and model adoption required separate evidence.'),
        ])),
        (22, 'Privacy and reproducibility', card('What can be reproduced', 'EVIDENCE, TRANSPARENCY AND DATA HANDLING', [
            ('Re-run the decisions.', 'Use source timestamps, per-window reasons, explicit human references and the frozen task profile.'),
            ('Separate consent and evaluation.', 'Raw camera retention and cloud requests are opt-in. Hold out whole sessions and keep private recordings out of shared copies.'),
        ])),
        (15, 'End', card('A measurable feedback loop', 'FOCUSBUDDY AND LOOPY', [
            ('Observe, decide, respond, measure.', 'Recorded trials establish the sensing and decision paths under tested conditions. Future wider testing should measure false interruptions and real end-to-end latency.'),
        ])),
    ]
    pending = output / 'FocusBuddy_evidence_cut_pending.mp4'
    writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError('Could not open MP4 output')
    timeline = []
    elapsed = 0
    try:
        for seconds, description, contents in segments:
            entry = {'start_seconds': elapsed, 'end_seconds': elapsed + seconds, 'description': description}
            if isinstance(contents, tuple):
                source, clip_start, frame = contents
                render_excerpt(writer, source, clip_start, seconds, frame)
                entry.update(source=relative(source), source_start_seconds=clip_start, source_end_seconds=clip_start + seconds)
            else:
                render_card(writer, contents, seconds)
            timeline.append(entry)
            elapsed += seconds
    finally:
        writer.release()
    check = cv2.VideoCapture(str(pending))
    expected_frames = elapsed * FPS
    frames = 0
    while check.grab():
        frames += 1
    check.release()
    if frames != expected_frames or elapsed > 300:
        raise RuntimeError(f'Video verification failed: {frames} decoded frames, expected {expected_frames}')
    pending.rename(video)
    all_sources = [first, third, *(local(p) for p in (first_fusion, fusion_score, main_score, scene_score))]
    source_hashes = {}
    for path in all_sources:
        with path.open('rb') as source:
            source_hashes[relative(path)] = sha256(source.read()).hexdigest()
    receipt_file.write_text(json.dumps({'state': 'silent_local_rough_cut', 'duration_seconds': elapsed,
        'decoded_frames': frames, 'fps': FPS, 'size': [WIDTH, HEIGHT], 'hardware_clip_present': False,
        'timeline': timeline, 'source_sha256': source_hashes}, indent=2) + '\n', encoding='utf-8')
    print(f'{video}: {elapsed} s, {frames} frames')


if __name__ == '__main__':
    main()
