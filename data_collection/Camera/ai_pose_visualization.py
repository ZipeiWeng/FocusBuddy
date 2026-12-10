"""Deterministic local review images for AI reference labels, never Ground Truth.

The source PNG is hash/dimension checked and is never modified. This module
does not call an AI service, open a camera, infer coordinates, or save video.
An uncertain AI joint stays unplotted even if a malformed response supplied
coordinates. Model hypotheses and accepted coordinates are distinct layers.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from numbers import Integral
import re
import textwrap
from typing import Any, Mapping
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


JOINTS = {11: 'L shoulder', 12: 'R shoulder', 13: 'L elbow',
          14: 'R elbow', 15: 'L wrist', 16: 'R wrist'}
CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
LEFT_IDS = frozenset((11, 13, 15))
LEFT_COLOUR, RIGHT_COLOUR = (0, 210, 255), (255, 180, 70)
RAW_COLOUR, REJECTED_COLOUR, AI_COLOUR = (145, 145, 145), (110, 110, 255), (100, 240, 100)
HEADER_HEIGHT, PANEL_HEADER_HEIGHT, PANEL_FOOTER_HEIGHT, FOOTER_HEIGHT = 70, 64, 80, 50


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted if math.isfinite(converted) else None


def _dimensions(sample: Mapping[str, Any]) -> tuple[int, int]:
    width, height = sample.get('width', sample.get('frame_width')), sample.get('height', sample.get('frame_height'))
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1 for value in (width, height)):
        raise ValueError('Source width and height must be positive integers')
    return int(width), int(height)


def _unique_points(points) -> dict[int, Mapping[str, Any]]:
    eligible = [point for point in points or () if isinstance(point, Mapping) and
                isinstance(point.get('landmark_id'), Integral) and
                not isinstance(point.get('landmark_id'), bool) and
                point.get('landmark_id') in JOINTS and point.get('pose_index', 0) == 0]
    counts = Counter(int(point['landmark_id']) for point in eligible)
    return {int(point['landmark_id']): point for point in eligible if counts[int(point['landmark_id'])] == 1}


def _pixel_position(point, width, height, *, normalized=False, analysis=False):
    if point is None:
        return None
    axes = ('analysis_x', 'analysis_y') if analysis and (
        'analysis_x' in point or 'analysis_y' in point) else ('x', 'y') if normalized else ('x_px', 'y_px')
    x, y = (_finite(point.get(axis)) for axis in axes)
    if x is None or y is None:
        return None
    if normalized:
        if not (0 <= x < 1 and 0 <= y < 1):
            return None
        x, y = x * width, y * height
        return min(width - 1, int(round(x))), min(height - 1, int(round(y)))
    if not (0 <= x < width and 0 <= y < height):
        return None
    return min(width - 1, int(round(x))), min(height - 1, int(round(y)))


def _read_source(sample, cv2, np):
    width, height = _dimensions(sample)
    path = local_path(sample['image_path'])
    expected = str(sample.get('image_sha256', '')).lower()
    if len(expected) != 64 or any(letter not in '0123456789abcdef' for letter in expected):
        raise ValueError('A verified source PNG SHA-256 is required')
    if not path.is_file():
        return np.zeros((height, width, 3), np.uint8), 'SOURCE MISSING - not evaluable', False
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Source image SHA-256 changed; refuse edited or mismatched evidence')
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Verified source bytes are not a readable image')
    if image.shape != (height, width, 3):
        raise ValueError('Source image dimensions differ from the annotation sample')
    return image, 'Unannotated source; source pixels unchanged', True


def _text(cv2, image, value, xy, *, scale=.42, colour=(230, 230, 230)):
    # Input labels are metadata; rendering them never invokes code or an API.
    value = str(value).replace('\n', ' ').replace('\r', ' ')
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def _draw_ai(source, annotation, cv2, *, min_ai_confidence):
    output = source.copy()
    height, width = source.shape[:2]
    points = _unique_points(annotation.get('joints'))
    sides_uncertain = (annotation.get('anatomical_sides_unambiguous') is False or
                       bool(annotation.get('left_right_uncertain')) or
                       bool(annotation.get('anatomical_sides_uncertain')))
    ai_ok = str(annotation.get('status', '')).lower() in ('ok', 'success') and not sides_uncertain
    usable, notes = {}, []
    for identifier, label in JOINTS.items():
        point = points.get(identifier)
        confidence = _finite(point.get('confidence')) if point else None
        position = _pixel_position(point, width, height)
        visibility = str(point.get('visibility', 'missing')) if point else 'missing'
        accepted = (ai_ok and visibility == 'visible' and confidence is not None and
                    min_ai_confidence <= confidence <= 1 and position is not None)
        if accepted:
            usable[identifier] = position
        else:
            explanation = ('anatomical sides uncertain' if sides_uncertain else
                           'AI unavailable' if not ai_ok else visibility)
            if ai_ok and visibility == 'visible':
                explanation = 'low confidence' if confidence is None or confidence < min_ai_confidence else 'invalid position'
            notes.append(label + '=' + explanation)
    for first, second in CONNECTIONS:
        if first in usable and second in usable:
            cv2.line(output, usable[first], usable[second], AI_COLOUR, 1, cv2.LINE_AA)
    for identifier, position in usable.items():
        cv2.circle(output, position, 3, AI_COLOUR, -1, cv2.LINE_AA)
        _text(cv2, output, JOINTS[identifier], (max(0, position[0] - 32), max(10, position[1] - 5)), scale=.28, colour=AI_COLOUR)
    return output, f'Usable AI references {len(usable)}/6; confidence >= {min_ai_confidence:g}', notes


def _draw_model(source, branch, cv2):
    output = source.copy()
    height, width = source.shape[:2]
    raw, filtered = branch.get('raw') or {}, branch.get('filtered') or {}
    raw_points = _unique_points(raw.get('landmarks')) if raw.get('status') == 'OK' else {}
    same_timestamp = (raw.get('timestamp_ms') is None or filtered.get('timestamp_ms') is None or
                      raw['timestamp_ms'] == filtered['timestamp_ms'])
    filtered_points = _unique_points(filtered.get('landmarks')) if (
        raw.get('status') == 'OK' and filtered.get('status') == 'OK' and same_timestamp) else {}
    hypotheses = {identifier: position for identifier, point in raw_points.items()
                  if (position := _pixel_position(point, width, height, normalized=True)) is not None}
    accepted = {identifier: position for identifier, point in filtered_points.items()
                if point.get('reliable') and
                (position := _pixel_position(point, width, height, normalized=True, analysis=True)) is not None}
    for first, second in CONNECTIONS:
        if first in hypotheses and second in hypotheses:
            cv2.line(output, hypotheses[first], hypotheses[second], RAW_COLOUR, 1, cv2.LINE_AA)
    for position in hypotheses.values():
        cv2.circle(output, position, 2, RAW_COLOUR, -1, cv2.LINE_AA)
    for first, second in CONNECTIONS:
        if first in accepted and second in accepted:
            colour = LEFT_COLOUR if first in LEFT_IDS else RIGHT_COLOUR
            cv2.line(output, accepted[first], accepted[second], colour, 2, cv2.LINE_AA)
    notes = []
    for identifier, label in JOINTS.items():
        if identifier in accepted:
            position = accepted[identifier]
            colour = LEFT_COLOUR if identifier in LEFT_IDS else RIGHT_COLOUR
            cv2.circle(output, position, 3, colour, -1, cv2.LINE_AA)
            _text(cv2, output, label, (max(0, position[0] - 32), max(10, position[1] - 5)), scale=.28, colour=colour)
        else:
            point = filtered_points.get(identifier)
            state = str(point.get('reliability_status', 'rejected')) if point else 'missing'
            notes.append(label + '=' + state)
            if identifier in hypotheses:
                cv2.circle(output, hypotheses[identifier], 4, REJECTED_COLOUR, 1, cv2.LINE_AA)
    status = f"Model {raw.get('status', 'NOT_RUN')} | raw hypotheses {len(hypotheses)}/6 | accepted {len(accepted)}/6"
    return output, status, notes


def render_annotation_comparison(sample, annotation, *, cv2_module=None,
                                 min_ai_confidence=.7, panel_width=480):
    """Original / AI reference / Full / Heavy, with no invented source pixels.

    ``sample.image_path`` must already be resolved by the manifest reader. A
    missing source produces an explicitly empty review card; changed hashes,
    unreadable bytes and inconsistent dimensions raise instead of hiding it.
    """
    if cv2_module is None:
        import cv2 as cv2_module
    import numpy as np
    cv2 = cv2_module
    threshold = _finite(min_ai_confidence)
    if threshold is None or not 0 <= threshold <= 1:
        raise ValueError('min_ai_confidence must be in [0,1]')
    if not isinstance(panel_width, Integral) or isinstance(panel_width, bool) or panel_width < 160:
        raise ValueError('panel_width must be an integer >= 160')
    annotation = annotation or {'status': 'missing', 'joints': []}
    if annotation.get('sample_id') not in (None, sample.get('sample_id')):
        raise ValueError('AI labels belong to a different sample')
    if annotation.get('image_sha256') not in (None, sample.get('image_sha256')):
        raise ValueError('AI labels belong to a different image SHA-256')
    original, source_status, available = _read_source(sample, cv2, np)
    width, height = original.shape[1], original.shape[0]
    view_height = round(height * panel_width / width)
    pair = sample.get('pair_frame') or {}
    for key in ('session_id', 'frame_id', 'timestamp_utc'):
        if key in sample and key in pair and sample[key] != pair[key]:
            raise ValueError('Source and paired model outputs disagree on ' + key)
    if pair.get('frame_width', width) != width or pair.get('frame_height', height) != height:
        raise ValueError('Source dimensions differ from paired model outputs')
    branches = pair.get('branches') or {}
    if available:
        ai = _draw_ai(original, annotation, cv2, min_ai_confidence=threshold)
        if pair.get('comparison_eligible') is False:
            full = heavy = (original.copy(), 'NOT EVALUABLE - shared person crop unavailable',
                            ['Model coordinates suppressed: paired comparison is ineligible'])
        else:
            full = _draw_model(original, branches.get('full') or {}, cv2)
            heavy = _draw_model(original, branches.get('heavy') or {}, cv2)
    else:
        # Never paint plausible joints over a missing-image placeholder.
        ai = full = heavy = (original.copy(), source_status, ['Source missing: all coordinates unevaluable'])
    views = [('Original - no annotations', original, source_status, []),
             ('AI reference - NOT verified GT', ai[0], ai[1], ai[2]),
             ('Full + Crop + Reliability', full[0], full[1], full[2]),
             ('Heavy + Crop + Reliability', heavy[0], heavy[1], heavy[2])]
    panels = []
    tile_height = PANEL_HEADER_HEIGHT + view_height + PANEL_FOOTER_HEIGHT
    for title, picture, status, notes in views:
        panel = np.zeros((tile_height, int(panel_width), 3), np.uint8)
        _text(cv2, panel, title, (9, 23), scale=.5)
        _text(cv2, panel, status, (9, 48), scale=.34)
        panel[PANEL_HEADER_HEIGHT:PANEL_HEADER_HEIGHT + view_height] = cv2.resize(picture, (int(panel_width), view_height))
        if notes:
            lines = textwrap.wrap('; '.join(notes), width=max(30, int(panel_width) // 5))
            for index, line in enumerate(lines[:4]):
                _text(cv2, panel, line, (9, PANEL_HEADER_HEIGHT + view_height + 17 + index * 17), scale=.31)
        panels.append(panel)
    body = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    image = np.zeros((HEADER_HEIGHT + body.shape[0] + FOOTER_HEIGHT, body.shape[1], 3), np.uint8)
    _text(cv2, image, 'FocusBuddy | AI reference labels - NOT human-verified Ground Truth', (10, 24), scale=.55)
    frame_id = sample.get('frame_id', sample.get('pair_frame', {}).get('frame_id', '?'))
    _text(cv2, image, f"Sample {sample.get('sample_id', '?')} | frame {frame_id} | {sample.get('timestamp_utc', '')}", (10, 44), scale=.35)
    _text(cv2, image, f"AI model: {annotation.get('model', 'unavailable')} | status: {annotation.get('status', 'missing')} | source {width}x{height}", (10, 61), scale=.35)
    image[HEADER_HEIGHT:HEADER_HEIGHT + body.shape[0]] = body
    footer_y = HEADER_HEIGHT + body.shape[0]
    _text(cv2, image, 'Model grey = raw hypotheses; colour = accepted; ring = rejected/unknown. L/R = subject anatomical side.', (10, footer_y + 19), scale=.38)
    _text(cv2, image, 'AI uncertain / occluded / low-confidence joints are not plotted. Differences alone do not establish accuracy.', (10, footer_y + 39), scale=.36)
    return image


def write_visualizations(output_dir, samples, annotations, *, cv2_module=None,
                         min_ai_confidence=.7, panel_width=480):
    """Explicit local PNG export; unique names never overwrite prior evidence."""
    if cv2_module is None:
        import cv2 as cv2_module
    indexed = {}
    for annotation in annotations:
        key = annotation.get('sample_id')
        if key in indexed:
            raise ValueError('Multiple AI annotations for one sample must be resolved before rendering')
        indexed[key] = annotation
    paths = []
    for sample in samples:
        image = render_annotation_comparison(sample, indexed.get(sample.get('sample_id')),
            cv2_module=cv2_module, min_ai_confidence=min_ai_confidence, panel_width=panel_width)
        ok, encoded = cv2_module.imencode('.png', image)
        if not ok:
            raise RuntimeError('AI reference review PNG encoding failed')
        identifier = re.sub(r'[^A-Za-z0-9_-]', '_', str(sample.get('sample_id', 'sample')))[:48] or 'sample'
        directory = local_path(output_dir)
        path = directory / f'ai_reference_comparison_{identifier}_{uuid4().hex[:10]}.png'
        directory.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(encoded.tobytes())
        paths.append(path)
    return paths
