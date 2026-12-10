"""Evaluate the user's completed eight-frame review; no model/API/camera.

The user explicitly replied '已完成' to the request to finish all eight frames.
Keep original GUI annotations untouched; record that chat confirmation in a
versioned derivative, never pretend the other seven GUI buttons were clicked.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import _source_pixels
from data_collection.Camera.verification_independent_review import mark_complete
from data_collection.Camera.evaluate_live_pipeline import write_evaluation
from scripts.prepare_live_pipeline_review import export

REVIEW = local_path(PROJECT / 'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48')
EVIDENCE = local_path(PROJECT / 'data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261208T143731Z_8a4773827c/verification/controlled_trials/controlled_20261208T143731Z_41ffaa2259/camera_verification_v1_2026-12-08.csv')


def write_new(path, value):
    with path.open('x', encoding='utf-8') as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


def main():
    original_path = REVIEW / 'independent_ground_truth.json'
    original = original_path.read_bytes()
    value = json.loads(original)
    if len(value['sources']) != 8 or any(not source.get('objects') for source in value['sources']):
        raise ValueError('Expected eight nonempty human annotated frames')
    for source in value['sources']:
        _source_pixels(REVIEW, source)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    directory = REVIEW / 'confirmed_reviews' / ('chat_' + stamp)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / '.gitignore').write_text('*\n', encoding='utf-8')
    (directory / 'original_annotation_snapshot.json').write_bytes(original)
    for source in value['sources']:
        relative = Path(source['image_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe original image path')
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REVIEW / relative, destination)
    received = datetime.now(timezone.utc).isoformat()
    confirmation = {'source': 'user_chat', 'user_message': '已完成',
        'scope': 'All eight annotated frames in the immediately preceding annotation request',
        'recorded_at_utc': received, 'gui_complete_before_chat': [s['source_id'] for s in value['sources'] if s.get('complete') is True],
        'original_review': str(REVIEW), 'original_annotation_sha256': hashlib.sha256(original).hexdigest(),
        'labels_or_boxes_inferred_by_assistant': False, 'not_a_simulated_gui_action': True}
    value['chat_completion_confirmation'] = confirmation
    value['audit'].append({'action': 'chat_completion_received', 'at_utc': received,
        'reviewer': 'human_user_chat_confirmation', 'message': '已完成',
        'source_ids': [s['source_id'] for s in value['sources']]})
    write_new(directory / 'independent_ground_truth.json', value)
    for source in value['sources']:
        mark_complete(directory, source['source_id'], confirmed=True, reviewer='human_user_chat_confirmation')
    after = json.loads((directory / 'independent_ground_truth.json').read_bytes())
    assert [s['objects'] for s in after['sources']] == [s['objects'] for s in value['sources']]
    references = directory / 'human_references.json'
    exported = export(directory, references)
    assert exported['reference_count'] == 8 and exported['excluded_count'] == 0
    result = write_evaluation(output_parent=directory / 'evaluations', reference_path=references,
                              match_iou=.5, evidence_csv=[EVIDENCE])
    assert original_path.read_bytes() == original
    audit = {'confirmation': confirmation, 'derived_review': str(directory), 'reference_export': exported,
        'evaluation_directory': result['directory'], 'original_annotations_unchanged': True,
        'human_box_count': sum(len(s['objects']) for s in after['sources']),
        'visibility_counts': dict(Counter(o['visibility'] for s in after['sources'] for o in s['objects'])),
        'label_names_unchanged': True, 'api_calls': 0, 'camera_opened': False, 'training_started': False}
    write_new(directory / 'completion_evaluation_audit.json', audit)
    print(json.dumps({**audit, **{k:v for k,v in result.items() if k not in ('frame_rows','metrics_by_condition','pipeline_states','state_counts')}},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
