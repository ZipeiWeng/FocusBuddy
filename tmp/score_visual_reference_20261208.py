"""Score existing derived model outputs on exposed development labels only."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.evaluate_live_pipeline import write_evaluation

RUN = local_path(ROOT / 'data/Camera/cameraActivityDataCollection/verification/improvement_runs/visual_reference_20261208T224958Z_ee6deadd')
REFS = local_path(ROOT / 'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e/human_references.json')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='append')
    args = parser.parse_args()
    entries = []
    for directory in [local_path(value) for value in args.run] if args.run else [RUN]:
        for name in ('candidate_vs_frozen_yolo_common_dedup.json', 'fusion_vs_frozen_yolo_common_dedup.json'):
            source = directory / name
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            result = write_evaluation(source, directory / 'evaluations', REFS, match_iou=.5)
            assert hashlib.sha256(source.read_bytes()).hexdigest() == before
            entries.append({'manifest': str(source), 'manifest_sha256': before, 'directory': result['directory'],
                'metrics': result['metrics'], 'labelled_observation_count': result['labelled_observation_count'],
                'role': 'exposed_development_not_final_test', 'api_calls': 0})
    print(json.dumps(entries, ensure_ascii=False, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
