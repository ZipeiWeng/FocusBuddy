"""Copy this evaluation to a short local path, without touching its sources."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path

review = local_path(PROJECT / 'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e')
source = review / 'evaluations/evaluation_6c22a97770da'
output = local_path(PROJECT / 'data/Camera/comparison_exports/human_eval_20261208_9c23e19e')
output.mkdir(parents=True, exist_ok=False)
(output / '.gitignore').write_text('*\n', encoding='utf-8')
copied = []
for root, name in [(source,n) for n in ('metrics.csv','diagnostics.json','summary.json','frame_predictions.csv')] + [
    (review,'original_annotation_snapshot.json'), (review,'completion_evaluation_audit.json')]:
    data = (root / name).read_bytes()
    with (output / name).open('xb') as stream:
        stream.write(data)
    digest = hashlib.sha256(data).hexdigest()
    assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    copied.append({'source':str(root/name),'name':name,'sha256':digest})
report = (source / 'comparison_report_zh.md').read_text(encoding='utf-8')
report = report.replace('(../../original_annotation_snapshot.json)', '(original_annotation_snapshot.json)')
with (output / 'report_zh.md').open('x', encoding='utf-8') as stream:
    stream.write(report)
with (output / 'export_manifest.json').open('x', encoding='utf-8') as stream:
    json.dump({'created_at_utc':datetime.now(timezone.utc).isoformat(),'evaluation_source':str(source),
        'files':copied,'report_local_snapshot_link_adjusted':True,'sources_modified':False,'new_api_calls':0},
        stream,ensure_ascii=False,indent=2)
print(json.dumps({'report':str(output/'report_zh.md'),'verified_copies':len(copied),'sources_modified':False}))
