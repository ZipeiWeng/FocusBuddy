"""Audit only this completed local retake: no camera, API, models or training."""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path

RUN='data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261209T071309Z_0d8d2f13c7'


def audit():
    import cv2
    import numpy as np
    root=local_path(ROOT/RUN);original_hashes={}
    def read(path):
        data=path.read_bytes();original_hashes[path]=hashlib.sha256(data).hexdigest()
        return data
    def load(path):return json.loads(read(path).decode('utf-8-sig'))
    counts=Counter();events={};last=None
    csv.field_size_limit(16*1024*1024)
    for path in sorted((root/'verification').rglob('camera_verification_v1_*.csv')):
        data=read(path)
        for row in csv.DictReader(data.decode('utf-8-sig').splitlines()):
            counts[row['event_type']]+=1
            item=json.loads(row['evidence_json'])
            if row['event_type']=='verification_result':
                identifier=item['request_id']
                if identifier in events:raise ValueError('Duplicate request-result event')
                events[identifier]=item
            elif row['event_type']=='observation':last=item
    requests=[]
    for identifier,event in events.items():
        result=event.get('result') or {}
        requests.append({'request_id':identifier,'source_frame_id':event.get('frame_id'),
            'status':result.get('status'),'response_status':result.get('response_status'),
            'schema_validated':result.get('schema_validated'),'error_code':result.get('error_code'),
            'network_request_attempted':result.get('network_request_attempted'),
            'is_mock':result.get('is_mock'),'model':result.get('model'),
            'usage':result.get('usage'),'estimated_cost_usd':result.get('estimated_cost_usd'),
            'latency_ms':result.get('latency_ms')})
    plans=[load(path) for path in root.rglob('control_plan.json')]
    if len(plans)!=1:raise ValueError('Expected one controlled trial plan')
    configuration=plans[0]['request_config']
    ledger=[]
    for path in root.rglob('controlled_budget.sqlite3'):
        raw=read(path)
        # SQLite file URI parsing rejects Win32 extended-path authorities.
        # Audit an exact short local copy rather than opening the original RW.
        with tempfile.TemporaryDirectory(prefix='FocusBuddyLedgerAudit_') as temporary:
            short=Path(temporary)/'ledger.sqlite3';short.write_bytes(raw)
            for suffix in ('-wal','-shm'):
                sidecar=Path(str(path)+suffix)
                if sidecar.is_file():Path(str(short)+suffix).write_bytes(read(sidecar))
            connection=sqlite3.connect(short.as_uri()+'?mode=ro',uri=True)
            try:
                rows=connection.execute('SELECT request_id,cost,actual_known,status FROM requests ORDER BY request_id').fetchall()
            finally:connection.close()
        ledger.extend({'request_id':row[0],'estimated_cost_usd':row[1],
                       'usage_known':bool(row[2]),'status':row[3]} for row in rows)
    media=[]
    media_paths=sorted((root/'camera_test_media').rglob('manifest.json'))+sorted((root/'capture_video').rglob('manifest.json'))
    for path in media_paths:
        value=load(path)
        if value.get('closed') is not True:raise ValueError('Recording is still live')
        video=path.parent/value['video_path'];raw_video=read(video)
        with tempfile.TemporaryDirectory(prefix='FocusBuddyReadOnlyAudit_') as temporary:
            short=Path(temporary)/'audit.avi';short.write_bytes(raw_video)
            capture=cv2.VideoCapture(str(short));opened=capture.isOpened()
            fps=capture.get(cv2.CAP_PROP_FPS);header_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            decoded=0;dimensions=set()
            while True:
                ok,image=capture.read()
                if not ok:break
                decoded+=1;dimensions.add((int(image.shape[1]),int(image.shape[0])))
            capture.release()
        snapshots=[]
        for item in value.get('snapshots',[]):
            checks=[]
            for kind in ('original','comparison'):
                target=item.get(kind)
                if not target:continue
                raw=read(path.parent/target['path']);image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                checks.append({'kind':kind,'file_sha_matches':hashlib.sha256(raw).hexdigest()==target.get('png_sha256'),
                    'decoded':image is not None,'pixel_sha_matches':bool(image is not None and
                    hashlib.sha256(image.tobytes()).hexdigest()==target.get('pixels_sha256'))})
            snapshots.append({'frame_id':item.get('frame_id'),'status':item.get('status'),'images':checks})
        media.append({'manifest':str(path.relative_to(root)),'video_path':str(video.relative_to(root)),
            'closed':value['closed'],'video_failed':value.get('video_failed'),'error_count':value.get('error_count'),
            'opened':opened,'fps':fps,'header_frame_count':header_frames,'decoded_frames':decoded,
            'manifest_frame_count':value['video_frame_count'],
            'fully_decoded':opened and decoded==header_frames==value['video_frame_count'],
            'dimensions':sorted(dimensions),'manifest_video_size':value.get('video_size'),
            'decoded_duration_seconds':decoded/fps if fps else None,
            'manifest_encoded_duration_seconds':value.get('encoded_duration_seconds'),
            'source_wall_time_seconds':value.get('video_wall_time_span_seconds'),
            'source_observations':value.get('observed_source_frame_count'),
            'repeated_video_frames':value.get('repeated_video_frame_count'),
            'snapshot_pairs':len(snapshots),'snapshot_image_count':sum(len(x['images']) for x in snapshots),
            'snapshot_checks':snapshots,'video_sha256':hashlib.sha256(raw_video).hexdigest()})
    source_checks=[]
    for path in (root/'verification'/'live_trials').rglob('manifest.json'):
        trial=load(path)
        if trial.get('closed') is not True:raise ValueError('Source trial is still live')
        for record in trial.get('records',[]):
            source=record.get('source') or {};event=events.get(record['request_id'])
            if not source or event is None:
                source_checks.append({'request_id':record['request_id'],'valid':False});continue
            raw=read(path.parent/source['image_path']);image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            valid=(image is not None and hashlib.sha256(raw).hexdigest()==source['image_sha256'] and
                hashlib.sha256(image.tobytes()).hexdigest()==source['source_frame_sha256'] and
                event.get('source_frame_sha256')==source['source_frame_sha256'] and
                event.get('frame_id')==source['frame_id'] and event.get('sample_id')==source['sample_id'])
            source_checks.append({'request_id':record['request_id'],'frame_id':source['frame_id'],'valid':valid})
    estimated=sum(item['estimated_cost_usd'] or 0 for item in requests)
    unknown_costs=sum(item['estimated_cost_usd'] is None for item in requests)
    usage={key:sum((item['usage'] or {}).get(key,0) for item in requests)
           for key in ('input_tokens','output_tokens','total_tokens')}
    unchanged=all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in original_hashes.items())
    if not unchanged:raise ValueError('Input changed during this audit; refusing a finalized report')
    stats=(last or {}).get('stats') or {}
    result={'schema_version':'camera_runtime_readonly_audit_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_run':str(root),'event_counts':dict(counts),'api_result_count':len(requests),
        'network_attempt_confirmed_count':sum(item['network_request_attempted'] is True for item in requests),
        'completed_response_count':sum(item['response_status']=='completed' and not item['error_code'] for item in requests),
        'classification_status_counts':dict(Counter(item['status'] for item in requests)),
        'requests':requests,'total_usage':usage,'estimated_cost_usd':estimated,
        'unknown_usage_cost_requests':unknown_costs,'authorized_estimated_cap_usd':1.,
        'recorded_request_limits':configuration,'within_recorded_and_authorized_limits':
            len(requests)<=min(4,configuration['daily_call_limit'],configuration['hourly_call_limit']) and
            unknown_costs==0 and estimated<=min(1.,configuration['daily_cost_limit_usd'],configuration['hourly_cost_limit_usd']) and
            all(item['estimated_cost_usd']<=configuration['max_request_cost_usd'] for item in requests),
        'ledger':ledger,'ledger_matches_result_costs':len(ledger)==len(requests) and
            abs(sum(item['estimated_cost_usd'] for item in ledger)-estimated)<1e-10,
        'final_runtime_counts':{key:stats.get(key) for key in ('api_calls','completed_requests','network_request_attempts','provider_errors','budget_rejections','budget_ledger_errors')},
        'source_frame_checks':source_checks,'media':media,'original_inputs_unchanged':unchanged,
        'checked_input_sha256':{str(path.relative_to(root)):digest for path,digest in original_hashes.items()},
        'limitations':['Costs are recorded token-based estimates, not a billing-statement confirmation.',
            'Completed/ambiguous model responses are successful transport, not proof of correct object identities.',
            'Encoded preview frames can repeat a held inference result; encoded FPS is not inference FPS.',
            'Full local file decoding confirms readable frames/counts, not visual correctness or complete physical-action coverage.'],
        'new_api_calls':0,'camera_connections':0,'training_started':False,'postprocessing_started':False}
    output=root/'runtime_audit.json'
    with output.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'audit':str(output),'api_results':len(requests),'completed':result['completed_response_count'],
        'status_counts':result['classification_status_counts'],'usage':usage,'estimated_cost_usd':estimated,
        'within_limits':result['within_recorded_and_authorized_limits'],'ledger_cost_matches':result['ledger_matches_result_costs'],
        'source_checks_valid':all(item['valid'] for item in source_checks),
        'media':[{key:item[key] for key in ('video_path','fully_decoded','decoded_frames','decoded_duration_seconds','dimensions',
                                           'source_observations','repeated_video_frames','snapshot_pairs','snapshot_image_count')}
                 for item in media],'original_inputs_unchanged':unchanged,'new_api_calls':0},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':audit()
