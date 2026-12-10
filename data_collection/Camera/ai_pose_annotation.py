"""Opt-in AI-assisted reference annotation; human GT and old benchmarks untouched."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .ai_pose_sampling import default_args, capture_run, load_verified_samples, DEFAULT_DIRECTORY
    from .ai_pose_client import CloudPoseAnnotator, AnnotationServiceError, DEFAULT_MODEL, PROMPT_VERSION, PROMPT_SHA256, load_api_key, post_response
    from .ai_pose_evaluation import evaluate_samples, write_evaluation
    from .ai_pose_visualization import write_visualizations
else:
    from ai_pose_paths import local_path
    from ai_pose_sampling import default_args, capture_run, load_verified_samples, DEFAULT_DIRECTORY
    from ai_pose_client import CloudPoseAnnotator, AnnotationServiceError, DEFAULT_MODEL, PROMPT_VERSION, PROMPT_SHA256, load_api_key, post_response
    from ai_pose_evaluation import evaluate_samples, write_evaluation
    from ai_pose_visualization import write_visualizations


LABEL_FIELDS = ['reference_source','not_human_ground_truth','sample_id','image_sha256','model','response_id',
                'prompt_version','status','landmark_id','landmark_name','visibility','x_px','y_px','confidence','reason']
FATAL_CODES = frozenset(('credit_balance_exhausted','insufficient_quota','invalid_api_key','key_not_configured',
                         'model_not_found','permission_denied','rate_limit_exceeded','http_error','network_error'))


def load_samples(manifest):
    records=load_verified_samples(manifest)
    for record in records:
        record['width'],record['height']=record['frame_width'],record['frame_height']
        sidecar=json.loads(local_path(record['pair_path']).read_text(encoding='utf-8'))
        record['pair_frame']=sidecar['pair_frame']
    return records


def read_annotation_records(path):
    path=local_path(path)
    if not path.exists(): return []
    records=[]
    with path.open(encoding='utf-8') as stream:
        for number,line in enumerate(stream,1):
            if line.strip():
                try: records.append(json.loads(line))
                except ValueError: raise ValueError(f'Invalid annotation record at line {number}; retained without overwrite') from None
    return records


def latest_annotations(records, samples, model=None):
    sources={s['sample_id']:s for s in samples}
    current={}
    for record in records:
        source=sources.get(record.get('sample_id'))
        if source is None or record.get('image_sha256') != source['image_sha256']: continue
        if model is not None and record.get('requested_model',record.get('model')) != model: continue
        if record.get('prompt_sha256') != PROMPT_SHA256: continue
        current[record['sample_id']]=record
    return list(current.values())


def export_reference_csv(path, records):
    with local_path(path).open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=LABEL_FIELDS)
        writer.writeheader()
        for record in records:
            for point in record.get('joints') or []:
                row={key:record.get(key) for key in LABEL_FIELDS}
                row.update({key:point.get(key) for key in ('landmark_id','landmark_name','visibility','x_px','y_px','confidence','reason')})
                row.update(reference_source='ai_unverified',not_human_ground_truth=True)
                writer.writerow(row)


def annotate_manifest(args, *, client=None, preflight=None):
    if not args.allow_cloud_upload:
        raise PermissionError('No cloud request made: pass --allow-cloud-upload only after approving original-frame transmission')
    samples=load_samples(args.manifest)
    if len(samples)>args.max_images:
        raise ValueError(f'Manifest contains {len(samples)} images, above the explicit upload cap {args.max_images}')
    path=local_path(args.annotations or local_path(args.manifest).parent/'ai_annotations_v1.jsonl')
    records=read_annotation_records(path)
    cached=latest_annotations(records,samples,args.model)
    successful={r['sample_id'] for r in cached if r.get('status')=='ok'}
    pending=[s for s in samples if s['sample_id'] not in successful]
    plan={'provider':'OpenAI','endpoint':'https://api.openai.com/v1/responses','model':args.model,
          'original_images':len(samples),'already_annotated':len(successful),'images_to_send':len(pending),
          'sent_fields':['original_png','image_dimensions','fixed_joint_annotation_instructions'],
          'excluded_fields':['pair_frame','all_model_predictions','scenario_labels','paths','skeleton_overlays'],
          'reference_source':'ai_unverified','not_human_ground_truth':True,'store':False}
    print(json.dumps(plan,ensure_ascii=False),flush=True)
    if args.dry_run or not pending:
        return {'annotation_path':path,'image_annotation_attempts':0,'records':cached,'plan':plan}
    if client is None:
        # A tiny text-only check avoids sending a private image to an exhausted
        # or unauthenticated account. It is skipped for injected offline tests.
        key=load_api_key()
        if preflight is None:
            preflight=lambda: post_response({'model':args.model,'store':False,'input':'Reply OK.',
                'reasoning':{'effort':'none'},'max_output_tokens':32},key,args.timeout)
        preflight()
        client=CloudPoseAnnotator(model=args.model,allow_cloud_upload=True,timeout=args.timeout,key_provider=lambda:key)
    path.parent.mkdir(parents=True,exist_ok=True)
    sent, completed = 0, 0
    new_records=[]
    def annotate(sample):
        try:
            # Do not pass sample/pair_frame/**kwargs across this privacy boundary.
            result=client.annotate_image(image_path=sample['image_path'],image_sha256=sample['image_sha256'],
                                        width=sample['width'],height=sample['height'])
        except AnnotationServiceError as error:
            result={'status':'error','error_code':error.code,'http_status':error.http_status,
                    'joints':[],'model':args.model,'requested_model':args.model,
                    'prompt_version':PROMPT_VERSION,'prompt_sha256':PROMPT_SHA256,
                    'image_sha256':sample['image_sha256'],'reference_source':'ai_unverified','not_human_ground_truth':True}
        except Exception:
            # Do not print arbitrary exception text: transports and image loaders
            # may include private data. Keep completed samples resumable.
            result={'status':'error','error_code':'annotation_failed','joints':[],
                    'model':args.model,'requested_model':args.model,
                    'prompt_version':PROMPT_VERSION,'prompt_sha256':PROMPT_SHA256,
                    'image_sha256':sample['image_sha256'],'reference_source':'ai_unverified','not_human_ground_truth':True}
        result.update(sample_id=sample['sample_id'],session_id=sample['session_id'],frame_id=sample['frame_id'],
            provider='OpenAI',annotation_id=uuid4().hex,revision=1+sum(r.get('sample_id')==sample['sample_id'] for r in records),
            annotated_at_utc=datetime.now(timezone.utc).isoformat())
        return result
    # Submit a bounded number of jobs; fatal billing/auth failures stop further
    # submissions rather than uploading an entire batch to a broken account.
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, path.open('a',encoding='utf-8') as stream:
        iterator=iter(pending)
        futures={}
        for _ in range(min(args.concurrency,len(pending))):
            sample=next(iterator)
            futures[pool.submit(annotate,sample)]=sample
            sent+=1
        fatal=False
        while futures:
            future=next(as_completed(futures))
            futures.pop(future)
            record=future.result()
            new_records.append(record)
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush(); os.fsync(stream.fileno())
            completed+=1
            print(f"AI reference {completed}/{len(pending)}: {record['status']}",flush=True)
            fatal=fatal or record.get('error_code') in FATAL_CODES or record.get('http_status') in (401,403,429)
            if not fatal:
                sample=next(iterator,None)
                if sample is not None:
                    futures[pool.submit(annotate,sample)]=sample
                    sent+=1
    selected=latest_annotations(records+new_records,samples,args.model)
    csv_path=path.parent/('ai_reference_labels_'+uuid4().hex[:10]+'.csv')
    export_reference_csv(csv_path,selected)
    return {'annotation_path':path,'labels_csv':csv_path,'image_annotation_attempts':sent,
            'stopped_on_service_error':fatal,'records':selected,'plan':plan}


def evaluate_manifest(args):
    samples=load_samples(args.manifest)
    annotation_path=args.annotations or local_path(args.manifest).parent/'ai_annotations_v1.jsonl'
    annotations=latest_annotations(read_annotation_records(annotation_path),samples)
    results=evaluate_samples(samples,annotations,pixel_threshold=args.pixel_threshold,
                             min_ai_confidence=args.min_ai_confidence)
    manifest=json.loads(local_path(args.manifest).read_text(encoding='utf-8'))
    results['sampling_manifest']={'run_id':manifest.get('run_id'),'capture_status':manifest.get('capture_status'),
        'selection_summary':manifest.get('selection_summary',manifest.get('summary',{}))}
    output=local_path(args.output_dir or local_path(args.manifest).parent/'evaluation')
    paths=write_evaluation(output,results)
    pictures=write_visualizations(Path(output)/'visualizations',samples,annotations,
                                 min_ai_confidence=args.min_ai_confidence) if args.visualize else []
    print(json.dumps({'results':{key:str(value) for key,value in paths.items()},'visualizations':len(pictures),
        'sample_count':results['sample_count'],'usable_ai_reference_joint_count':results['usable_ai_reference_joint_count'],
        'review_sample_count':results['review_sample_count'],'not_human_ground_truth':True},ensure_ascii=False),flush=True)
    return paths


def get_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    capture=sub.add_parser('capture',help='Explicit local capture of diverse original frames; no cloud calls')
    capture.add_argument('--output-dir',type=Path,default=DEFAULT_DIRECTORY)
    capture.add_argument('--camera-url',default=default_args().camera_url)
    capture.add_argument('--camera-timeout',type=float,default=5)
    capture.add_argument('--target-count',type=int,default=25)
    capture.add_argument('--max-seconds',type=float,default=180)
    capture.add_argument('--stage-seconds',type=float,default=18)
    capture.add_argument('--min-interval',type=float,default=2)
    capture.add_argument('--no-preview',action='store_true')
    annotation=sub.add_parser('annotate',help='Explicitly authorized independent OpenAI original-image labels')
    annotation.add_argument('manifest',type=Path)
    annotation.add_argument('--allow-cloud-upload',action='store_true')
    annotation.add_argument('--model',default=DEFAULT_MODEL)
    annotation.add_argument('--max-images',type=int,default=25)
    annotation.add_argument('--concurrency',type=int,default=2)
    annotation.add_argument('--timeout',type=float,default=90)
    annotation.add_argument('--annotations',type=Path)
    annotation.add_argument('--dry-run',action='store_true')
    evaluation=sub.add_parser('evaluate',help='Local AI-reference metrics/review list and optional four-panel PNGs')
    evaluation.add_argument('manifest',type=Path)
    evaluation.add_argument('--annotations',type=Path)
    evaluation.add_argument('--output-dir',type=Path)
    evaluation.add_argument('--pixel-threshold',type=float,default=20)
    evaluation.add_argument('--min-ai-confidence',type=float,default=.7)
    evaluation.add_argument('--visualize',action='store_true')
    args=parser.parse_args(argv)
    if args.command=='capture':
        if not 20<=args.target_count<=30: parser.error('Choose approximately 20-30 representative frames')
        for name in ('max_seconds','stage_seconds','min_interval','camera_timeout'):
            if not math.isfinite(getattr(args,name)) or getattr(args,name)<=0: parser.error(name+' must be positive')
    elif args.command=='annotate':
        if not 1<=args.max_images<=30 or not 1<=args.concurrency<=4: parser.error('Invalid explicit image cap or concurrency')
        if not math.isfinite(args.timeout) or args.timeout<=0: parser.error('Timeout must be positive')
    else:
        if not math.isfinite(args.pixel_threshold) or args.pixel_threshold<0: parser.error('Pixel threshold must be nonnegative')
        if not math.isfinite(args.min_ai_confidence) or not 0<=args.min_ai_confidence<=1: parser.error('AI confidence must be in [0,1]')
    return args


def main(argv=None):
    args=get_args(argv)
    try:
        if args.command=='capture': capture_run(default_args(**vars(args)))
        elif args.command=='annotate':
            result=annotate_manifest(args)
            print(json.dumps({key:str(value) for key,value in result.items() if key not in ('records','plan')},ensure_ascii=False))
            if result.get('stopped_on_service_error') or any(record.get('status')!='ok' for record in result.get('records',[])):
                return 2
        else: evaluate_manifest(args)
    except AnnotationServiceError as error:
        print(json.dumps({'status':'api_blocked','error_code':error.code,'http_status':error.http_status,
            'camera_images_sent':0,'message':str(error)},ensure_ascii=False))
        return 2
    return 0


if __name__=='__main__': raise SystemExit(main())
