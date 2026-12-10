"""Admit an explicitly requested, fully user-drawn development training frame.

This never opens a device, uploads pictures or trains. Existing original images
and the review audit are revalidated by the same source-isolated admission code.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def admit(plan_path,arm,review_directory,*,crop_around_class=None,source_ids=None,shared_human_feedback=False):
    from data_collection.Camera.ai_pose_paths import local_path
    from data_collection.Camera.camera_ai_value_experiment import ABCStudyRecorder,load_plan,read_records
    from data_collection.Camera.camera_learning_admission import AdmissionStore
    from data_collection.Camera.camera_reviewed_training_export import _load_selected
    from data_collection.Camera.camera_user_review_learning import _load_user_selection
    from data_collection.Camera.verification_scene_review import _source_pixels
    from data_collection.Camera.evaluate_live_pipeline import _identity
    plan=load_plan(plan_path)
    if arm not in ('B','C','both')or plan['simulation']:raise ValueError('Only real private B/C development reviews can be admitted')
    if (arm=='both')is not(shared_human_feedback is True):
        raise ValueError('Both arms require explicit --shared-human-feedback; it cannot silently change a single-arm review')
    owners=('B','C')if arm=='both'else(arm,)
    stores={owner:AdmissionStore(local_path(plan['arms'][owner]['training_root'])/'admissions',
        source_policy='user_only'if owner=='B'else'ai_and_user',allow_training_images=True)for owner in owners}
    directory=local_path(review_directory).resolve()
    if not shared_human_feedback and not directory.is_relative_to((stores[arm].root/'manual_reviews').resolve()):
        raise ValueError('Review belongs to another branch')
    review_path=directory/'independent_ground_truth.json';raw=review_path.read_bytes();value=json.loads(raw)
    sources=value.get('sources');rows=[row for row in read_records(plan_path)if row['kind']=='frame']
    if not isinstance(sources,list)or not sources or len(sources)>128:
        raise ValueError('A bounded nonempty list of reviewed source images is required')
    indexed={source.get('source_id'):source for source in sources if isinstance(source,dict)}
    if len(indexed)!=len(sources)or any(not isinstance(key,str)or not key for key in indexed):
        raise ValueError('Review source identifiers must be distinct nonempty strings')
    chosen=list(indexed)if source_ids is None else source_ids
    if not isinstance(chosen,list)or not chosen or len(set(chosen))!=len(chosen)or any(key not in indexed for key in chosen):
        raise ValueError('Select distinct existing source IDs')
    prepared=[]
    # Validate the entire requested batch before creating a fork or admitting
    # its first frame. A bad later image cannot silently yield a partial batch.
    for identifier in chosen:
        source=indexed[identifier];identity=_identity(source)
        matching=[row for row in rows if _identity(row['source_identity'])==identity and
            row['data_role']=='development'and row['phase']=='runtime']
        if not matching:raise ValueError('This exact original was not recorded in development')
        if any(row['data_role']=='final_test'and(source['source_frame_sha256']==row['source_identity']['source_frame_sha256']or
                source['session_id']==row['source_identity']['session_id'])for row in rows):
            raise ValueError('Held-out sources cannot enter training')
        environment=matching[-1]['environment_id']
        if source.get('environment_id',environment)!=environment:raise ValueError('Review environment differs from exact recorded development source')
        selection={'review_directory':str(directory),'source_ids':[identifier],'environment_id':environment,'split':'train'}
        if crop_around_class is not None:selection['exclude_unresolved_around_class']=crop_around_class
        if shared_human_feedback:
            items,_=_load_selected(selection,{})
            if any(obj.get('source')in('AI','ai','hand_roi')or obj.get('label_source')in('AI','AI_PSEUDO_LABEL')or
                    obj.get('verification_status')=='PSEUDO_LABEL'for obj in source.get('objects',[])):
                raise ValueError('Only independently human-verified full annotations may be shared')
            prepared.append((source,selection,matching[-1],items[0]))
        else:
            _load_user_selection(stores[arm],selection)
            prepared.append((source,selection,matching[-1],None))
    if review_path.read_bytes()!=raw:raise ValueError('Human review changed during batch validation')
    # Require the live writer to finish first, then record actual extra human
    # intervention. No invented annotation duration or unrecorded free labels.
    receipts=[]
    with ABCStudyRecorder(plan_path)as recorder:
        for source,selection,matching,item in prepared:
            for owner in owners:
                store=stores[owner];selected=selection
                if review_path.read_bytes()!=raw:raise ValueError('Human review changed before admission')
                if shared_human_feedback:
                    # Fork the original pixels and unchanged human audit, never
                    # present cropped pixels as an original source identity.
                    pixels=_source_pixels(directory,source)
                    fork=store.create_user_review(pixels,source,user_initiated=True,environment_id=selection['environment_id'])
                    fork_path=local_path(fork['review_directory'])/'independent_ground_truth.json'
                    metadata=json.loads(fork_path.read_bytes());target=metadata['sources'][0]
                    for key in('objects','complete','completeness_reviewer','completeness_at_utc','unlocalized_pending'):
                        if key in source:target[key]=deepcopy(source[key])
                    metadata['shared_human_feedback_origin']={'review_path':str(review_path),
                        'review_sha256':hashlib.sha256(raw).hexdigest(),'source_id':source['source_id'],
                        'explicit_user_shared_training':True,'shared_to_arms':['B','C'],'not_ai_feedback':True}
                    fork_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
                    selected={'review_directory':fork['review_directory'],'source_ids':['F0001'],
                        'environment_id':selection['environment_id'],'split':'train'}
                    if crop_around_class is not None:selected['exclude_unresolved_around_class']=crop_around_class
                    fork_item,_=_load_user_selection(store,selected)
                    # Each private arm must reproduce exactly the same safe
                    # crop, labels and coordinate transform validated above.
                    for key in('training_width','training_height','training_frame_sha256','training_crop','annotations','image'):
                        if fork_item[key]!=item[key]:raise ValueError('Shared human training pixels or labels changed during private fork')
                result=store.admit_reviewed_frame(selected,user_initiated=True)
                recorder.record_event(owner,'note',source_identity=result['source_identity'],phase='runtime',round_number=matching['round_number'],
                    note_type='user_manual_box_review_admitted',manual_annotation_seconds=None,
                    manual_annotation_time_measured=False,annotation_complete=True,human_box_count=len(result['annotations']),
                    training_crop_requested_class=crop_around_class,shared_human_feedback=shared_human_feedback,
                    shared_human_review_sha256=hashlib.sha256(raw).hexdigest()if shared_human_feedback else None,
                    shared_human_source_id=source['source_id']if shared_human_feedback else None,
                    label_assistance_source_sha256=[source['source_frame_sha256']],training_started=False)
                receipts.append({'arm':owner,'source_id':source['source_id'],**{key:result[key]for key in
                    ('status','manifest_path','learning_source_policy','collection_scope','training_started')}})
    if len(receipts)==1:return {key:value for key,value in receipts[0].items()if key not in('arm','source_id')}
    return {'status':'ADMITTED_REVIEWED_FRAMES','admitted_frames':len(prepared),'admission_count':len(receipts),
        'shared_human_feedback':shared_human_feedback,'items':receipts,'training_started':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--arm',choices=('B','C','both'),required=True)
    parser.add_argument('--review-directory',required=True)
    parser.add_argument('--source-id',action='append',help='Explicit source IDs; default is every image in the completed review')
    parser.add_argument('--shared-human-feedback',action='store_true',help='Explicitly share the same complete human annotations to independent B/C stores')
    parser.add_argument('--crop-around-class',help='Use a verified original-pixel crop around this class that avoids all human-marked unresolved regions')
    options=parser.parse_args(argv)
    result=admit(options.plan,options.arm,options.review_directory,crop_around_class=options.crop_around_class,
        source_ids=options.source_id,shared_human_feedback=options.shared_human_feedback)
    print(json.dumps(result,ensure_ascii=False));return result


if __name__=='__main__':main()
