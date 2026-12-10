"""Render saved development predictions only; never a live capture or AI call."""
from datetime import datetime, timezone
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import _source_pixels


def panel(pixels, records, title, color):
    image = pixels.copy()
    for item in records:
        if item.get('accepted') is False:
            continue
        box = item.get('bbox_xyxy')
        if not box or len(box) != 4:
            continue
        x1,y1,x2,y2 = map(lambda value:int(round(value)),box)
        visible = item.get('visibility','visible') == 'visible'
        shade = color if visible else (140,140,140)
        cv2.rectangle(image,(x1,y1),(x2,y2),shade,1)
        label = str(item.get('class_name') or '?')
        if not visible:
            label += ' [occluded/uncertain]'
        cv2.putText(image,label,(max(0,x1),max(9,min(image.shape[0]-3,y1+10))),
                    cv2.FONT_HERSHEY_SIMPLEX,.28,shade,1,cv2.LINE_AA)
    enlarged = cv2.resize(image,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((enlarged.shape[0]+52,enlarged.shape[1],3),dtype=np.uint8)
    canvas[52:] = enlarged
    cv2.putText(canvas,title,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.53,color,1,cv2.LINE_AA)
    cv2.putText(canvas,'Original 320 x 240; display enlarged only',(10,42),cv2.FONT_HERSHEY_SIMPLEX,.39,(190,190,190),1,cv2.LINE_AA)
    return canvas


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--save-previews',action='store_true',required=True)
    args=parser.parse_args(argv)
    source=local_path(args.manifest)
    encoded=source.read_bytes();manifest=json.loads(encoded)
    raw=source.parent/'raw_predictions.json'
    raw_bytes=raw.read_bytes();experiment=json.loads(raw_bytes)
    root=local_path(experiment['development']['directory'])
    review_path=root/'independent_ground_truth.json'
    review_bytes=review_path.read_bytes();review=json.loads(review_bytes)
    if hashlib.sha256(review_bytes).hexdigest()!=experiment['development']['annotation_sha256']:
        raise ValueError('Review changed after model inference')
    sources={value['source_id']:value for value in review['sources']}
    output=local_path(PROJECT/'data/Camera/comparison_exports')/('improvement_review_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    (output/'.gitignore').write_text('*\n',encoding='utf-8')
    pictures=[]
    for row in manifest['observations']:
        original=sources[row['source_id']]
        for key in ('session_id','frame_id','sample_id','source_frame_sha256'):
            if original[key]!=row[key]:
                raise ValueError('Original image and predicted source differ')
        pixels=_source_pixels(root,original)
        columns=[panel(pixels,row['local_predictions'],'Frozen YOLO26m + Hand ROI',(255,200,80)),
                 panel(pixels,row['effective_predictions'],'New LOCAL candidate (not cloud AI)',(70,220,255)),
                 panel(pixels,original['objects'],'User reference boxes',(210,150,255))]
        combined=np.concatenate(columns,axis=1)
        header=np.zeros((54,combined.shape[1],3),dtype=np.uint8)
        cv2.putText(header,f"OFFLINE DEVELOPMENT | {row['source_id']} | frame {row['frame_id']} | NOT held-out validation",(12,22),cv2.FONT_HERSHEY_SIMPLEX,.57,(235,235,235),1,cv2.LINE_AA)
        cv2.putText(header,'Same exact source image; panel colours identify sources, not correctness.',(12,43),cv2.FONT_HERSHEY_SIMPLEX,.48,(190,190,190),1,cv2.LINE_AA)
        combined=np.concatenate([header,combined],axis=0)
        ok,data=cv2.imencode('.png',combined)
        if not ok:
            raise RuntimeError('Could not encode comparison')
        name=f"{row['source_id']}_frame_{row['frame_id']}.png"
        target=output/name
        with target.open('xb') as stream:stream.write(data.tobytes())
        pictures.append({'file':name,'sha256':hashlib.sha256(data.tobytes()).hexdigest(),
                         'source_frame_sha256':row['source_frame_sha256'],'frame_id':row['frame_id']})
    assert source.read_bytes()==encoded and raw.read_bytes()==raw_bytes and review_path.read_bytes()==review_bytes
    report={'schema_version':'offline_development_comparison_preview_v1','source_manifest':str(source),
            'source_manifest_sha256':hashlib.sha256(encoded).hexdigest(),'candidate_provider_origin':experiment['provider_origin'] if 'provider_origin' in experiment else 'local_yoloe_visual_reference',
            'images':pictures,'camera_opened':False,'api_calls':0,'new_video_recorded':False,
            'not_live_recording':True,'not_final_holdout':True,'source_inputs_unchanged':True}
    (output/'preview_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'index.md').write_text('# 离线开发对比预览\n\n左：冻结原型。中：独立本地候选，不是云端 AI。右：用户参考框。图片颜色只区分来源，不代表判断正确。\n\n使用保存的同一张原图，无新录像，不是独立最终验收。\n\n'+'\n\n'.join(f"![frame {item['frame_id']}]({item['file']})" for item in pictures)+'\n',encoding='utf-8')
    print(json.dumps({'directory':str(output),'images':len(pictures),'source_inputs_unchanged':True},ensure_ascii=False))


if __name__=='__main__':main()
