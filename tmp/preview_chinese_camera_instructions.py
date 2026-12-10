"""Render participant guidance only: no source image, camera, model or API."""
from pathlib import Path
import json
import sys
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_comparison import _chinese_action_prompt_block
from data_collection.Camera.verification_trial_live import ControlledSchedule,format_action_prompt

blocks=[];layouts=[]
def add(text):
    block,layout=_chinese_action_prompt_block(text,1180,cv2,np)
    assert layout['renderer']=='pillow','A real Chinese font is required for this preview'
    blocks.extend((block,np.full((10,1180,3),35,np.uint8)));layouts.append(layout)

add('中文动作提示预览（不是新一轮测试）\n准备动作 → 保持动作 → 本组已采集，可以放松')
schedule=ControlledSchedule(samples_per_stage=1,selection='best',prompt_language='zh')
frame=np.zeros((2,3,3),np.uint8)
for index,seconds in enumerate((0,30,60,90,120)):
    schedule.register(frame,dict(session_id='preview',frame_id=index,sample_id=str(index),received_monotonic=seconds))
    add(format_action_prompt(schedule.latest_label,selection='best',language='zh'))
image=np.vstack(blocks)
target=local_path(ROOT/'data/Camera/comparison_exports/chinese_action_prompt_preview_20261209.png')
target.parent.mkdir(parents=True,exist_ok=True)
ok,encoded=cv2.imencode('.png',image)
assert ok
target.write_bytes(encoded.tobytes())
print(json.dumps({'path':str(target),'width':image.shape[1],'height':image.shape[0],
                  'renderers':[item['renderer'] for item in layouts],'camera_opened':False,'api_calls':0},ensure_ascii=False))
