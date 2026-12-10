"""Consolidate saved development results without new inference or labels."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path

PARENT=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/improvement_runs')
RUNS=[
 ('visual_reference_20261208T224958Z_ee6deadd','旧人工框视觉参考 / YOLOE-26s'),
 ('taxonomy_text_canonical_20261208T230050Z_b8bcea8d','YOLOE-26s / 既定20类'),
 ('taxonomy_text_physical_aliases_20261208T230124Z_5574f129','YOLOE-26s / 24物理词'),
 ('taxonomy_text_prior_request_extension_20261208T230145Z_65046448','YOLOE-26s / 27词'),
 ('taxonomy_text_prior_request_extension_tiles_20261208T230444Z_b65b9cd6','YOLOE-26s / 27词＋局部输入'),
 ('taxonomy_text_prior_request_extension_20261208T230556Z_9ec3665b','YOLOE-26m / 27词'),
]

def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    baseline_sha='401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'
    assert sha(ROOT/'yolo26m.pt')==baseline_sha
    original=local_path(ROOT/'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/independent_ground_truth.json')
    assert sha(original)=='7f967b8c00132a76d17ca6fcfe39cfa3f7c643ff329e9e5e31bb541ff26c249c'
    results=[]
    for folder,label in RUNS:
        directory=PARENT/folder
        raw=read(directory/'raw_predictions.json')
        review=local_path(raw['development']['directory'])/'independent_ground_truth.json'
        assert sha(review)==raw['development']['annotation_sha256']
        assert sha(local_path(raw['checkpoint']['path']))==raw['checkpoint']['sha256']
        entries=[]
        for mode,filename in [('standalone','candidate_vs_frozen_yolo_common_dedup.json'),('fusion','fusion_vs_frozen_yolo_common_dedup.json')]:
            source=directory/filename
            digest=sha(source)
            matches=[]
            for summary in (directory/'evaluations').glob('*/summary.json'):
                value=read(summary)
                if (value.get('input_manifest') or {}).get('sha256')==digest:
                    matches.append((summary,value))
            if not matches:raise ValueError('Missing exact manifest evaluation')
            summary,value=max(matches,key=lambda pair:pair[0].stat().st_mtime_ns)
            assert value['metrics']['local_only']['true_positive']==20
            assert value['metrics']['local_only']['false_positive']==12
            assert value['metrics']['local_only']['false_negative']==90
            assert value['labelled_observation_count']==8
            assert read(source)['baseline_dedup_idempotent_every_frame'] is True
            entries.append({'policy':mode,'metrics':value['metrics']['hybrid_actual'],
                            'manifest':str(source),'manifest_sha256':digest,'evaluation':str(summary)})
        results.append({'name':label,'directory':folder,'checkpoint_sha256':raw['checkpoint']['sha256'],
                        'timing':raw['timing'],'configuration':raw['configuration'],
                        'provider_origin':raw.get('provider_origin','local_yoloe_visual_reference'),
                        'raw_predictions_sha256':sha(directory/'raw_predictions.json'),'policies':entries})
    plan=PARENT/'improvement_20261208T230649Z_b396b97b'
    acceptance=read(plan/'acceptance_c9dcddd306d8.json')
    regression=read(PARENT/'regression_20261208T230837Z_38f49893/test_result.json')
    assert acceptance['achieved'] is False and regression['passed'] and regression['tests_run']==478
    output=local_path(ROOT/'data/Camera/comparison_exports')/('overnight_improvement_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    (output/'.gitignore').write_text('*\n',encoding='utf-8')
    payload={'schema_version':'camera_improvement_checkpoint_v1','goal_achieved':False,
        'acceptance_status':acceptance['status'],'acceptance_reasons':acceptance['reasons'],
        'evaluation_role':'exposed_development_only_not_independent_final_test',
        'baseline':{'sha256':baseline_sha,'metrics':{'true_positive':20,'false_positive':12,'false_negative':90,'precision':.625,'recall':20/110}},
        'results':results,'regression':regression,'new_cloud_api_calls':0,'new_private_image_uploads':0,
        'camera_opened':False,'new_video_recorded':False,'weights_trained':False,
        'formal_model_replaced':False,'old_annotation_sha256':sha(original),
        'next_required_evidence':'new physical environments, independent complete human labels and frozen final evaluation'}
    (output/'checkpoint.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# Camera 改进阶段记录：尚未达到 80%','',
       '今晚修复并测试了请求去重、当前画面身份校验、边缘框浮点处理及用户确认反馈链路。冻结原型权重和原始标注哈希不变。没有新开摄像头、上传图像、收费 API 请求、训练或正式模型切换。','',
       '当前只有16张已用于开发的人工标注图、两个会话，没有可证明独立的新环境测试集。下面是其中最新8帧、110个可见物体的开发评分，不是全视频或跨环境准确率。','',
       '| 方案 | TP | FP | FN | Precision | Recall |','| --- | ---: | ---: | ---: | ---: | ---: |',
       '| 冻结原型真实输出 | 20 | 12 | 90 | 62.50% | 18.18% |']
    for value in results:
        metric=value['policies'][0]['metrics']
        lines.append(f"| {value['name']} | {metric['true_positive']} | {metric['false_positive']} | {metric['false_negative']} | {metric['precision']:.2%} | {metric['recall']:.2%} |")
    lines += ['', '这些新模型试验是本地识别候选，不是云端 AI 返回的答案。简单合并也保存了全部结果，但没有提供足够可靠的收益，未部署。最好的开发 Precision 仍伴随大量漏检，不能报成已经达到80%。','',
        '真实旧AI录制在同批标注上的结果与原型相同；数值边界修复后的代理重放虽采用更多日历框，但 Precision 变为58.82%、Recall仍18.18%，失败结果保留。','',
        '**实际回归：478项通过，0失败、0错误、0跳过。** 这是模拟数据与临时数据库测试，不是新的摄像头/语音实测。','',
        '独立验收为 NOT_MET。继续证明跨环境表现需要醒后采集新的环境场景并完整人工标注；重复使用现有八帧不能代替这一步。没有启动任何等待拍摄睡眠画面的进程。','',
        '[完整改动、命令、存储及限制](../../../../docs/camera_improvement_2026-12-08.md)','',
        '[同图预览：原型／本地参考模型／用户框](../improvement_review_20261208T230254Z_654097d2/index.md)','',
        'checkpoint.json 保留各次原始预测、评分清单、来源与哈希指针。']
    (output/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'directory':str(output),'goal_achieved':False,'tests_passed':478,'new_api_calls':0,
                      'standalone_candidates':len(results),'baseline_and_original_annotation_unchanged':True},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
