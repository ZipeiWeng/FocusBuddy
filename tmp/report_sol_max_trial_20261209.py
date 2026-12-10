"""Read completed experiment evidence; never call vision/audio/training APIs."""
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.recognition_training_readiness import _open_readonly_memory

def main():
    plan=local_path(json.loads(local_path(ROOT/'tmp/sol_max_retest_current.json').read_bytes())['plan_directory'])
    p=local_path(json.JSONDecoder().raw_decode((plan/'live_runtime.log').read_text(encoding='utf-8'))[0]['experiment_directory'])
    if not (p/'experiment_finished.json').exists():raise ValueError('Experiment is not yet finished')
    finish=json.loads((p/'experiment_finished.json').read_bytes())
    if finish.get('state')!='FINISHED':raise ValueError('Do not publish an unfinished trial as completed')
    continuity=json.loads((p/'budget_continuity.json').read_bytes())
    with _open_readonly_memory(continuity['source_ledger']) as db:
        prior={row[0] for row in db.execute('SELECT request_id FROM requests')}
    with _open_readonly_memory(p/'shared_verification/budget_openai.sqlite3') as db:
        requests=[dict(zip(('request_id','stamp','cost','actual_known','status'),row))
            for row in db.execute('SELECT request_id,stamp,cost,actual_known,status FROM requests')]
    new=[row for row in requests if row['request_id']not in prior]
    report={'schema_version':'sol_max_real_trial_audit_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'experiment_directory':str(p),'model':'gpt-6.1-sol','reasoning':'max','participant_feedback':json.loads((plan/'participant_feedback.json').read_bytes()),
        'combined_budget':{'requests':len(requests),'new_requests_this_trial':len(new),
            'known_usage_estimate_usd':round(sum(row['cost']for row in requests if row['actual_known']),8),
            'unknown_usage_reservations_usd':round(sum(row['cost']for row in requests if not row['actual_known']),8),
            'occupied_total_usd':round(sum(row['cost']for row in requests),8),'cap_usd':3,
            'remaining_before_next_reservation_usd':round(3-sum(row['cost']for row in requests),8),
            'not_provider_billing_statement':True},'new_request_statuses':dict(Counter(row['status']for row in new)),
        'rounds':[],'source_inputs_sha256':{},'model_integrity':{},'recognition_accuracy':None,'accuracy_improvement':None,
        'actual_object_ground_truth_available':False,'new_api_calls_from_audit':0,'images_or_audio_uploaded_by_audit':0}
    def read(path):
        raw=path.read_bytes();report['source_inputs_sha256'][str(path)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    for directory in sorted(p.glob('round_*')):
        if not directory.is_dir():continue
        raw_path=directory/'raw_closed_loop_observations.jsonl';data=raw_path.read_bytes()
        report['source_inputs_sha256'][str(raw_path)]=hashlib.sha256(data).hexdigest()
        rows=[json.loads(line)for line in data.decode('utf-8-sig').splitlines()if line.strip()]
        learning=read(directory/'learning_outcome.json');cycle=read(directory/'learning_cycle_status.json')
        ended=read(directory/'round_finished.json');late=read(directory/'late_verification_events.json')
        for role,path_field,expected_field in (('baseline','baseline_model_path','baseline_sha256'),('enhanced','enhanced_model_path','enhanced_sha256')):
            model_path=ended[path_field]
            if model_path not in report['model_integrity']:
                digest=hashlib.sha256()
                with local_path(model_path).open('rb')as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
                report['model_integrity'][model_path]={'role':role,'expected_sha256':ended[expected_field],
                    'actual_sha256':digest.hexdigest(),'unchanged':digest.hexdigest()==ended[expected_field]}
        results=[{'status':e.get('result',{}).get('status'),'model':e.get('result',{}).get('model'),
            'error_code':e.get('result',{}).get('error_code'),'latency_ms':e.get('result',{}).get('latency_ms'),
            'network_request_attempted':e.get('result',{}).get('network_request_attempted')}
            for e in late.get('events',[])if e.get('event_type')=='verification_result']
        qframes=sum(bool(row.get('verification',{}).get('ai_scene_discovery',{}).get('question_targets'))for row in rows)
        sources=Counter(prediction.get('source','unknown')for row in rows for prediction in row.get('enhanced_predictions',[]))
        media=ended['caller_summary']['media'];details=learning.get('outcome',{}).get('details',{})
        report['rounds'].append({'round':directory.name,'observations':len(rows),
            'recording_seconds':ended['caller_summary']['recording_seconds'],'camera_failures':ended['caller_summary']['camera_failures'],
            'api_results':results,'frames_with_question_candidates':qframes,'adopted_sources':dict(sources),
            'feedback_event_count':ended.get('feedback_event_count'),
            'training_started':details.get('training_started',False),'training_completed':details.get('training_completed',False),
            'training_status':cycle.get('training_status'),'training_reason':cycle.get('training_reason'),
            'candidate_adopted':cycle.get('candidate_adopted_for_next_round'),
            'enhanced_model_unchanged':learning['enhanced_sha256_before']==learning['enhanced_sha256_after'],
            'media':media})
    audits=sorted((p/'audits').glob('media_source_*.json'))
    if audits:
        audit=read(audits[-1]);report['media_audit_path']=str(audits[-1]);report['media_audit_summary']={
            'video_count':sum(len(r['media'])for r in audit['rounds']),
            'fully_decoded_video_count':sum(m['fully_decoded']for r in audit['rounds']for m in r['media']),
            'snapshot_pairs':sum(len(m['snapshots'])for r in audit['rounds']for m in r['media']),
            'invalid_snapshot_pairs':sum(not s['valid']for r in audit['rounds']for m in r['media']for s in m['snapshots']),
            'raw_csv_conflicts':sum(r['raw_csv_conflicts']for r in audit['rounds']),
            'source_mismatches':sum(r['comparison_original_source_mismatches']+r['original_operational_source_mismatches']for r in audit['rounds']),
            'original_inputs_unchanged':audit['original_inputs_unchanged']}
    out=local_path(ROOT/'data/Camera/comparison_exports')/('sol61_max_trial_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False);(out/'.gitignore').write_bytes(b'*\n')
    with (out/'audit.json').open('x',encoding='utf-8')as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    def link(path,label):return f'[{label}](<{os.path.relpath(str(local_path(path)),str(out)).replace(chr(92),"/")}>)'
    lines=['# GPT‑6.1 Sol Max：真实三轮对照结果','',
        '本轮三轮采集完成；视觉 API 未获得可用回答，因此没有完成实时 AI 语音问答，也没有新增合格训练样本。不能将它描述为识别准确率提高。','',
        '| 轮次 | 同帧观测 | 有效 AI 回答 | 提问候选帧 | 新训练 | 模型切换 |','|---|---:|---:|---:|---|---|']
    for index,r in enumerate(report['rounds'],1):
        valid=sum(e['status']in('confirmed_candidate','ambiguous','unknown')for e in r['api_results'])
        lines.append(f'| {index} | {r["observations"]} | {valid} | {r["frames_with_question_candidates"]} | {r["training_status"]} | {r["candidate_adopted"]} |')
    lines+=['','## 实际发生的情况','',
        f'- 新增 {len(new)} 次视觉请求；请求配置为 gpt-6.1-sol / max / 32768输出上限 / 180秒超时。',
        '- 每轮的具体错误及实测耗时见 audit.json；请求超时不等于模型认错，也不能证明没有扣费。',
        '- 未见有效 AI 结果、实时提问或用户纠正；系统持续采用当前本地识别结果。',
        '- 没有新合格训练数据，轮间训练明确跳过；原型和增强模型均未切换，不宣称越用越准。模型文件另做SHA核对，见audit.json。',
        '- 用户反馈：画面和动作正常，但没有听到问题。这是运行反馈，不是物品真值。',
        '- 此前免费本地播放与收音检查可收到回答，但本地转写置信度低，没有用于物品标签。',
        '- 免费模型元数据查询成功；实际视觉请求超时仍可能涉及推理、排队或服务/网络链路，尚未确定唯一原因。','',
        '## 合并预算与不确定费用','']
    b=report['combined_budget']
    lines +=[f'- 包含前面取消尝试，共 {b["requests"]} 条请求记录，原账本副本按请求ID仅计一次。',
        f'- 已知 usage 估算 US${b["known_usage_estimate_usd"]:.6f}，未知用量保守预留 US${b["unknown_usage_reservations_usd"]:.6f}，合计预算占用 US${b["occupied_total_usd"]:.6f}。',
        f'- 原视觉总上限仍为 US$3；剩余 US${b["remaining_before_next_reservation_usd"]:.6f} 不足下一次 US$0.50 预留，停止新增请求。',
        '- 上述占用不是服务商账单，不能把超时请求算作免费，也不能清除未知预留后自动重试。未自动充值。','',
        '## 保存的数据','']
    for index,r in enumerate(report['rounds'],1):
        m=r['media'];videos=m['sources'];capture=m['camera_reception_video']
        lines.append(f'- 第{index}轮：'+link(videos['comparison']['video_path'],'左右对照视频')+'；'+link(capture['video_path'],'独立接收原片')+'；'+link(videos['comparison']['directory'],'对照与原图截图'))
    if report.get('media_audit_summary'):lines+=['',f'媒体核查：{report["media_audit_summary"]}']
    lines+=['','## 本轮不能证明的事情','',
        '- 当前没有新的独立物品人工标签，不能计算整体识别准确率，也不能计算AI带来的准确率增量。',
        '- 有效API返回率描述服务可用性，不是物品分类准确率。左右仍可有本地模型差异。',
        '- 这是同一320×240工作场景，不能用于跨环境80%或90%的验收。',
        '- 后续应先解决视觉结果及时返回和实时提问的可用性，再进行新的识别质量与学习增益对照。',
        '',link(p,'完整实验目录'),'',link(out/'audit.json','结构化审计数据')]
    with (out/'report_zh.md').open('x',encoding='utf-8')as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps({'report':str(out/'report_zh.md'),'audit':str(out/'audit.json'),'observations':sum(r['observations']for r in report['rounds']),
        'new_api_requests':len(new),'budget':b,'media_audit':report.get('media_audit_summary')},ensure_ascii=False))

if __name__=='__main__':main()
