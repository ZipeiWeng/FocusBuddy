"""Summarize the fixed human-evaluated run; no new inference or label changes."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_object_taxonomy import label_zh
from data_collection.Camera.evaluate_live_pipeline import _identity, _references, _matches, _iou

REVIEW = local_path(PROJECT / 'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e')
OUTPUT = REVIEW / 'evaluations/evaluation_6c22a97770da'
summary = json.loads((OUTPUT / 'summary.json').read_bytes())
references = _references(json.loads((REVIEW / 'human_references.json').read_bytes()))
truth_counts = Counter(o['class_name'] for r in references.values() for o in r['truth'])
counts = {p: {c: Counter(visible_ground_truth=n) for c,n in truth_counts.items()} for p in summary['metrics']}
annotated = []
for frame in summary['frame_rows']:
    if not frame['human_reference_available']:
        continue
    reference = references[_identity(frame)]
    per_frame = {'frame_id': frame['frame_id'], 'source_counts': {}}
    identities = {}
    for policy, data in frame['policies'].items():
        predictions = [p for p in data['predictions'] if p['evaluation_accepted']]
        pairs = _matches(predictions, reference['truth'], .5)
        used_p = {p for p,_ in pairs}; used_g = {g for _,g in pairs}
        for _,g in pairs:
            counts[policy].setdefault(reference['truth'][g]['class_name'], Counter())['tp'] += 1
        for g,target in enumerate(reference['truth']):
            if g not in used_g:
                counts[policy][target['class_name']]['fn'] += 1
        for p,pred in enumerate(predictions):
            name = pred['canonical_class']; entry = counts[policy].setdefault(name, Counter())
            entry['predictions'] += 1
            if p in used_p:
                continue
            hit_visible = any(_iou(pred['bbox_xyxy'], g['bbox_xyxy']) >= .5 for g in reference['truth'])
            ignored = not hit_visible and any(_iou(pred['bbox_xyxy'], region) >= .5 for region in reference['ignored_regions'])
            if not ignored:
                entry['fp'] += 1
        per_frame['source_counts'][policy] = dict(Counter(p['evaluation_source'] for p in predictions))
        identities[policy] = sorted((p['canonical_class'],tuple(p['bbox_xyxy'])) for p in predictions)
    per_frame['same_classes_and_boxes'] = identities['local_only'] == identities['hybrid_actual']
    annotated.append(per_frame)
for policy, entries in counts.items():
    expected = summary['metrics'][policy]
    assert sum(c['tp'] for c in entries.values()) == expected['true_positive']
    assert sum(c['fp'] for c in entries.values()) == expected['false_positive']
    assert sum(c['fn'] for c in entries.values()) == expected['false_negative']

diagnostic = {'sampled_frames': annotated, 'visible_reference_classes': dict(truth_counts),
    'per_class': {p: {name:dict(c) for name,c in entries.items()} for p,entries in counts.items()},
    'mirro_label_kept_pending_user_reply': True,
    'mirror_or_mirro_in_runtime_predictions': any(p['canonical_class'] in ('mirro','mirror')
        for frame in summary['frame_rows'] for data in frame['policies'].values() for p in data['predictions']),
    'new_api_calls': 0, 'training_started': False}
with (OUTPUT / 'diagnostics.json').open('x', encoding='utf-8') as stream:
    json.dump(diagnostic, stream, ensure_ascii=False, indent=2)
with (OUTPUT / 'metrics.csv').open('x', encoding='utf-8-sig', newline='') as stream:
    fields = ['policy','labelled_frames','true_positive','false_positive','false_negative','precision','recall']
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for policy, value in summary['metrics'].items():
        writer.writerow({'policy':policy, **{key:value[key] for key in fields[1:]}})
lines = ['# 本地检测与 AI 辅助：人工标注评价结果', '',
    '**本轮在已标注的 8 帧中没有测到识别提升；两侧实际采用的类别与边框相同。**', '',
    '人工标注共117框：110个可见物体/物体组，7个遮挡区域。匹配采用相同固定类别规则、一对一框匹配及IoU≥0.50。', '',
    '| 方案 | 正确匹配 TP | 错误输出 FP | 未正确匹配 FN | 查准率 Precision | 召回率 Recall |',
    '| --- | ---: | ---: | ---: | ---: | ---: |']
for policy,name in [('local_only','YOLO＋Hand ROI'),('hybrid_actual','YOLO＋Hand ROI＋AI／缓存')]:
    m = summary['metrics'][policy]
    lines.append(f"| {name} | {m['true_positive']} | {m['false_positive']} | {m['false_negative']} | {m['precision']:.1%} | {m['recall']:.1%} |")
lines += ['', '查准率=20/32；召回率=20/110。FN包括没有输出、类别错误或框位置未达到匹配阈值，不能一概说成模型完全没有看到。两个指标的差值均为0个百分点。没有用AI结果代替人工真值，也没有把迟到的AI结果回填到先前画面。', '',
    '## 实际采纳', '',
    '这8帧中，F01–F07的增强侧仍采用本地输出；F08仅一条水瓶采用AI缓存，类别与本地相同。整次260帧运行的81条AI缓存采纳也都是水瓶，其他948条仍来自本地。这能解释为何本轮加入API没有改变计分结果，不能据此推断云端模型在所有场景都没有价值。', '',
    '## 各类可见人工标注', '',
    '| 人工类别 | 可见数量 | 本地TP | AI辅助TP | 未正确匹配 |', '| --- | ---: | ---: | ---: | ---: |']
for name,n in sorted(truth_counts.items()):
    c = counts['local_only'][name]; h = counts['hybrid_actual'][name]
    lines.append(f"| {label_zh(name)} (`{name}`) | {n} | {c['tp']} | {h['tp']} | {c['fn']} |")
lines += ['', '## 范围与审核来源', '',
    '- 仅评价预先抽取的8帧；另外252帧没有人工标签，不计为正确或错误，也不宣称整段视频准确率。',
    '- `mirro`原名保留，等待用户确认是否指mirror；运行时没有mirror/mirro预测，其拼写归一化不改变本轮总体指标。',
    '- `electronic components`按用户标出的物品组计数，不冒充逐个元件的检测结果。遮挡区域保留并单列。',
    '- 原界面只保存F08的整帧确认；依据用户在聊天中明确回复“已完成”，在独立副本补记全部8帧的整体确认。原始JSON及全部人工框/类别保持不变，原快照与来源记录见上级目录。',
    '- 本轮比较的是现有本地检测与AI／缓存辅助，没有进行YOLO微调或替换权重。本次计算没有调用API、模型、摄像头或训练。', '',
    '详细结果：[逐帧CSV](frame_predictions.csv)、[汇总指标CSV](metrics.csv)、[评价JSON](summary.json)、[分类诊断](diagnostics.json)。',
    '原始人工标注快照：[original_annotation_snapshot.json](../../original_annotation_snapshot.json)。']
with (OUTPUT / 'comparison_report_zh.md').open('x', encoding='utf-8') as stream:
    stream.write('\n'.join(lines)+'\n')
print(json.dumps({'report':str(OUTPUT/'comparison_report_zh.md'), 'annotated_frame_sources':annotated,
    'per_class':diagnostic['per_class'],'mirror_or_mirro_in_predictions':diagnostic['mirror_or_mirro_in_runtime_predictions']},
    ensure_ascii=False, indent=2))
