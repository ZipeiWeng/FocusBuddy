"""Create a factual new report and blank human-review bundle, not labels."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_review import prepare_round_reviews


def main():
    experiment=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T085842Z_ccf1affc14")
    finished=json.loads((experiment/"experiment_finished.json").read_text(encoding="utf-8"))
    if finished.get("state")!="FINISHED" or len(finished["round_table"])!=3:raise ValueError("Real rounds not all finished")
    output=experiment/"reports"/("actual_three_rounds_"+uuid4().hex[:8]);output.mkdir(parents=True,exist_ok=False)
    feedback={"source":"explicit_user_reply","recorded_at_utc":datetime.now(timezone.utc).isoformat(),
        "rounds_clear_and_actions_complete":True,"voice_question_heard":False,
        "verbatim_actions":"三轮画面清楚，动作全部完成","verbatim_voice":"没有听到提问",
        "this_is_not_object_ground_truth":True}
    def write(name,value):
        with (output/name).open("x",encoding="utf-8") as stream:json.dump(value,stream,ensure_ascii=False,indent=2)
    write("participant_feedback.json",feedback)
    review=prepare_round_reviews(experiment)
    write("human_review_preparation.json",review)
    lines=["# 原 ESP32 摄像头：三轮完整流程实测记录（2026-12-09）","",
        "本轮已经真实完成三轮摄像头采集与 AI 对照，但没有完成三轮增量训练。不能将它描述成已经证明‘越用越准’。","",
        "| 轮次 | 实际推理帧 | AI 请求 | 新增合格人工训练帧 | 本轮训练 | 权重更新 |",
        "|---|---:|---:|---:|---|---|"]
    for row in finished["round_table"]:
        lines.append(f"| {row['round_number']} | {row['observations']} | 4 | 0 | 跳过 | 无 |")
    lines += ["","- 原摄像头为 320×240；一个连接给两侧提供同一帧，共 249 次真实成对推理。",
        "- 12 次视觉请求全部返回，最终估算费用 US$0.168134；没有追加视觉请求。",
        "- 右侧实际采用了 AI 和有效缓存；AI 返回平均约 24.8 秒。",
        "- 三轮没有产生有效提问目标、用户语音纠正或新增合格训练样本，故没有启动新的 YOLO 训练。",
        "- 一部分候选因纹理不足或光流关联失败，不能安全对应到当前物品；这不是可以随便放宽身份检查的理由。",
        "- 冻结原版 V0 和初始已训练候选 V1 的文件保持不变；不把此前的 V1 训练说成本轮训练。",
        "- 用户确认三轮画面清楚、动作全部完成；用户确认没有听到提问。此确认不是物品标签。",
        "- 9 份视频完整解码、35 组截图及源关联通过核查。接收录像队列丢帧和摄像头失败均为 0。",
        "- 接收原片约每轮 120 秒；推理原片/对照中有处理等待保持帧。回看动作优先使用 camera_reception_video 指向的接收原片。",
        "","## 尚待完成","",
        "1. 补充实验专用的轮间历史原图复核入口，不完全依赖物品在 AI 返回后仍保持当前跟踪；不改普通监测提问规则。",
        "2. 获得真实标签、框和完整性确认后，再积累到新候选训练；未知和错误框继续待审。",
        "3. 对未进入训练的快照做独立人工核对后，才能比较两侧类别 Precision、Recall、F1。当前准确率为空。",
        "4. 不能保证差距逐轮扩大，也不能据本机位实测声称跨环境 80% 或 90%。",
        "","## 数据","",f"- 实验目录：`{experiment}`",f"- 人工评价准备：`{review}`",
        "- `audits/learning_flow_20261209T090742Z_4b8a0587/`：请求用量、延迟、提问与训练环节审计。",
        "- `audits/runtime_media_20261209T090808Z_04f4be29b5/`：完整媒体解码及哈希核对。",
        "","计费估算使用本次核对的 [OpenAI Standard 价格](https://developers.openai.com/api/docs/pricing) 与实际响应 usage；它不是最终账单。"]
    (output/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(output/"report_zh.md"),"review":review},ensure_ascii=False))


if __name__=="__main__":main()
