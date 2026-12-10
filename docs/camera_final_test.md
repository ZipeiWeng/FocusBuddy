# 新环境最终测试资料入口

`scripts/register_camera_final_test.py` 只冻结显式文件身份及登记已有人工标注，不打开摄像头、不运行模型、不调用 API、不训练，也不自动改写历史资料。它不会把已有开发数据变成保留测试数据，亦不会单独宣布达到 80%。

## 先冻结，再采集

在最终候选完成后，准备**完整、实际使用的 resolved JSON 配置**，不得包含 API Key、带密码的 URL 或图像数据。`selection_plan` 至少包含以下结构；环境名称必须换成真实、独立的新环境，不能用新 session 名称冒充新环境：

```json
{
  "selection_plan": {
    "environment_ids": ["new_environment_a", "new_environment_b"],
    "frames_per_environment": 8,
    "sampling_rule": "nearest distinct saved PNG in the same 30-second stage; never inspect AI success or object predictions",
    "outcome_independent": true,
    "target_elapsed_seconds": [10, 20, 40, 50, 70, 80, 100, 110]
  }
}
```

这只是结构示意，不是完整候选配置。真实配置还应记录模型、阈值、Pose / ROI / 记忆及识别策略等实际参数。固定采样后不能依据识别成败删选帧；现有 `prepare_live_pipeline_review.py` 会留下确定的 `selection_plan.json`，登记时检查其规则、数量、来源和时间偏移。

```powershell
py -3.12 scripts/register_camera_final_test.py freeze --configuration "<resolved_config.json>" --protocol "<改进计划/protocol.json>" --artifact "code=<实际代码文件>" --artifact "model=<实际模型文件>" --output-root "data/Camera/cameraActivityDataCollection/verification/final_tests"
```

`--artifact` 可以重复，种类为 `code`、`model`、`memory`、`prompt`，至少一份代码及一份模型。必须显式列出真实候选使用的全部相关文件；脚本不自动猜测依赖。只计算文件 SHA-256、长度和路径，不复制权重、图片或记忆内容。SQLite 记忆必须先停止写入，准备一致的 backup，关闭连接后再冻结独立输入；存在 `-wal`、`-shm` 或 `-journal` 的文件会拒绝，防止主文件哈希未变但 WAL 标签已改变。检测依据 SQLite 文件头，不依赖扩展名。

输出为新的 `candidate_<UTC>_<UUID>/candidate_freeze.json`，包含协议摘要、冻结时间、配置及文件身份。文件或配置之后改变会使验证失败，应在再次采集前重新冻结候选，不能沿用旧测试成绩。

## 登记每个新环境

使用现有独立人工标注界面完成预声明的**全部**帧，逐帧确认完整。明确确认“没有物体”的空帧也保留；默认尚未确认的空帧不算完成。

```powershell
py -3.12 scripts/register_camera_final_test.py intake --review "<新环境A的人工review目录>" --environment-id "new_environment_a" --declared-provenance "<真实环境、独立性及遵循固定采样规则的说明>" --reviewer "<人工声明人>" --freeze "<candidate_freeze.json>" --registry "<改进计划/source_registry.json>" --protocol "<改进计划/protocol.json>" --output-root "data/Camera/cameraActivityDataCollection/verification/final_tests"
```

第二个环境重复上述命令，并把 `--registry` 换成**上一次 intake 输出的** `source_registry.json`。新输出同时累计已登记环境的 `human_references.json`，不会丢弃第一个环境。上次参考文件缺失、被修改或与已登记来源不匹配时拒绝继续。

检查包括：所有预声明帧完整、人工审计与像素哈希有效；采集晚于协议及候选两次冻结；候选和协议一致；没有旧训练／开发资料的 session、像素或环境交叉；没有重复帧。旧开发环境未知时会明确拒绝，必须补充真实来源声明，不能编造一个“旧房间”来规避检查。环境和时间仍是可审计声明，不是密码学独立证明。

输出 `final_test_<UTC>_<UUID>/` 中包含新的 registry、累计 human references、候选快照和声明来源。旧 review、协议、registry 和已有评价均不改写；输出目录含忽略规则，不自动上传 GitHub。

## 评价与当前边界

现有 evaluator 继续按真实当前预测评分，`assess_camera_improvement.py` 检查每个新环境的 Precision / Recall、样本数量、完整性和候选绑定。当前标准仍是每环境 P/R 至少 0.80、IoU 0.50、至少两个独立环境、每环境至少 50 个可见人工标注物体。

Camera 入口现在支持自动候选标记：`live_yolo.run`、受控对照入口和 `VerificationRuntime` 会在相关启动操作前核对真实参数、代码与本地权重；核对成功后，每帧实际 `current_predictions` 和验证事件写入 `candidate_freeze_sha256`、`candidate_freeze_frozen_at_utc`、`test_environment_id`。评价工具会把这些逐帧字段保留到评分结果，并与登记资料核对；部分帧缺失标记或记录环境不同都不能通过最终验收。

这不会给旧预测补贴新摘要，也不会把未知物理环境自动识别成某个房间。当前只有开发数据，尚未采齐真实的新环境，仍未达标。

## 从真实启动参数导出配置

两个启动器均支持 `--export-candidate-config` 和 `--selection-plan`。导出后立即退出，不加载模型、不读取密钥、不打开摄像头。导出使用默认归一化及 wrapper 覆写后的完整参数；不再靠手写配置猜测实际运行选项。

以下为免费的 Mock 准备示例，**只能验证链路，不是实际 AI 准确率测试**。`<sampling_plan.json>` 必须是上文预先声明的真实环境计划：

```powershell
py -3.12 scripts/start_camera_live.py --ai-verification mock --no-recognition-memory --export-candidate-config "data/Camera/candidate_config.json" --selection-plan "<sampling_plan.json>"
```

将导出配置交给 `freeze`，列出所有实际使用的模型文件，包括默认的 Heavy Pose：

```powershell
py -3.12 scripts/register_camera_final_test.py freeze --configuration "data/Camera/candidate_config.json" --protocol "<改进计划/protocol.json>" --artifact "code=data_collection/Camera/live_yolo.py" --artifact "model=yolo26m.pt" --artifact "model=data_collection/Camera/models/pose_landmarker_heavy.task" --output-root "data/Camera/cameraActivityDataCollection/verification/final_tests"
```

再检查相同配置及预声明环境，不启动设备：

```powershell
py -3.12 scripts/start_camera_live.py --ai-verification mock --no-recognition-memory --verification-candidate-freeze "<candidate_freeze.json>" --test-environment-id "<计划中的真实环境ID>" --prepare-only
```

正式受控对照入口也接受这些参数。带签名的 `start_camera_learning_comparison.py` 要求提供已经存在的 `--baseline-manifest`，核对后再使用该权重，不会为验证先复制或创建权重。其配置导出和 `--prepare-only` 同样不访问密钥、相机或 API。真实云端模式仍须另有明确的图像上传和费用授权；本次没有开始新云端实验。

## 当前支持范围

- 默认未提供签名时，既有 Camera 和 Benchmark 行为不变，也不读取候选工件或数据库。
- 签名路径支持 Single + visual features + `local_then_ai`，已有本地 YOLO `.pt` 和 Pose `.task`；不把 YAML 架构当作冻结权重，也不自动下载缺失文件。
- 模型身份包括文件内容、长度与加载方式；当前本机 Ultralytics 的 `.pt` 由 checkpoint 元数据分派，同内容的合法路径副本可等价。运行时实际加载已核对的绝对路径。
- 所有新的识别参数默认都纳入绑定；输出地址、显式媒体/UI等有限排除项在配置中逐项说明，排除不代表延迟完全一致。预算策略/阈值绑定，实际用量继续由原账本控制，不被重置。
- 当前签名路径**尚不支持既有 engine recognition memory 或在线语音纠正输入**，会明确拒绝；受控对照默认使用独立的新输入状态。普通非签名的识别记忆和语音功能保留。这是当前实现边界，不能称作包含全部个性化记忆的完整增强方案已经验收。
- 这不是对恶意同进程代码的安全证明，也不冻结远端 AI 服务的内部权重、硬件或整个 Python 环境；没有证明图像来自声明的物理房间。真实环境与人工标签仍需独立核查。

```powershell
py -3.12 -X utf8 -B -m unittest tests.test_register_camera_final_test -q
```

测试仅使用临时假权重、合成 PNG、模拟人工审计及真实临时 SQLite WAL，不构成实际新环境测试。
