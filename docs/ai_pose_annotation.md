# AI 辅助 Pose 标注与评价

本流程比较 **Full + Dynamic Person Crop + Reliability Filtering** 与 **Heavy + 相同 Crop + 相同 Reliability Filtering**。AI 只提供独立的、未经人工验证的参考标签；输出统一标记 `reference_source=ai_unverified`、`not_human_ground_truth=true`，不写入原来的人工 Ground Truth 文件。

## 流程与当前验证范围

1. **本地新采样**：同一条摄像头流、同一个原始帧、同一人物裁剪，分别运行 Full 和 Heavy；保存约 25 张原始 PNG 及独立的本地预测 JSON。通过最小采样间隔、图像哈希与近似图像差异排除重复或近似重复帧，不从叠有骨架的截图恢复原图。
2. **独立云端标注**：向 OpenAI Responses API 发送原始无标注 PNG、图像宽高和固定关节标注指令。**不发送 Full/Heavy 坐标、骨架、模型预测、场景提示、文件路径或本地预测 JSON**。左右侧按人物自身定义；不能确定左右身份或关节位置时返回 `uncertain` 和 `null`。
3. **本地评价与复核**：将 AI 参考标签分别与 Full/Heavy 的原始和过滤后结果比较，生成独立 CSV、中文报告和可选的四格对照 PNG。此步骤不调用云端。

2026-12-07 的真实试验已完成：额度恢复后，`gpt-5.4-2026-03-05` 成功标注 25 张新采集的 320×240 原图，并生成独立 CSV、复核清单和 25 张四格图。摄像头零断流，21 帧两方案可比，4 帧因多个人物候选共同跳过。150 个目标关节中 AI 可用参考只有 24 个，剔除不可比帧后仅 18 个进入误差统计；图像抽查还发现 AI 标签疑似位置偏差及左右标记不一致。因此已验证的是工作流运行成功，尚不能判断 Full/Heavy 的真实定位精度高低。数据与本次结论保存在 `data/Camera/cameraActivityDataCollection/pose_accuracy/ai_reference/758ddf6353c944adb29758c696d45204/`，以该目录的实验摘要和独立报告为准。

## 隐私与密钥

常规 Camera Logger 不因本功能默认保存画面。下面的 `capture` 是用户主动启动的独立实验，会在本地保存少量原始 PNG，不保存连续视频，也不会调用云端。原图可能包含人物、电脑屏幕和私人环境，标注前应自行核查。

`annotate` 默认拒绝发送；只有显式传入 `--allow-cloud-upload` 才允许云端请求。程序先发送一条不含图像的短文本预检，账户、权限或余额失败时停止；随后仅向固定 OpenAI API 端点发送待标注图片。服务或网络报错会保留已完成结果，重新运行可续跑同一图片哈希、模型及固定提示版本对应的未完成样本。

请求使用 `store:false`，但这**不等于零保留**。它控制 Responses API 的应用状态存储，不会自动使账号获得 Zero Data Retention；默认滥用监测日志可能保留最多 30 天，实际保留还受账号配置、功能和适用例外影响。参见 [OpenAI API 数据控制说明](https://developers.openai.com/api/docs/guides/your-data)。不愿接受云端处理的私人画面，应只运行本地采样和检查，不运行带上传开关的命令。

密钥仅从 `OPENAI_API_KEY` 环境变量读取；Windows 已打开的 IDE 也可读取当前用户环境变量。已有本地助手 `py -3.12 scripts/configure_openai_key.py` 可通过隐藏输入配置该变量。不要将密钥写进 Python、命令行参数、报告或 Git。`data/` 与实验图像目录受 `.gitignore` 保护；如将结果复制到这些目录之外，需重新确认忽略规则。

## 三条主要命令

在 FocusBuddy 项目根目录运行，沿用现有 Camera 的 Python 3.12 环境、OpenCV、Ultralytics、MediaPipe 和本地 Full/Heavy 模型资源。不新增 AI SDK 依赖，API 客户端使用 Python 标准库。先停止其他占用同一 ESP32 摄像头的 Camera 或 Benchmark 程序。采样器当前默认摄像头地址为 `http://192.168.1.190:81/stream`；地址变化时用 `capture --camera-url "http://实际IP:81/stream"` 指定。

**1. 新采样：**

```powershell
py -3.12 data_collection/Camera/ai_pose_annotation.py capture --target-count 25 --max-seconds 180
```

按窗口提示依次完成打字、单手拿手机、双手拿手机、抬腕、低头、遮挡一只手、手臂交叉。每阶段默认 18 秒，选择间隔至少 2 秒；提示只是操作引导，不能自动证明动作已完成。预览中按 Q 可提前停止。姿势变化不足、摄像头异常、人物 ROI 不可用或运行时间不够时可能少于目标数量，清单会保留实际数量与不足原因，不用重复帧凑数。

采样结束时终端打印本次 `manifest.json` 路径。将下文 `$manifest` 改为该实际路径；`本次采样UUID` 是占位文字：

```powershell
$manifest = "data/Camera/cameraActivityDataCollection/pose_accuracy/ai_reference/本次采样UUID/manifest.json"
```

**2. 明确允许后进行云端标注：**

```powershell
py -3.12 data_collection/Camera/ai_pose_annotation.py annotate "$manifest" --allow-cloud-upload --max-images 25
```

默认模型由 `ai_pose_client.py` 的 `DEFAULT_MODEL` 指定，当前为 `gpt-5.4`，可用 `--model` 显式选择账号有权限使用的兼容图像模型。默认最多并发 2 个请求。若采样超过 25 张，须显式提高 `--max-images`，上限为 30。追加 `--dry-run` 只显示发送计划，不请求云端、不读取或输出密钥。余额、鉴权、429 或网络失败时停止提交后续图片，最多仍有已提交的并发请求完成；保留失败记录，不自动重试整批。失败时命令返回非零退出码。

**3. 本地评价并生成对照图：**

```powershell
py -3.12 data_collection/Camera/ai_pose_annotation.py evaluate "$manifest" --visualize
```

默认读取同目录 `ai_annotations_v1.jsonl`；可用 `--annotations` 指定独立标注版本。省略 `--visualize` 只生成数值与文本结果。没有成功 AI 参考标签时仍能生成缺失与复核报告，误差显示“未评估”，不会输出虚假的零误差。

## 文件位置与关联

每次采样使用新的 UUID 目录：

```text
data/Camera/cameraActivityDataCollection/pose_accuracy/ai_reference/<run_id>/
  manifest.json                       本次选帧清单、实际场景提示分布、选帧不足原因
  originals/original_<sample>.png      原始无标注图片
  paired/pair_<sample>.json            本地 Full/Heavy 原始及过滤后结果，不上传
  ai_annotations_v1.jsonl              AI 成功或失败记录，追加保存，可续跑
  ai_reference_labels_<uuid>.csv       独立 AI 参考标签导出
  evaluation/
    ai_pose_reference_<time_uuid>_metrics.csv
    ai_pose_reference_<time_uuid>_per_joint.csv
    ai_pose_reference_<time_uuid>_review.csv
    ai_pose_reference_<time_uuid>_summary.json
    ai_pose_reference_<time_uuid>_report.md
    visualizations/ai_reference_comparison_<sample_uuid>.png
```

通过 `sample_id`、源 `session_id + frame_id`、UTC 时间戳和 PNG SHA-256 关联图片、预测和标注；清单加载时检查原图与预测 JSON 的哈希、尺寸和帧身份。评价文件使用新的时间与 UUID 名称，不覆盖旧 CSV、旧 Benchmark、原始观测或人工 GT。四格图显示原图、AI 参考、Full、Heavy；原始模型假设与过滤后接受/拒绝状态分开展示，原 PNG 保持不变。

## 指标含义与限制

- **像素差异**：只使用 AI 标记为 `visible`、置信度默认至少 0.7、有限且在画面内、左右身份明确的坐标。AI 的 `occluded`、`out_of_frame`、`uncertain`、低置信或无效点不进入坐标误差分母，其参考坐标为 `null`。AI 置信度是模型自报分数，不是校准后的正确概率。
- **Raw 与 Filtered 分开**：原始模型的有限坐标保留，不用过滤后结果覆盖；越界原始假设仍保留其与 AI 的像素差异，但不算有效覆盖。过滤后只用接受且有效的分析坐标；显式缺失坐标不回填原始点。
- **覆盖与缺失**：有效覆盖率是在可用 AI 可见参考中，模型能够返回有效输出的比例；同时报告缺失数量。无参考时比例为 `null`，不会写成“准确率 0”。均值、中位数和 P95 必须结合覆盖率阅读，少输出关节可能让剩余点的误差看起来更小。
- **可疑拒绝**：AI 参考可用、原始模型点距参考不超过默认 20 像素、但被 Reliability 拒绝时，列为 `possible_reasonable_rejection`，供复核；不等于已确认过滤出错。
- **参考分歧**：接受点距 AI 超过 20 像素，或接受点与 AI 的高置信遮挡/出画分类冲突，会列入参考分歧。Full/Heavy 自身坐标差异较大也会进入复核。以上均不等于已验证的错误接受率、Precision、Recall 或真实定位准确率。
- **可比性**：只比较同帧、同裁剪、同规则的两方案。明确标记 `comparison_eligible=false` 的帧只保留逐点原始证据和复核原因，不进入定位误差或覆盖率分母；报告另列不可比帧数。场景提示不能替代动作核验；少于 20 张会明确提示样本不足。低分辨率、遮挡、左右身份不清以及 AI 本身定位错误都会限制结论，不能仅凭较低 AI 参考差异宣称某方案更准确。

可通过 `--pixel-threshold 20`、`--min-ai-confidence 0.7` 调整复核门限和 AI 参考准入；客户端已将低于 0.7 或无置信度的可见坐标规范为 `uncertain/null`，降低评价门槛不会恢复这些坐标。原始 AI 返回另行保留以便审计。比较实验中应固定这些配置，并保存对应报告与提示版本。

## 人工复核与本地测试

先查看 `*_review.csv` 的原因、`*_per_joint.csv` 的逐关节数值和相应四格图。优先检查 AI 左右身份不确定、遮挡、低置信、服务失败、AI/模型大分歧及“原始点可能合理但被拒绝”的样本。需要对外声称真实定位准确度时，仍应由人对原始图独立核实实际位置与可见性，并把人工标签保存在独立版本；不要把 AI 参考 CSV 改名当作人工 GT。

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_ai_pose*.py"
```

测试使用合成图像和模拟模型/AI 响应，验证选帧去重、原始图与预测关联、参考标签边界、Raw/Filtered 指标区别、不可比帧排除、缺失处理、独立输出、Windows 长路径、对照图和历史数据不变；不证明真实摄像头、云端标注或真实关节准确率。本轮该命令实际通过 89 项测试。真实采样与 API 运行结果另见本轮实验摘要。
