# Full／Heavy + 同一人物裁剪 + 同一可靠性规则

独立入口 `data_collection/Camera/pose_pair_benchmark.py`。只比较 A：Full + Crop + Reliability 和 B：Heavy + Crop + Reliability；不更改正式 Camera Logger、已有四格 Pose 实验或三 YOLO Benchmark。

## 控制变量

- 只有一条 ESP32 连接和一个最新帧读取器；每次仅运行一次 YOLO26m 和一次 `prepare_pose_input`。
- 两个 Pose 处理同一个源 frame_id／UTC 时间戳、同一个 person 框和扩大后的 ROI，输入两份独立但像素完全相同的副本，避免模型修改彼此输入。
- ROI 默认每侧35%留白，person 门限0.5。没有当前合法唯一人物框时两侧同时 NOT_RUN，不混入普通全帧结果。合法扩大框恰好覆盖全图时会记录该事实，仍是两侧同一个动态 ROI。
- 两侧均使用 Tasks IMAGE，不让 VIDEO 内部跟踪历史混入动态裁剪。visibility／presence 默认都为0.5，推理配置初始化时检查相同；两套可靠性过滤器参数完全相同，历史独立。传入同一模型实例、相同权重 SHA 或不同推理标准会被拒绝。
- Full／Heavy 推理先后顺序逐帧交替。源帧 hash、ROI hash、参数签名、顺序、精确 ROI 与回映配置都记录。
- ROI 模型原始 `model_x/y/z`、回映后源图坐标 x/y、模型分数、原始 observation 与 filtered observation 分开保存。过滤不修改原始位置；不可用的 analysis_x/y 为空，预览只连接可靠端点，疑似位置用空心圈／问号表示。
- 几何／速度规则、阈值和版本相同；人体尺度与历史值由各模型预测计算，属于同一算法对不同输入的结果，不是对 Heavy 放宽标准。断流、丢失、异常间隔和人物区域突变会重置相关历史。

## 启动

从项目根目录运行，沿用 Camera 现有依赖：

```powershell
# 如另一台电脑尚无资产，显式准备官方 Full／Heavy
py -3.12 "data_collection/Camera/prepare_pose_model.py"
py -3.12 "data_collection/Camera/prepare_pose_model.py" --variant heavy

# 默认：左右实时窗口、独立 CSV 与报告；自动截图关闭
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" live

# 七动作提示，每项约12秒，限时90秒
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" live --guided --stage-seconds 12 --max-seconds 90

# 显式开启分歧截图：原图+对照图+预测JSON，间隔至少5秒，最多20组
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" live --auto-screenshots --disagreement-px 20 --screenshot-interval 5 --max-screenshots 20

# 仅技术测试，不写任何文件
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" live --recording-mode ephemeral --no-preview --max-frames 8 --max-seconds 15
```

左边 Full 组合、右边 Heavy 组合。Space 冻结显示（后台继续采集），S 保存当前显示的同帧图组，A 开／关自动截图，Q／Esc／关闭窗口正常结束并写报告。1–7 可手动记录场景提示标签；guided 时按时间自动切换。这些是实验提示，不是行为识别。Ctrl+C中断时已追加的CSV仍保留，可用 `report` 补报告。

自动触发条件为：同一解剖肩／肘／腕的原始或双方接受位置相差超过阈值，或接受状态不一致。NO_POSE是测得的未检出，可构成接受差异；ERROR／NOT_RUN不是正常模型分歧。成功才计截图数量；失败有独立退避，避免每帧重试刷屏。默认不录视频、不连续存图，ephemeral禁用一切磁盘保存。

可通过 `--min-visibility`、`--min-presence`、`--crop-padding`、`--person-confidence` 调整共同标准；`--reliability-config <JSON>` 接受现有 `PoseReliabilityEvaluator` 的几何／时序参数，只有一份配置，不能为两侧分别设门限。

## 结果文件

默认均位于：

```text
data/Camera/cameraActivityDataCollection/pose_accuracy/full_heavy_crop_reliability/
    pose_pair_frames_v1_YYYY-MM-DD.csv
    pose_pair_report_YYYY-MM-DD_<id>.json
    pose_pair_report_YYYY-MM-DD_<id>.md
    pose_pair_snapshots_v1_YYYY-MM-DD.csv       # 仅截图时
    selected_frames/
        pair_<id>_original.png
        pair_<id>_comparison.png
        pair_<id>.json
    pose_ground_truth_v1.csv                  # 仅人工标注后
```

每天的实验 CSV 按 UTC 追加，每帧一行，Full／Heavy 原始与过滤后 JSON、有效性、共同 ROI、控制参数、模型耗时／分支耗时／完整计算耗时、坐标分歧、整体FPS均独立记录；同日多个实验用session_id区分。断流有独立记录，没有新源帧时frame_id为空。写锁／表头检查沿用项目工具；旧表头不强行追加，报告和图片均新建唯一文件，不覆盖历史。

`complete_ms` 是共同 YOLO／ROI／控制开销加该侧的模型推理、回映、过滤计算时间；不包括等待视频帧、另一模型、预览绘制、CSV或截图写盘。整个双模型计算循环另有 `pair_processing_ms`，实际输出速度另记FPS。早期同schema记录若只有core总时长和独占分支时长，report可据其差值补入共同开销，仅在报告内存中重算，不改原CSV。

报告同时列源帧循环FPS、有效ROI输出FPS、双方成功匹配输出FPS；不把1000/推理毫秒称为实测单方案FPS。方案的均值／P95／P99只比较双方真正运行返回OK／NO_POSE的匹配帧；无ROI／NOT_RUN不会稀释耗时。单侧成功与错误尝试另在JSON中报告。所有源帧和有效ROI两套覆盖率分母均保留，模型失败不被隐藏。

默认目录、原图、预测及报告受 `data/` 和 `**/pose_accuracy/` 的 `.gitignore` 规则保护。没有自动commit或push。PNG由原始帧和实际关键点确定性绘制，不使用AI重绘。

## 人工 Ground Truth 与错误接受率

S或自动截图保存的JSON可直接复用现有原图标注器：逐项标记人物自身的左／右肩、肘、腕；点击可见关节，O=遮挡，F=画外，U=不确定，B=返回，Q=放弃。没有骨架覆盖的原始PNG做标注，校验其SHA-256与尺寸。重新标注会追加revision，评价采用最新版本。

```powershell
$pairDir = "data/Camera/cameraActivityDataCollection/pose_accuracy/full_heavy_crop_reliability"

# 本轮已经保存的一个真实原图；也可换成其它选帧 JSON
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" annotate "$pairDir/selected_frames/pair_1e9b89293ca1.json" --output-dir "$pairDir"

# 有GT后评价；此示例选帧来自补采会话，不冒充90秒全部帧的准确率
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" report "$pairDir/pose_pair_frames_v1_2026-12-07.csv" --session-id 3a7a7d0392f94198a3919356ea7c4c76 --ground-truth "$pairDir/pose_ground_truth_v1.csv" --gt-error-px 20

# 没有GT也能从原CSV重建正式90秒会话的分歧／性能报告
py -3.12 "data_collection/Camera/pose_pair_benchmark.py" report "$pairDir/pose_pair_frames_v1_2026-12-07.csv" --session-id 024019c7591c487dbee7ff0577ca8e7f
```

评价对 raw／reliable 分开报告可见点像素误差、覆盖率、遮挡接受率，以及综合错误接受率：

```text
错误接受 = 已接受且可见定位误差 > gt-error-px
         + 已接受但人工确认遮挡／画外
综合错误接受率 = 错误接受数 / 有确定GT的已接受点数
```

不确定GT不计误差；没有接受点时分母为空，不报令人误解的0%。同时列可见大误差与遮挡／画外接受，阈值及GT文件SHA写报告。只有已标注同帧可作准确性判断；两模型坐标不同、模型visibility低或接受点更多，本身都不能证明哪一个正确。

## 本轮真实实验（2026-12-07）

用户确认窗口清楚并完成全部七项动作。主会话 `024019c7591c487dbee7ff0577ca8e7f` 实际约90秒，413源帧，370有效共享ROI帧，两模型均正常推理；43帧YOLO返回多个person，按共同规则跳过两侧，没有模型故障。源循环约4.70 FPS，双方成功匹配输出约4.21 FPS。

| 同370匹配帧 | Full + Crop + Reliability | Heavy + Crop + Reliability |
| --- | ---: | ---: |
| Pose推理均值 | 30.22 ms | 70.95 ms |
| Pose推理P95 | 40.86 ms | 94.30 ms |
| 完整计算均值 | 114.14 ms | 154.91 ms |
| 完整计算P95 | 156.61 ms | 204.43 ms |
| 左肘接受数 | 132 | 289 |
| 右肘接受数 | 8 | 3 |
| 左腕接受数 | 115 | 250 |
| 右腕接受数 | 8 | 3 |

Heavy本轮接受更多左肘／左腕，但右侧两者都少；这是可靠性层接受覆盖率，不是人工确认的定位准确率。343有效对照帧存在坐标／接受状态分歧。仍缺人工GT，不能判断遮挡下是否错误接受或声称Heavy更准确。源帧分母413与ROI分母370均保留在报告。

主会话最终报告：`pose_pair_report_2026-12-07_676803053a.md`（同名JSON）。之前自动生成的报告也保留，最终版排除了NOT_RUN占位耗时并补全控制配置。

用户随后要求保留截图，另做20秒补采会话 `3a7a7d0392f94198a3919356ea7c4c76`：76源帧／72有效ROI帧，自动截图间隔5秒、上限3组，实际恰好保存3组。原图／对照图SHA、源frame_id、ROI和控制签名一致性均实际校验通过；保存时刻为13:40:22、13:40:27、13:40:32 UTC。它是补采截图，不冒充主会话90秒中未保存的画面。

## 测试与代码范围

最终55项新增双方案测试通过，连同既有 Camera／Pose／YOLO 回归共303项通过。原始两份观测CSV的SHA-256与实验前相同。

新增 `pose_pair_core.py`、`pose_pair_analysis.py`、`pose_pair_logging.py`、`pose_pair_benchmark.py` 与四份对应测试；更新 `.gitignore` 和文档链接。没有改正式采集模块、PC、Browser、Phone、Robot、模型权重或历史观测CSV。

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_pose_pair*.py"
```

合成测试覆盖相同输入／单次ROI／不同权重与相同门限、独立历史、轮换顺序、模型失败／无ROI、分歧匹配、截图限数／失败退避／冻结同帧、UTC追加／表头／报告不覆盖、原图hash与GT修订／误差／错误接受率。真实测试验证设备／原始图组与运行性能；没有编造人工定位真值。
