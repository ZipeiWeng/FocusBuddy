# 本地开放词汇开发实验

2026-12-08 的这些实验没有达到独立环境下 Precision、Recall 均不低于 80% 的目标，未接入正式 Camera 默认配置。旧八帧提供人工视觉参考；新八帧已经用于调试与开发评价，不能再充当最终 held-out 测试。两个采集 session 不同，但没有证明它们属于不同物理环境。

所有图片留在本机。实验没有调用云端识别、上传图片、使用 API key、训练权重或覆盖原模型；失败结果也保留。下列命令用于明确执行本地开发实验，不会自动在正常 Camera 启动时运行。

## 固定来源、文件与校验

官方说明：[Ultralytics YOLOE 文档](https://docs.ultralytics.com/models/yoloe/)。视觉参考使用官方 `YOLOEVPSegPredictor.get_vpe`，再显式提供 embedding 给 `set_classes`；文本模式使用官方 `set_classes` 文本路径。YOLOE-26 的文本编码器是 MobileCLIP2 TorchScript，CLIP 包在此提供 tokenizer，不需要再安装完整 mobileclip 包。

模型放在忽略的 `data/Camera/improvement_models/`；编码器、源码、wheel 及安装审计放在其 `yoloe_text_dependencies/` 子目录。

| 文件 | 官方下载来源 | 字节数 | SHA-256 |
| --- | --- | ---: | --- |
| `yoloe-26s-seg.pt` | [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt) | 31,072,171 | `48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654` |
| `yoloe-26m-seg.pt` | [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg.pt) | 70,443,185 | `585f5ec9028fd358035da8d860c27c56be285a795cba2076fba536a4391c2c83` |
| `mobileclip2_b.ts` | [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts) | 253,794,476 | `35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f` |
| `CLIP-7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip` | [官方 Ultralytics CLIP 固定 commit](https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip) | 4,348,358 | `ea6799c740f2725175edee0881de9f354086e801dd33d4f43b17d18c8238fb54` |

CLIP commit 为 `7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40`，安装版本为 `clip==1.0`。官方 [pyproject.toml](https://github.com/ultralytics/CLIP/blob/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40/pyproject.toml) 声明的运行依赖为 ftfy、regex、tqdm、torch、torchvision。实际安装的小 wheel 如下；完整原始下载 URL、字节数和 SHA 保存在本地 `dependency_plan.json` 与 `downloaded_assets.json`，没有让 pip 在线解析依赖。

| 包 | 固定版本 | 安装范围 |
| --- | --- | --- |
| ftfy | 6.3.1 | Temp venv |
| regex | 2026.12.8，CPython 3.12 Windows AMD64 wheel | Temp venv |
| tqdm | 4.70.1 | Temp venv |
| wcwidth | 0.9.6 | Temp venv，供 ftfy 使用 |
| colorama | 0.4.6 | 已有同版本时只读继承，供 Windows tqdm 使用 |
| wheel | 0.48.0 | Temp venv，供离线构建 CLIP 使用 |

基础环境已有 Ultralytics 8.4.229、torch 2.15.0、torchvision 0.29.2、setuptools 84.2.1、packaging 24.2。隔离环境通过 `--system-site-packages` 读取这些已有包，未安装或更新基础环境。安装后确认基础解释器仍没有 clip、ftfy、regex、tqdm、wheel；隔离环境内 CLIP 的五个源码/词表文件逐字节等于上述官方 archive。

`YOLO_AUTOINSTALL=false` 必须在**任何 Ultralytics 导入之前**设置。直接在基础解释器导入 `ultralytics.nn.text_model` 可能触发其 CLIP 自动安装分支，因此不应把它当作只读探测命令。实验模块显式关闭自动安装，并在文本 backend 中核对 CLIP 来自当前隔离 venv。

## 重建 Temp 隔离环境：只消费已经保存的本地文件

从仓库根目录运行 PowerShell。下面假定上一节的文件及 wheel 已经在忽略目录中；若缺少文件，先明确获取相应官方资产并核对 SHA，脚本不会自行下载或更新包。整个安装过程使用 `--no-index --no-deps`，CLIP 构建还使用 `--no-build-isolation`。

```powershell
$projectRoot = (Get-Location).Path
$basePython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$venvRoot = Join-Path ([IO.Path]::GetTempPath()) 'focusbuddy_yoloe_text_20261208'
$isolatedPython = Join-Path $venvRoot 'Scripts\python.exe'

$env:YOLO_AUTOINSTALL = 'false'
$env:YOLO_OFFLINE = 'true'
$env:PIP_NO_INDEX = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'

if (-not (Test-Path -LiteralPath (Join-Path $venvRoot 'pyvenv.cfg'))) {
    & $basePython -m venv --system-site-packages $venvRoot
    if ($LASTEXITCODE -ne 0) { throw 'Temp venv creation failed' }
}

@'
import hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
from data_collection.Camera.ai_pose_paths import local_path

expected = (Path(tempfile.gettempdir()) / "focusbuddy_yoloe_text_20261208").resolve()
if Path(sys.prefix).resolve() != expected or sys.prefix == sys.base_prefix:
    raise RuntimeError("Use the explicitly selected Temp venv; never the base interpreter")
if "include-system-site-packages = true" not in (expected / "pyvenv.cfg").read_text():
    raise RuntimeError("Expected read-only reuse of existing system packages")

root = local_path(Path("data/Camera/improvement_models/yoloe_text_dependencies"))
plan = json.loads((root / "dependency_plan.json").read_bytes())
assets = json.loads((root / "downloaded_assets.json").read_bytes())["assets"]
for item in assets:
    path = root / item["filename"]
    if path.stat().st_size != item["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Local asset checksum differs: " + item["filename"])

wheels = [str(root / item["filename"]) for item in plan["packages"]]
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                "--no-cache-dir", *wheels], check=True)

commit = plan["official_clip_commit"]
# A short Temp source path avoids Windows build-path limits. The downloaded
# archive stays in ignored data; only this owned build copy is temporary.
with tempfile.TemporaryDirectory(prefix="fb_yoloe_clip_build_") as build_root:
    with zipfile.ZipFile(root / ("CLIP-" + commit + ".zip")) as archive:
        for item in archive.infolist():
            (Path(build_root) / item.filename).resolve().relative_to(Path(build_root).resolve())
        archive.extractall(build_root)
    source = Path(build_root) / ("CLIP-" + commit)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    "--no-build-isolation", "--no-cache-dir", str(source)], check=True)
'@ | & $isolatedPython -X utf8 -B -
if ($LASTEXITCODE -ne 0) { throw 'Offline isolated dependency preparation failed' }
```

无需激活 venv。后续每条命令都显式选择 `$isolatedPython`，避免误用基础解释器。实验将 Ultralytics 的设置文件写入每个新输出目录的 `runtime_config/`；编码器来自已保存的本地路径。Temp 被系统清理后，可按上述命令重新创建环境。

## 固定输入与可执行实验命令

新八帧的人工确认文件及对应的实际运行预测作为固定开发输入。人工框不传入文本 detector，也不用于选择词或阈值。

```powershell
$development = 'data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e'
$baselineCsv = 'data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261208T143731Z_8a4773827c/verification/controlled_trials/controlled_20261208T143731Z_41ffaa2259/camera_verification_v1_2026-12-08.csv'
$outputParent = 'data/Camera/cameraActivityDataCollection/verification/improvement_runs'
$smallModel = 'data/Camera/improvement_models/yoloe-26s-seg.pt'
$mediumModel = 'data/Camera/improvement_models/yoloe-26m-seg.pt'
$encoder = 'data/Camera/improvement_models/yoloe_text_dependencies/mobileclip2_b.ts'

$textArgs = @(
    '-X', 'utf8', '-u', '-B', '-m',
    'data_collection.Camera.camera_text_prompt_experiment',
    '--development', $development,
    '--encoder', $encoder,
    '--output-parent', $outputParent,
    '--baseline-evidence-csv', $baselineCsv,
    '--imgsz', '640', '--confidence', '0.25', '--threads', '4'
)

# Original canonical taxonomy, then the separately declared physical aliases.
& $isolatedPython @textArgs --checkpoint $smallModel --vocabulary-mode canonical --tiling whole-frame
& $isolatedPython @textArgs --checkpoint $smallModel --vocabulary-mode physical-aliases --tiling whole-frame

# Prior user-request extension, kept separate from the original taxonomy.
& $isolatedPython @textArgs --checkpoint $smallModel --vocabulary-mode prior-request-extension --tiling whole-frame

# Same vocabulary/thresholds: whole-frame plus four deterministic overlapping tiles.
& $isolatedPython @textArgs --checkpoint $smallModel --vocabulary-mode prior-request-extension --tiling fixed

# Scale comparison: actual medium checkpoint, still whole-frame and identical parameters.
& $isolatedPython @textArgs --checkpoint $mediumModel --vocabulary-mode prior-request-extension --tiling whole-frame
```

每次生成新目录，不覆盖过去的 raw、配置或评分。各条命令彼此独立；只需重现某一项时，运行对应的一条，不必重跑整组。默认 `--tiling whole-frame`，默认模型不会被改变。

视觉参考实验的独立入口如下。参考仅取旧 session 的已人工确认、可见且 `bbox_reviewed=true` 的框，每类按最大原图面积选择一个，面积相同按 source/object ID 稳定排序。遮挡或不确定框不作为正例，也不成为背景训练标签。

```powershell
$oldReferences = 'data/Camera/cameraActivityDataCollection/verification/learning/box_reviews/manual_2026-12-08T070413.556687_0000_07194198'
& $isolatedPython -X utf8 -u -B -m data_collection.Camera.camera_visual_prompt_experiment `
    --references $oldReferences --development $development --checkpoint $smallModel `
    --output-parent $outputParent --baseline-evidence-csv $baselineCsv `
    --imgsz 640 --confidence 0.25 --threads 4
```

无需重跑 detector 即可从已有 raw 文件重建派生比较：

```powershell
& $isolatedPython -X utf8 -B -m data_collection.Camera.camera_visual_prompt_experiment `
    --derive-only 'data/Camera/cameraActivityDataCollection/verification/improvement_runs/visual_reference_20261208T224958Z_ee6deadd'
```

## 词汇、几何与来源合同

- **Canonical：** 项目 `focusbuddy_camera_objects_v1` 的全部 20 个实体类别，排除 `other`、`uncertain`、`no_object`。词表 hash 为 `04b294db5be807398089d525d4e65124f84f673b9a19df66c268b20a2bfc6fc6`。
- **Physical aliases：** 24 个物理 prompt。`monitor` 展开为 `computer monitor / laptop computer / television / desktop computer`；camera 使用 `camera / action camera`；mouse 使用 `computer mouse`；cell phone 使用 `mobile phone`。原始 prompt 类保留，评分仍使用已有固定 taxonomy 投影。hash 为 `26301e9ce1eb57a6c9aeafed61fe30b7705467dece4b3f8a2cc8d14f543df0a7`。
- **Prior-request extension：** 在上一版本增加此前用户明确提出的 `speaker / circuit board / electronic components`，总共 27 个 prompt。独立版本 hash 为 `f304a5a5c2dd81fec2d00ced428557c14896c9e1d663d289577c0f2a761c9e01`。没有从新八帧标签挑词，也没有把其 literal `mirro` 等标签改成词表内类别。

所有实验固定 CPU 四线程、`imgsz=640`、保存 raw 的 confidence `0.001`、candidate confidence `0.25`、模型 agnostic NMS IoU `0.7`、每视图 `max_det=300`。raw 指库的 predict/NMS 输出，不是未经处理的网络 logits。

Fixed tiles 为 whole-frame 加四个角上的等大 crop，每个宽、高分别为原图的 `ceil(2/3)`，自然重叠约原图的 1/3。位置只由当前图片宽高计算，不依赖桌面位置或人工目标框。每个视图仍使用相同 640 输入参数。距任一 tile 边不超过一个原始视图像素的框标记 `tile_border_contact`，保留 raw，但不进入 tile candidate；whole-frame 框仍可进入。这只是固定边缘启发式，不是物体可见性证明。

每个 tile 的原始局部 `bbox_xyxy` 保留，另存 `source_bbox_xyxy`、`raw_model_bbox_xyxy`、`tile_origin`、`inference_view_id` 和 `detection_source`。`inference_views` 还保存每个视图未改的原始输出与单独耗时；逐帧 `elapsed_seconds` 是全部视图的耗时。

| 来源 | `provider_origin` / `source` | 含义 |
| --- | --- | --- |
| 视觉参考 | `local_yoloe_visual_reference` | 人工旧框只用于 `USER_REFERENCE` embedding；模型输出仍未验证 |
| 文本 prompt | `local_yoloe_taxonomy_text` | `PROJECT_TAXONOMY_TEXT_CONDITIONED_MODEL`，不是用户对预测的确认 |
| 冻结基线 | 原始 recorded local YOLO/hand ROI 来源 | 保留原 `current_predictions` 与模型名 |

`set_classes` 在当前进程设置类别/embedding，没有 optimizer、反向传播或 checkpoint 权重训练。s/m 的 raw、candidate、derived `model_name` 使用实际 checkpoint 文件名，m 不会被标为 s。

Candidate 与 fusion 都通过现有 `verification_comparison.current_effective_predictions` 的同一 entity 规则：class-independent IoU `0.65`，每组保留最高原始 confidence；fusion 同分时保留先加入的基线。各模型 confidence 未校准，这种 union 只是开发候选，不是概率融合或正式产品策略。冻结基线在八帧上应用同一规则后 class/box 均保持 idempotent。

派生文件复用了历史 evaluator 的 `local_predictions` / `effective_predictions` 字段名，但 `policy_labels` 和 `comparison_role` 明确说明它是**离线新本地 backend 候选对照**。不能把其 `effective_predictions` 或 evaluator 的历史 `hybrid_actual` 名称解释为实际运行中已发生的云 AI 修正。

## 已保存的运行与开发评分

所有目录均在 `data/Camera/cameraActivityDataCollection/verification/improvement_runs/`：

| 实验 | 目录 |
| --- | --- |
| s 视觉参考 | `visual_reference_20261208T224958Z_ee6deadd` |
| s canonical whole-frame | `taxonomy_text_canonical_20261208T230050Z_b8bcea8d` |
| s physical aliases whole-frame | `taxonomy_text_physical_aliases_20261208T230124Z_5574f129` |
| s prior-request extension whole-frame | `taxonomy_text_prior_request_extension_20261208T230145Z_65046448` |
| s prior-request extension fixed tiles | `taxonomy_text_prior_request_extension_tiles_20261208T230444Z_b65b9cd6` |
| m prior-request extension whole-frame | `taxonomy_text_prior_request_extension_20261208T230556Z_9ec3665b` |

核心文件为 `raw_predictions.json`、`candidate_vs_frozen_yolo_common_dedup.json`、`fusion_vs_frozen_yolo_common_dedup.json`。视觉参考另存 `user_reference_embeddings.npz`；文本实验另存 `frozen_vocabulary.json`、`project_text_embeddings.npz`。文本运行的 `runtime_provenance_verification.json` 是后来新增的审计 sidecar，记录隔离依赖、固定 CLIP commit、源码校验、embedding/词表/原 raw hash，没有修改原预测。

以下为同一新八帧、同一人工参考、相同 entity 去重和严格 IoU `0.5` 下的开发评分。110 个可见人工对象保留在分母，遮挡区域按已有 evaluator 的固定 ignore 规则另记；没有把 UNKNOWN 或漏检算成正确。

| 开发方案 | Precision | Recall |
| --- | ---: | ---: |
| 冻结 recorded YOLO 基线 | 62.50% | 18.18% |
| s 视觉参考 standalone | 72.73% | 21.82% |
| s 视觉参考 fusion | 60.00% | 27.27% |
| s canonical text standalone | 47.73% | 19.09% |
| s physical-alias text standalone | 53.49% | 20.91% |
| s prior-request-extension text standalone | 51.11% | 20.91% |
| s fixed-tiles text standalone | 42.86% | 21.82% |
| s fixed-tiles text fusion | 36.36% | 21.82% |
| m whole-frame text standalone | 53.49% | 20.91% |
| m whole-frame text fusion | 46.94% | 20.91% |

扩大模型或加入 tiles 没有在这批数据上带来可接受的 Precision/Recall；fusion 的额外 FP 也保留在报告中。以上均没有接近 80%/80% 验收，不能以某个单项 Precision 或条件正确率替代完整目标。

记录的 CPU 总耗时含加载：s canonical 7.391s、s aliases 7.031s、s extension 6.968s、s fixed tiles 11.547s、m whole-frame 8.187s。fixed tiles 逐帧为 0.703–0.922s，m whole-frame 为 0.313–0.485s。这些是本机开发测量，不是部署帧率保证。

本次工具与生命周期联合回归 161 项通过；其中开放词汇工具的 14 项测试使用 fake backend，覆盖来源隔离、固定词汇、raw 不变、统一去重、tile 映射/边界与实际 m 模型名。测试通过不能替代视觉准确度验证。正式验收仍缺少未参与这些开发决策、独立新环境中的完整人工标注测试集。
