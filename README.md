# FocusBuddy

This is an IoT project designed to monitor people at work and ensure they don't get distracted.

## Loopy 实机与实验材料

- [实机交互与复现说明](docs/focusbuddy_gpt_handoff_2026-12-10.txt)记录了语音、专注模式、硬件反馈和已完成的实机测试。
- [课程实验数据与图表](docs/evidence/FocusBuddy_Loopy_coursework_evidence_complete_2026-12-10.zip)包含可公开的脱敏数据、测量结果和复现材料。[后续实机语音与退出专注测量](docs/evidence/loopy-live-timing-2026-12-10.json)单独列出真人测试的延迟。
- [`firmware/Loopy_ESP32_v12_3`](firmware/Loopy_ESP32_v12_3)包含 ESP32-S3 固件源码和空白网络配置模板。源码包含已通过编译的严肃警告取消补丁。构建说明见[固件文档](docs/loopy_firmware_voice.md)。

发布时 Loopy 的 100 项测试和专注逻辑的 87 项测试通过。全库 2,881 项测试仍有 7 项失败和 47 项错误，集中在 Camera 实验的实时界面、手部提问门控及语音实验接口等路径。

## 课程验收与视觉AI价值研究

新增真实`local`用户学习后端与A／B／C同源对照入口：A冻结本地原型，B本地＋用户学习，C在独立分支增加获准的视觉API。默认不调用云端，C未执行不计作零准确率；轮间训练和新环境人工评价分别审计。见[完整运行手册](docs/camera_ai_value_runbook.md)、[研究设计](docs/camera_ai_value_study.md)和[课程完成跟踪](docs/focusbuddy_completion_tracker.md)。[证据目录](docs/focusbuddy_evidence_catalog_2026-12-10.md)列出了真人交流和视觉对照的已测结果。跨环境 80% 验收仍待完成。

## Camera Phase 3：Dynamic Hand ROI

正常 Camera Single 模式暂定 Heavy + 安全人物裁剪 + 可靠性过滤，并对当前可靠手腕追加本地 YOLO 手部 ROI；Full 保留可选。腕点缺失时保留全画面检测，不推断双手空闲。运行 `py -3.12 data_collection/Camera/live_yolo.py --imgsz 320`，新记录使用原 Camera 目录的单份 v4 CSV，旧数据保留。视频/截图需显式开启，见 [Phase 3 运行与回退说明](docs/camera_phase3.md)及[右臂原因审计](docs/phase3_right_arm_audit.md)。

## AI 辅助 Pose 参考标注

独立实验工具通过 `ai_pose_annotation.py capture / annotate / evaluate` 完成本地选帧、显式授权的云端标注和本地评估。只将原始无标注图片、尺寸和固定关节说明发送给 AI，不发送 Full／Heavy 预测或骨架；AI 标签是待核查的参考，不能当成人工 Ground Truth。默认不上传，历史 Camera 数据不变。运行命令、保存位置和隐私说明见 [AI Pose 标注说明](docs/ai_pose_annotation.md)。

## PC 软件与浏览器活动共用一个 CSV

两个采集程序直接写入同一天的同一个文件：

```text
data/PC/activityTimeline/activity_timeline_YYYY-MM-DD.csv
```

这是一张按发生时间排列的活动记录表，每个软件采样或浏览器事件是一行。读取和导出只需要这一个文件。新采集不再另写 `pcActivityDataCollection`、`pcBrowserDataCollection`，也不再生成时间段汇总或运行每 30 秒重建的后台任务。

下面是示意数据（仅展示常用列）：

| timestamp_utc | source | app_process | activity_title | domain |
| --- | --- | --- | --- | --- |
| 10:00:00 | pc | code.exe | focusbuddy_pc_logger.py - FocusBuddy | |
| 10:00:02 | browser | chrome.exe | 物联网课程 - YouTube | www.youtube.com |
| 10:00:04 | pc | winword.exe | 课程报告.docx - Word | |
| 10:00:06 | browser | firefox.exe | 解释物联网设备 | chatgpt.com |

软件窗口标题和浏览器标签页／侧栏会话标题统一放在 **`activity_title`**，通过 `source` 区分 PC 与浏览器。浏览器事件自身就是一行，不要求同期必须有 PC 样本，也不把网页强行套到其他软件上。PC 的浏览器窗口采样与标签页事件是不同观察来源，不要将记录条数当成使用时长。

## 启动

更新后先停止仍在运行的旧 PC logger 和旧 receiver。以后只需在项目根目录的一个终端运行：

```powershell
py -m pip install psutil
py data_collection/PC/focusbuddy_pc_logger.py
```

这一个命令同时启动 PC 采集和浏览器接收器，日志显示在同一终端；按一次 `Ctrl+C` 一起停止，并关闭原生侧栏交互监测。接收器无法启动时不会只留下 PC 单独采集；任一采集模块异常退出时会关闭另一模块。`start_focusbuddy.py` 负责统一启停，VS Code 直接运行 `focusbuddy_pc_logger.py` 也使用该入口。

PC 每 2 秒记录前台软件、可取得的窗口标题和键鼠空闲秒数。浏览器接收器接收 Chrome、Edge、Firefox、Brave、Opera、Vivaldi 等已开启扩展的事件；健康检查为 `http://127.0.0.1:8766/health`。已有扩展无需因为统一启动而重载，仍需保持记录模式开启。浏览器安装与侧栏识别见 [浏览器说明](data_collection/PC/browser/README_zh.md)。

两个采集模块默认共用固定项目路径，不受当前终端所在目录影响。如需自定义目录，在这个终端设置一次 `FOCUSBUDDY_ACTIVITY_DATA_DIR` 即可。旧 `FOCUSBUDDY_BROWSER_DATA_DIR` 不再控制新的输出。只有单独排查 PC 采样时才用 `focusbuddy_pc_logger.py --pc-only`；`browser/receiver.py` 仍可作为独立诊断入口，正常采集无需另开终端启动。

## 标题与字段

标题开关在 [pc_logger_config.json](data_collection/PC/pc_logger_config.json)，保存后下次采样自动读取：

- `window_title.enabled`：所有 PC 窗口标题的总开关。
- `window_title.default`：未列出进程的默认值，随项目提供为 `false`。
- `window_title.processes`：按进程名开关，例如 `"code.exe": true`、`"winword.exe": false`。默认开启常见文档、PDF、开发工具；聊天软件和未知进程默认关闭。浏览器标签页标题由扩展提供，PC 不重复读取浏览器窗口标题。

统一 CSV 使用 UTF-8 BOM，只保留以下 **8 列（保留来源）**：

```text
timestamp_utc,source,app_process,activity_title,domain,activity_surface,idle_seconds,event_type
```

分别表示时间、来源、软件、活动标题、网站、活动区域、空闲秒数和记录原因。`source` 为 `pc` 或 `browser`，浏览器名称体现在 `app_process` 中。`activity_surface` 区分软件、浏览器窗口、主标签页、侧栏或未知焦点。标题无法获取或被配置关闭时留空，不从文档或聊天正文中补猜；PC 终端仍显示标题采集状态。

保存的是软件、网站域名、标签页／会话标题等元信息，不保存 URL、文档正文、网页摘录、聊天正文或输入内容。空闲时间表示距上次键鼠操作多久，不直接表示专注或分心。

这次只精简列：PC 仍每 2 秒逐条保存，浏览器原有的激活、焦点、滚动、心跳等事件继续记录，不新增按活动合并、限频或定期采样过滤。进程内仍用完整事件指纹识别网络重试，指纹不写入 CSV；同刻但被删除的 URL 不同的事件也不会误合并。进程重启后，8 列不足以可靠还原已删除的差异，因此不强行去掉无法确认重复的投递。

## 时间、排序与并发

统一使用 UTC **发生日期**分文件。PC 使用采样时刻；浏览器在内部优先使用有效、含时区的事件时间，无效时回退到接收时间，最终只输出一列 `timestamp_utc`，保留原时间精度。UTC 次日自动新建文件；迟到的昨天事件回到昨天文件并按时间插入。同一时刻的多条记录保持原顺序。

两个采集器共用线程／进程文件锁，避免交叉写行和重复表头。正常顺序事件直接追加；乱序事件经过校验后原子排序写入。进程内可确认的重复投递会跳过，不同时间、不同浏览器、不同标题的观测保留；已有文件中的重复行也保留。

## 已有数据合并

新运行不需要合并后台程序。下面的工具只用于把旧的两类 CSV 导入现在这个统一文件：

```powershell
py data_collection/PC/build_activity_timeline.py --dry-run
py data_collection/PC/build_activity_timeline.py
# 可选：只导入一个 UTC 发生日期
py data_collection/PC/build_activity_timeline.py --date 2026-11-09
```

工具读取旧 `pcActivityDataCollection/pc_activity_YYYY-MM-DD.csv` 与 `pcBrowserDataCollection/browser_activity_YYYY-MM-DD.csv`，不重复导入 `_origin`、归档及备份。原始文件不修改、不删除；已有统一事件也保留，重复执行不会增加相同事件。无效行或文件数量会报告，原件仍保留。

之前生成的起止时间／时长汇总表，会先按原字节备份到 `activityTimeline/backups/<短运行编号>/original.csv`，附 SHA-256 清单，再将正式 CSV 改为逐条活动记录。旧 PC 没采过的标题无法事后补齐。`.gitignore` 排除数据、备份、活动 CSV 和视频；不要强制提交私人记录。

旧 21 列统一 CSV 转为 8 列前，同样先备份原件与校验清单。转换按原顺序逐行投影，行数不变，即使删除的列让两行看起来相同也保留两行。新程序首次追加旧版当天文件时可自动升级；格式未知或转换失败时保留原件并拒绝盲目追加。

## 手机当前推断状态

手机接收器完整保存每个原始事件及接收时间，同时提供带密钥鉴权的 `GET /state`。公开状态只有 `ACTIVE`（正在使用具体 App）和 `INACTIVE`（当前没有使用 App），`status_scope="app"`，不表示手机是否亮屏或用户是否正在操作。默认 `--event-buffer-seconds 0`，打开、关闭及附带观测的复合请求保存成功后立即更新状态，`pending=false`，无需等待。启动时无事件也显示 `INACTIVE`，但 `confidence="none",inference_reason="no_events"`，表示尚未记录到具体 App。

关闭请求的 `app` 可为具体被关闭的 App 名称，也可为 `unknown`；多个 App 共用自动化时推荐固定 `app=unknown&event=closed`。可额外追加独立的 `observed_app=URL编码后的App名称`，用于保留下拉面板时读到的当前 App。原关闭记录仍保留，同一请求另存一条同时间的 `foreground_observed` 记录，原四列 CSV、HTTP 和 Access key 验证保持兼容。具体观测可作为 `ACTIVE` 的推断依据，空值或 `unknown` 不恢复 App；若手机端真实离开时仍返回旧 App，这项观测就无法准确区分两者。手机端配置采用“如果有值／否则”两条完整地址，不需要自定义变量，见 [逐步动作说明](data_collection/Phone/README_zh.md)。

App 状态没有有效期，同一个 App 使用再久也不会自动清空；兼容参数 `--state-ttl-seconds` 只接受 `0`。默认按接收顺序处理，没有跨请求重排序或隐藏的切换等待，因此晚到的未知关闭可能覆盖新打开；提高关联准确性需要额外的时间、ID 或新观测。`--event-buffer-seconds` 仍接受 `0..60`，正值仅用于诊断旧缓冲行为。状态包含中文 `state_label`、`is_using_app`、来源及依据时间；缺失关闭事件或手机断网时，最后 App 可能继续保留，机器人应结合依据和其他传感器判断。

正常手机采集只需运行 `py data_collection/Phone/phone_event_server.py`。终端启动显示 `FocusBuddy 手机采集已启动（UTC；Ctrl+C 停止）`，之后仅在使用状态或 App 名称变化时显示 `HH:MM:SS | 正在使用：小红书` 或 `HH:MM:SS | 当前没有使用 App`，时间为 UTC；重复事件和内部依据变化不刷屏，错误仍显示简短单行。排查时使用 `py data_collection/Phone/phone_event_server.py --debug`，才显示详细启动信息、`[received HTTP]` 和 `[state]` JSON。终端精简不影响完整 `/state` JSON 或原始 CSV。

旧关闭快捷指令若明确发送 `event=closed`，但 `app` 缺失或为空白，服务会规范为 `unknown closed` 正常保存；有具体观测保持 `ACTIVE`，无观测为 `INACTIVE`。仍推荐固定填写 `app=unknown`。缺失／非法事件类型、打开事件缺少具体 App 等输入继续拒绝且不改变数据或状态；单行错误会具体指出参数类别，不打印 URL 或密钥，便于定位原先笼统的“无效事件”。

`app` 和 `observed_app` 兼容多一层 URL 编码的 Unicode 名称：仅当残留 ASCII 编码文本的百分号转义合法、严格 UTF-8 解码成功且结果含非 ASCII 字符时，最多额外解码一次，规范名用于匹配与新增 CSV 记录；普通 ASCII、纯 ASCII 的 `%20`／`%25`／`%2F` 及普通百分号保持原样，旧文件、`key`、`event` 不额外处理。`--debug` 的 `[name decoded]` 显示前后名称，默认终端不增加输出。手机端仍应只编码 App 名称一次，不编码整个 URL；仅解码不能修复面板恢复没有 `opened`，还需独立的 `observed_app` 观测。

原有 `/event` 可额外接收 `device_locked`：在“已打开”和“已关闭”自动化中都添加原生“获取设备详细信息 → 设备已锁定”，将实际返回结果独立附到原 URL 的 `&device_locked=`，不要填 App 名称。接受 `true/false`、`1/0`、`yes/no`、`是/否`，空值、其他值或重复参数返回 `400`。显式锁定优先于 App／观测，立即为 `INACTIVE` 并清除待处理事件，保持到显式解锁；因此打开自动化也应传新值。解锁本身不恢复历史 App。`/state` 保留锁定布尔值或 `null`、时间、来源和年龄，`screen_state` 仍为 `UNKNOWN`；每项显式锁定报告在原四列 CSV 同次记录后追加一行 `unknown,device_locked` 或 `unknown,device_unlocked`，旧数据不改。先重启 `--debug` 实测原生返回，不能把第三方动作延迟或物理熄屏等同于这个原生字段；本次没有补齐控制中心收起后的恢复信号。操作见 [手机状态说明](data_collection/Phone/README_zh.md)。

## 可选 Camera 物体 AI 复核与识别记忆

原采集默认不调用 AI。使用 `py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --ai-verification mock` 可启用本地 Mock 流程：按事件异步复核、同轨迹证据缓存、用户纠正和独立预算账本；不上传图片、不使用密钥，也不启动训练。AI 候选始终先作为伪标签，不能覆盖 YOLO 原始输出。

当前本地识别低分复核阈值为90%，未检测到手机时优先检查当前可靠手部区域；Single 还提供动态屏幕候选和近似头部方向上下文。它们不等于眼动、真实注视或工作状态，见[ROI 与候选说明](docs/camera_attention_roi.md)。

当前默认视觉复核为 **GPT‑6.1 Sol + medium + compact**，输出上限8192 tokens、请求超时60秒，画面与本地识别异步继续。`--profile live-terra` 可显式比较 Terra Medium，`--profile sol61-max` 保留同型号 Max 对照；均不会自动切换或增加总预算。预算达到上限或余额不足下一次预留时，终端和实时画面会明确提示并停止新增收费请求。次数上限、费用上限与账本/配置错误分开提示；具体配置见[预算与模型说明](docs/adaptive_vision_verification.md#云端分析开关隐私与预算)。

手部关键类别默认手机、电脑；任意一类没有90%的本地检测支持，或附近零物品检测时，安排区域AI复核，并与同区域手机检查合并。稳定证据去重，新缺失类别或新视觉证据允许重新检查，预算与隐私开关保持有效。

AI 实际复核的是**整张无标注原图**，并返回全画面的多个物品名称及位置；ROI 只负责触发和重点关注，同帧目标合并为一次调用。`--verification-comparison` 显示严格对应的原始来源帧和整帧 AI 标注，L 可切回当前实时画面，旧标注不会叠加到新帧。默认 API 仍关闭，测试用 Mock 不上传图片。

最终识别采用 **AI 优先**：AI 给出明确且仍有效的对应物体答案时，即使与 YOLO 不同，也采用 AI 类别；YOLO 原始记录继续保留。AI 自身不确定、过期或调用失败时仍待确认。AI 标签不自动变成人工真值或已审核训练标签。

使用 `py -3.12 data_collection/Camera/evaluate_verification.py --demo` 运行合成 Mock 三策略回放。真实准确率评价需要可信的人工标签；调用减少不代表识别质量没有下降。配置、隐私开关、缓存失效规则、记忆及训练样本接口见 [自适应视觉复核说明](docs/adaptive_vision_verification.md)，指标和未来微调条件见 [离线评价说明](docs/verification_evaluation.md)。

增强分支支持 AI 新物体候选入库、连续源帧验证及可选的自然语音确认。`--local-voice-feedback` 围绕当前可靠互动目标简短提问，默认不弹历史源图卡片；用户追问“哪个？”／“Which one?”时才补充有依据的描述。默认英文 Warm B 英音，中文 C Bright 可选。提问后立即收听，最多等待6秒开始回答，静音或听不清共补问一次。单段回答最多5秒，云端转写默认关闭、预算最高US$0.01/24小时。用户回答只确认类别，不验证自动框；独立授权的实时训练队列和批量训练规则见[自然实时学习流程](docs/camera_closed_loop_learning.md)。原型基线不读取增强候选库。

Camera 识别持续改进的开发结果、冻结原型及独立验收边界见 [2026-12-08 改进记录](docs/camera_improvement_2026-12-08.md)。当前尚未证明达到跨环境 80%；人工确认如何反馈到增强分支见 [反馈链路说明](docs/verified_recognition_feedback.md)。

AI请求超时、没有触发提问、Medium／Luna配置与本地问答修复，见[2026-12-09 改进日志](docs/camera_improvement_2026-12-09.md)。日志分别记录真实测试、模拟回归和待实测结果。

新增独立的[三轮完整学习闭环对照](docs/camera_closed_loop_learning.md)：左侧冻结原版，右侧串联同帧本地检测、AI、语音纠正、识别记忆和轮间批量训练。只有经过完整边框审核的新样本才用于训练，通过候选验证后才在下一轮采用。默认仅准备计划，Mock 不使用真实设备或 API；真实实验需要独立启用云端、训练图片与录制选项。结果逐轮保留，不预设准确率单调提高。
候选冻结与新环境人工资料登记工具见 [最终测试入口](docs/camera_final_test.md)，当前没有新增真实留出测试数据。

## 验证

中文声线为 **C Bright**；英文采用用户最终选择的**旧版温暖英音 Warm B**（`cosyvoice_native_warm_v2`，原生速度、不做额外变速或变调）。AI 生成的新问句、回答和提醒可以交给统一的本地动态语音服务；常用句缓存用于加速。新文本合成在后台进行，失败保留文字，不换成系统声。`py -3.12 -X utf8 -u -B scripts/speak_assistant.py --language en-US --text "What would you like to work on today?" --speak` 可播放一条新句子，不开麦、不调用 API。首次 CPU 合成需要等待，不能保证实时对话；重启已有语音程序后使用新配置。详见 [统一动态语音输出](docs/camera_recognition_learning.md#统一动态语音输出2026-12-08)。

```powershell
py -B -m unittest discover -s tests -v
node tests/test_firefox_focus.cjs
node tests/test_ai_tab_metadata.cjs
node tests/test_chrome_delivery.cjs
node tests/test_firefox_tracking.cjs
```

自动测试使用临时合成数据，覆盖 PC 与多个浏览器直接共用同一 CSV、排序、迟到事件、UTC 跨日、线程／进程并发、去重、标题开关、历史备份和正文不进入统一文件。Firefox 侧栏依赖 Windows 暴露的结构；无法确认时记录未知，不代表所有浏览器及版本已实机验证。
