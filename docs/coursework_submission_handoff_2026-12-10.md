# FocusBuddy 课程提交材料交接

## 现在可用

| 材料 | 用途与状态 |
| --- | --- |
| [汇总证据包](../data/Fusion/coursework_evidence_20261210/FocusBuddy_Loopy_coursework_evidence_complete_2026-12-10.zip) | 包含下方三份证据、实体板静音回执、一键启动的合成画面测试、实际文本聊天回执和最新版相关源码。给报告助手只需提供这一份。 |
| [主证据包](../data/Fusion/coursework_evidence_20261210/FocusBuddy_Loopy_coursework_evidence_2026-12-10_034735Z.zip) | 供撰写和核对报告。优先读包内 `course_context.md`、`development_chronology.md` 和 `evidence/measurement_readme.md`。含脱敏实验摘要、图表和代码摘录。选这份 03:47 版。 |
| [工作位检测补充包](../data/Fusion/coursework_evidence_20261210/FocusBuddy_workstation_supplement_2026-12-10_041353Z.zip) | 记录原版为何漏掉离席、增量读取验证和修复后的双音提醒。与主证据包一起提供给报告助手即可。 |
| [Loopy 双语固件与设备验收补充包](../data/Fusion/coursework_evidence_20261210/FocusBuddy_Loopy_bilingual_board_supplement_2026-12-10_042409Z.zip) | 记录实际刷写资源、英中语音包和两轮静音注入测试。第二轮通过设备回读核对六个屏幕渲染状态，报告时与现场听觉、动作和相机测试分开列证。 |
| [带实体板遥测的候补演示](../data/Fusion/coursework_video_20261210/FocusBuddy_demonstration_telemetry_fallback.mp4) | 可直接本地预览的 4 分 02 秒候补片。01:42–02:18 展示实际刷写校验和静音设备状态回读。H.264 全片 7,260 帧可解码，音轨静音。文件约 277 MB，沿用需先审片的原实测画面。 |
| [本地初剪](../data/Fusion/coursework_video_20261210/FocusBuddy_evidence_cut_local.mp4) | 4 分 02 秒，1280 × 720，20 FPS。全片 4,840 帧可解码，六个源文件的 SHA-256 都与剪辑回执一致。初剪是静音的，01:42–02:18 仍待实体镜头。含原实测工作位画面，先在本机审片。 |
| [视频脚本与装配说明](coursework_demo_assembly.md) | 含英文旁白、镜头顺序、插入命令及可选旁白音轨。分段旁白不覆盖实体收音。 |
| [双语固件源码](../data/Fusion/loopy_deployment_20261210/Loopy_v12_3_WarmB_CBright_source.zip) | 实际刷写版本的源码包。只含连接设置占位符，附语音生成清单和静音验收。编译并上传到 COM5 的设备采用英音默认，支持中英文切换。 |

三个证据包的 ZIP 完整性通过检查。主包中的 62 条文件清单记录已逐项复核。包内排除了原始录像、个人活动明细、原始语音、账号标识和凭据。`source_excerpts/` 是相关代码摘录，完整代码提交仍需另用审查过的源码副本。原固件 ZIP、原始采集目录、原始刷写日志和未审片视频保留本地。

## 醒来后补录一个镜头

用没有私人内容的测试页录一段 30–45 秒的连续画面，同时拍到 Loopy 和应用反馈。依次展示任务设定、一次场景变化及设备响应，保留现场声音。如果使用回放或手动触发，在画面上注明来源。电脑的短高音和双低音可用于定位测试事件，实体声音和动作单独以镜头实证。工作位空出属于离席检测，报告时单独列证。

保存为 `data/Fusion/coursework_video_20261210/robot_live.mp4`，再从项目根目录运行。输出路径须尚未存在。

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File scripts/assemble_coursework_video.ps1 `
  -RobotClip data/Fusion/coursework_video_20261210/robot_live.mp4 `
  -Output data/Fusion/coursework_video_20261210/FocusBuddy_demonstration.mp4
```

可另加 `-NarrationBefore <开场.wav>` 和 `-NarrationAfter <收尾.wav>`。装配器会核对成片在 5 分钟以内，并保留插入镜头的原声。导出后逐段确认无私人画面、声音可听、评阅账号能打开成片链接。

## 写报告和最终提交

依课程指南，提交单个 PDF，正文最多 6 页、字号至少 10 pt。封面填写课程、学号、可访问的代码和数据以及视频链接。提交时间为 **12 月 10 日 16:00，伦敦时间**。实验结论保留场景、样本数和证据类型。桌面类集合 F1 的 57.78% 与 75.47% 来自 12 个复核帧。14.834 秒是回放到提示标志的时间。软件音频回执、用户听见的语音和实体动作各有各的验收依据。 [证据索引](focusbuddy_evidence_catalog_2026-12-10.md)
