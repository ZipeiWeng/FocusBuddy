# Loopy 实体接入

FocusBuddy 在电脑上读取 Camera、PC、Browser 和 Phone 的观测记录，形成按任务划分的 5 秒判断窗口。桥接器经局域网把在场状态及任务证据发给 Loopy。ESP32 负责屏幕、录音门、扬声器、触摸、提醒和经校准的动作。电脑启动后先核对固件版本、语音包和任务修订号。断流、证据过期和模式切换都保留未知状态。

## 声音和双语

- 启动语言为英式英语 Warm B。语音输入在本地识别中英文。指定 `--sensevoice-model <模型目录>` 并加载 Sherpa-ONNX 后，唤醒后的完整语音先通过 Silero 人声检测，再由 SenseVoice int8 转写，结果不明确时交给 Faster-Whisper。识别到中文后使用 C Bright，下一句为英文时回到 Warm B。
- 双击眼睛或直接喊 “Loopy” 都会触发同一个语音输入流程。Loopy 用已缓存的 “Yes?” 或“怎么啦？”确认，播完后收音。单击显示触摸反馈。`--pc-wake --wake-word-runtime <目录>` 在电脑麦克风上连续运行专用 Sherpa-ONNX 关键词模型，板载麦克风仍可通过本地 Whisper 处理候选唤醒片段。唤醒确认沿用上一次已选语言。唤醒候选和命令录音在内存中处理。
- 日常自由聊天可加入 `--allow-cloud-chat --chat-max-usd 0.05`。专注时也想在明确唤醒后自由聊天，可同时加入 `--pc-wake --allow-focus-chat`。只有已启用的聊天轮次文本会发给 GPT‑6 Luna。回复语音在本机生成，费用共用本次运行的预算。计时、活动确认和分心判断均走本地。 [OpenAI API 定价](https://platform.openai.com/pricing/)
- 每次 Loopy 说完会再开一个 10 秒输入窗口，窗口内可直接接话。`--pc-reply` 在这个窗口使用电脑麦克风，无法取得有效语音时回退到 ESP32 麦克风。电脑端约 0.5 秒静音后结束采样，ESP32 端约 0.6 秒，电脑收到录音后直接处理。转写成功的续说会作废尚未播放的旧回复。播放中由本地人声检测、转写和回声比对识别插话。
- 日常模式下，在场且没有进行对话时，Loopy 会随机过一段时间问候用户，或询问上一次专注任务进行得怎样。问完会打开短暂的回复窗口。专注中暂停这些主动闲聊。
- 支持对话反馈的固件会以短上扬音和聆听标记提示可以开口，处理时显示思考标记。聆听窗口内超过 10 秒没有开口时，短下沉音提示回到待机。
- 支持日常心情的固件可识别诸如“做个难过的表情”和 “Look happy” 的指令。心情也会根据问候、用户主动描述的情绪、在场和空闲情况更新。生气使用眼睛动画和短音效。心情变化不会开启马达，专注状态和对话阶段拥有显示优先级。
- 取下手臂道具并清空摆动范围后，可单独加 `--voice-wave`。在日常模式说「Loopy，挥挥手」「生气一下」或 “Wave your arm”，已校准且归位空闲的手臂会执行一组原固件的上下挥手。状态表情和「打我一下」仍只走表情和音效路径。`--voice-wave` 独立于专注和闹钟动作使用的 `--clear-arm`。ESP32 重启后，校准参数会保留。再次清空摆动范围后，需要在控制页让手臂居中并回原位。

## 启动和验收

保持 ESP32 和电脑在同一可信私有网络，使用控制网页的地址。下面的命令会提示隐藏输入控制口令。密码与令牌只用于本地运行。

```powershell
py -3.12 -X utf8 -B scripts/run_loopy.py check --address <Loopy私有IPv4>
```

一键启动会同时启动电脑、浏览器、手机和 Camera 接收，认证并连接双语 Loopy。默认静音。下面的演示配置开启机器人声音、本地语音识别和电脑端唤醒词。若想让 Loopy 询问任务，启动后说 “Loopy, start focus mode”。若希望直接采用配置中的任务，可另加 `--start-task`。

```powershell
py -3.12 -X utf8 -B scripts/start_loopy_system.py `
  --address <Loopy私有IPv4> --profile <任务配置JSON> --audio --voice-input --pc-wake
```

如果四路采集已经在运行，可以只开桥接器，把下面路径替换为实际采集目录。现有电脑短音测试可以单独运行；正式演示通常只开一处提醒，以便听清机器人的反馈。

```powershell
py -3.12 -X utf8 -B scripts/run_loopy.py run `
  --address <Loopy私有IPv4> --profile <任务配置JSON> `
  --timeline <PC和Browser采集目录> --phone <Phone采集目录> `
  --camera <C验证CSV所在目录> --camera-observations <Camera观测CSV所在目录> `
  --pc-wake
```

`--start-task` 可直接启动配置中的任务。日常模式下可以说 “Loopy, start focus mode”，听到问题后回答任务名称，也可以直接说 “Loopy, start focus mode to develop a robot”。结束时说 “Loopy, end focus mode”。日常与专注都可通过语音唤醒或双击屏幕开始录入。

设置提醒可以说 “Set a timer for fifteen minutes” 或“明天早上八点叫我”。“What timers are set?” 查询下一条提醒。“Cancel reminder number two” 取消指定编号，“Stop the alarm” 停止响铃。这些操作支持中文，均在本机处理。会议信息按伦敦时区解析，提前提醒保留约定时刻及通知时刻。

专注模式下，判断信号来自用户预设及真实观测。Loopy 在明确唤醒后接话，分心警告仍按已确认的连续证据触发原语音。判断不确定时，眼睛静音眯起。要核对当前活动，可以说 “Loopy, check my focus” 或“Loopy，我分心了吗”。Loopy 先问正在做什么，相关性仍不明时才追问 “Is this part of your task too?”。本地数据库保留原始观察窗口、活动描述及标签来源。候选训练只使用用户明确确认的标签，同一任务至少有三个独立会话时才拟合，并保留独立会话验证。

云端聊天启用时，程序会在后台加载默认声音和参考音频。唤醒确认等常用提示通过本地缓存或固件语音包直接播放。动态聊天仍需合成新句子。2026 年 12 月 10 日的一次实测中，云端生成文本耗时 938 毫秒。独立的 CPU 测试中，预热后的原版 Warm B 合成一段约 2.36 秒的英文用时约 54–56 秒。轻量后端试听没有达到语音清晰度要求，保留原版 Warm B 和 C Bright。`bridge_events.jsonl` 记录文本来源、语音阶段耗时及机器人开始和结束播放事件。

本机测试版使用 `--speech-cuda-packages D:\FocusBuddy\loopy-cuda-cu128\packages`，启动时加载中英文两套声音。原版 FP32 测试的热机整句合成中位数为英文 8.53 秒、中文 21.34 秒。可加 `--qwen-graph-packages D:\FocusBuddy\loopy-qwen-graphs\packages`，用相同 Qwen3-TTS 权重和 C Bright 参考音频加速中文生成。两条已预热的合成句用时 1.00 和 1.75 秒，初始化失败或生成异常会回退原版。英音保留原版 CosyVoice 3 Warm B。设备在收到完整 WAV 后开始播放。

加上 `--fast-english` 可让英文对话使用已试听的本地 Qwen 快版。它使用同一份 Warm B 参考录音，出现生成故障时回退到原版 CosyVoice 3。相同的英文试听句在预热后整句生成分别为快版 1.84 秒、原版 9.39 秒。这是音频生成耗时。

本机 SenseVoice 权重位于 `D:\FocusBuddy\loopy-sensevoice\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`。合成样本中，加入人声检测的热机回放转写中位数为 157 毫秒。旧版另有录音达到板载时限后丢弃的记录，这类丢失发生在转写前。

2026 年 12 月 10 日，新版通过 COM5 校验刷写并重连。实体读回了思考状态，随后播完一条约 27 秒才开口的英文回复，并在无需再次唤醒的情况下接收下一句。三条预热后的中文回复，从估计的用户说完到实体开口约 4.45–4.78 秒。日常语音成功设置难过表情，随后记录到一次输入窗口超时。英文继续使用用户选择的原版 Warm B。

专用唤醒模型位于 `D:\FocusBuddy\loopy-wake-zh-en`，采用 Sherpa-ONNX 双语 Zipformer，40 毫秒一批输入，模型为 160 毫秒版本。两路错开启动并轮换的流可以覆盖静音时自动重置造成的漏检。合成校准中，识别到 20 个正例中的 15 个，14 个负例无误唤醒。三个原先在 1.5 秒静音后漏掉的正例在改变后都检测到，延迟为片段结束后约 216–318 毫秒。三条低声加噪样本仍未触发。 [模型与参数](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) · [静音重置问题](https://github.com/k2-fsa/sherpa-onnx/issues/3990)

启动时可看见 `voice_pack` 和 `voice_language`。当前语音包启用后，自动动作由桥接心跳授权。声光测试和日常提醒可以保持动作关闭。演示非接触挥手时，先取下棒状道具、清空摆动范围，再添加 `--clear-arm`。连接中断时自动动作许可到期。桥接不会改变舵机的标定角度、行程与速度。

### 单次与持续分心测试

`scripts/run_focus_live.py` 同时带 `--sound --test-alerts` 时，每个通过判定的单窗发出 100 ms 高音。达到连续窗口条件时另外发两个低音。测试会尝试从实际有键鼠输入、只见一人的连续画面校准工作位，确认工作位持续空出时用相同的单双音区分单窗和持续离席。记录中的 `reason` 区分工作位空出与任务无关行为，离席不计入分心准确率。两类声音的触发和播放时间写入 `test_sound_events`，当前判断窗口结束太久时跳过提示。

可以在自然测试后用 `scripts/run_focus_learning.py feedback` 圈出实际做同一件事的连续窗口，然后用 `score-alerts --feedback-dir <本次独立标注目录> --output <新报告.json>` 统计两种提示各自的误响、事件召回率和首响相对标注窗口起点的延迟。短于 15 秒的真实分心片段只计入单次检测的召回率分母。无真值分母时指标保留为空。
