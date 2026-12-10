# iPhone App 活动：两种状态与原始事件

手机接收器保留原有 HTTP 接口、Access key 验证和四列原始事件 CSV。当前 App 状态只显示两种结果：

| `status` / `app_state` | 显示内容 | `is_using_app` |
| --- | --- | --- |
| `ACTIVE` | 正在使用：具体 App 名称 | `true` |
| `INACTIVE` | 当前没有使用 App | `false` |

这是 **App 级的事件推断**，`status_scope="app"`，不表示手机是否亮屏、是否锁屏或用户是否正在操作。启动时没有事件，也显示 `INACTIVE`，但 `confidence="none"`、`inference_reason="no_events"`，表示尚未记录到具体 App。机器人应结合这些依据和其他传感器决定是否提醒。

## 运行

在旧手机接收器终端按 `Ctrl+C` 停止，再从项目根目录运行：

```powershell
py data_collection/Phone/phone_event_server.py
```

默认启动只显示一句 `FocusBuddy 手机采集已启动（UTC；Ctrl+C 停止）`，随后仅在使用状态或 App 名称变化时打印：

```text
12:34:56 | 正在使用：小红书
12:35:10 | 当前没有使用 App
```

时间沿用 UTC。重复事件、状态依据变化和内部 `pending` 变化不会刷屏，错误仍显示简短单行。需要检查原始请求或详细状态时，再显式开启调试输出：

```powershell
py data_collection/Phone/phone_event_server.py --debug
```

只有 `--debug` 模式才显示详细启动信息、`[received HTTP]` 原始请求以及 `[state]` JSON；正常采集不需要加任何参数。

程序没有状态有效期：同一个 App 使用再久，也不会因时间流逝被清空。默认不设置事件缓冲；每次 HTTP 请求保存成功后立即更新状态，`pending=false`，不需要等待 2 秒。

默认命令等价于显式关闭事件缓冲：

```powershell
py data_collection/Phone/phone_event_server.py --event-buffer-seconds 0
```

兼容参数 `--state-ttl-seconds` 仅接受 `0`，正值会报错；直接使用默认命令即可。`ttl_seconds`、`expires_at` 始终为 `null`。

`--event-buffer-seconds` 接受 `0` 到 `60`。正值仅保留给需要排查旧事件重排序行为的诊断场景；正常使用默认 `0` 即可。

端口仍为 `8765`，已有 `.phone_access_key` 不修改。导入模块或运行 `--help` 不读取或生成密钥；启动日志不打印密钥值。`/health` 可无鉴权查询。

### 独立窗口与整夜观察

需要独立窗口和运行日志时，先按 `Ctrl+C` 停止旧接收器，再在单独的 PowerShell 窗口中，从项目根目录运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File data_collection/Phone/start_phone_monitor.ps1
```

保留默认简洁状态输出，每次运行另存一份唯一命名的 UTF-8 日志到 `data/Phone/runtime_logs/`。运行期间使用 `SetThreadExecutionState` 临时请求防止电脑空闲睡眠，允许显示器熄屏；合盖、手动睡眠和关机不受阻止。关闭窗口或按 `Ctrl+C` 停止采集，临时防睡眠请求也随之结束。

整夜观察时电脑接电、保持手机与电脑在同一 Wi-Fi，并保持接收器窗口运行；手机可以锁屏，锁屏不等于关机。通过 Wi-Fi 上报时不需要 USB 连接。整夜和次日解锁结果仍待实测，不能把短锁屏成功视为整夜已通过。

2026-11-17 的整夜排查中，Windows 系统事件明确记录电脑于 `05:10:53 UTC` 进入 Modern Standby、`11:34:17 UTC` 退出，两次原因为 `Lid`（合盖）；原始事件随后在 `11:34:19 UTC` 集中到达。这次存在电脑合盖造成的接收中断，不能据此确认手机端整夜后台测试通过或失败。程序的空闲保活请求不会阻止用户合盖或手动睡眠，见 [Microsoft 说明](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate)。启动器已把保活请求的持有与释放放到专属线程，日志也明确提示合盖边界；这项可靠性调整仍不改变合盖行为。

## 打开 App 后没有收到记录

1. 先确认 `phone_event_server.py` 已按上面的运行命令启动，并保持该终端运行。USB 诊断脚本只检测能力，不能替代 HTTP 手机接收器；运行 USB 诊断时，原接收器仍需另行保持运行。
2. 在电脑访问 `http://127.0.0.1:8765/health`，再用 iPhone Safari 访问 `http://YOUR_PC_IP:8765/health`。两者均不需要 Access key。优先让手机和电脑回到同一 Wi-Fi，再核对电脑当前 Wi-Fi 的 IPv4 地址。
3. 快捷指令请求地址的主机和端口应与手机能够访问的地址一致。电脑断开 Wi-Fi、切换网络或出现 USB 网络接口后，旧地址可能失效；先恢复网络并核对地址，不要盲目更换 key。
4. 健康检查通过后，实际打开一个 App 验证事件上报；需要逐条确认请求时，按上面的 `--debug` 命令重启。健康检查只证明接口可达，完整采集还需确认实际事件到达并写入 CSV。

本轮排查曾重新启动 HTTP 接收器并恢复原电脑 Wi-Fi 地址，健康检查与真实 App 记录均已通过验证。解锁辅助指令随后通过本地通知、手动 HTTP 回写，以及原关闭自动化触发后的短锁屏／解锁补报测试，见“手机端解锁采集”一节。这些是已完成测试的记录；接收器当前是否在线仍需单独检查 `/health`，运行时需保持其状态窗口打开。

## 关闭自动化：照着添加动作

下面只修改“已关闭”自动化，触发条件仍只勾选“已关闭”；“已打开”自动化保持原样。补充当前 App 名称，是为了保留下拉面板时读到的 App，避免误判为关闭。

**下面按多个 App 共用一套自动化的推荐方式配置：两个分支都用固定的 `app=unknown&event=closed`。** 单个 App 的关闭自动化也可以把 `app` 填为具体被关闭的 App 名称；“获取当前 App”的独立结果放入 `observed_app`，不要把关闭对象和当前观测混为一个字段。

1. 添加“获取当前 App”动作。
2. 添加“如果”动作：点条件的输入，选择上一步“获取当前 App”的结果；条件选择 **有任何值**。
3. 在“如果”和“否则”之间添加“获取名称”。输入选择第 1 步的 App 结果；若界面直接提供 App 变量的属性，选择它的 **名称**。
4. 紧接着添加“URL 编码”，输入选择第 3 步的名称结果。只编码这个名称一次，不要再次编码已经编码过的结果。
5. 仍在有值分支中添加“文本”。把你现有的关闭请求地址完整复制进去，保留原电脑地址、端口和密钥，确认是 `app=unknown&event=closed`。在地址最后输入 `&observed_app=`，然后点“选择变量”，插入第 4 步“URL 编码”的结果。末尾应出现一个彩色变量，不要手动输入“编码后的名称”这几个字。
6. 在“否则”和“结束如果”之间添加另一个“文本”。再次复制完整的关闭请求地址，保留原电脑地址、端口、密钥和 `app=unknown&event=closed`，这次不添加 `observed_app`。
7. 在 **结束如果之后** 添加“URL”动作。点输入区，选择变量 **如果结果**。这会自动使用第 5 步或第 6 步的完整地址。
8. 添加“获取 URL 内容”，输入选择第 7 步“URL”的结果，方法选 **GET**。这一步也必须放在“如果”外面，保证无论有没有读到 App 都会发送。

有值分支的“文本”示例，方括号处要用第 4 步的彩色变量替换：

```text
http://YOUR_PC_IP:8765/event?app=unknown&event=closed&key=YOUR_EXISTING_KEY&observed_app=[URL编码结果]
```

“否则”分支的“文本”示例：

```text
http://YOUR_PC_IP:8765/event?app=unknown&event=closed&key=YOUR_EXISTING_KEY
```

请复制你原来可用的地址和密钥，不要使用示例中的占位文字。不要编码整个 URL；只对 App 名称编码一次，避免重复编码以及把 `&`、`=` 等分隔符一起编码。配置完成后可移除临时“显示通知”和原来重复的发送动作。

验证时用上面的 `--debug` 命令重启接收器，测试下拉／收起面板、返回主屏幕、切换 App，查看 `[received HTTP]` 的 `observed_app`，再看 `[state]`；默认模式只显示使用状态。目前只验证控制中心能读到“小红书”，若真实离开时仍读到旧 App，该信号就不能准确区分两者。

## 在打开和关闭自动化中加入锁定状态

原生“获取设备详细信息”动作可选择 **设备已锁定（Device Is Locked）**。先实测这项原生动作的返回值；第三方 Actions 动作的更新延迟不能直接套用到它，也不能未经实测就认为它立即反映了物理熄屏。

1. 在“已打开”和“已关闭”两条自动化的发送请求之前，都添加“获取设备详细信息”，详情选择 **设备已锁定**。关闭自动化可把它放在前面的“获取当前 App”之前。
2. 打开自动化的原地址末尾追加 `&device_locked=`，点“选择变量”，插入这项“获取设备详细信息”的实际结果。关闭自动化的两个“文本”地址末尾都同样追加参数，输入都选择该动作结果；不要选择 App 名称、`observed_app` 或手动填写固定真假值。
3. 传值可用数字 `1`／`0`，也可把实际布尔结果转成文本 `true`／`false` 或 `是`／`否`。服务还接受 `yes`／`no`；同一请求只传一个 `device_locked`。没有这项观测的旧请求可不带参数，不能把空值当作解锁。
4. 先停止旧接收器，用 `py data_collection/Phone/phone_event_server.py --debug` 重启，实测锁定和解锁时 `[received HTTP]` 是否出现正确的 `device_locked=True`／`False`。默认启动仍只显示原有的简短 App 状态。

地址仍是原有 `/event`，不增加接口。例如下面方括号处要插入“设备已锁定”的实际结果变量：

```text
http://YOUR_PC_IP:8765/event?app=unknown&event=closed&key=YOUR_EXISTING_KEY&device_locked=[设备已锁定结果]
```

`app`、`observed_app`、`device_locked` 是三项独立数据，原有 App 名称编码与空关闭名称兼容规则不变。空值、无法识别的值或重复的 `device_locked` 参数会返回 `400` 和简短具体错误，状态及 CSV 不变。

服务器收到显式 `true` 时，锁定信号优先于同次 App 名称或观测，立即显示 `INACTIVE` 并清除旧的待处理事件；它保持到新的显式 `false` 到来。**打开自动化也需要发送新的锁定结果**，否则解锁后只有 `opened` 而没有 `false`，状态会继续保持锁定。显式 `false` 只解除这个限制，不自动恢复历史 App；同次请求的 App 证据仍按下面规则处理。

单独补充锁定字段不能产生收起面板或解锁后的新请求。后面的解锁辅助指令用于独立重新采样并发送观测；手动 HTTP 回写和原关闭自动化触发后的短锁屏／解锁补报均已在本机验证。锁定字段作为带来源的手机端报告保存，不能等同物理屏幕开关。

## 状态更新规则

以下 App 规则在没有保留的显式锁定信号时适用；锁定优先级见上一节。

1. `opened` 携带具体 App 名称时，立即显示该 App 为 `ACTIVE`。
2. `closed` 请求带具体 `observed_app` 时，将关闭信号和这项观测作为一个整体处理，立即显示观测到的 App 为 `ACTIVE`，`confidence="inferred"`，不在两条 CSV 记录之间短暂显示其他状态。
3. 未知关闭或当前 App 的具名关闭没有具体观测时，立即显示 `INACTIVE,current_app=null`。它表示当前未记录正在使用的 App，不是手机熄屏或无人使用的证明。其他旧 App 的具名关闭不会清除另一个已记录的 App。
4. 默认 `0` 模式严格按接收顺序处理，没有跨请求重排序，也没有隐藏的切换保护等待：新打开之后若收到晚到的未知关闭，状态仍可能被它改为 `INACTIVE`。
5. 每个请求处理后 `pending=false`。两种状态之间不插入等待状态。
6. 显式开启正值诊断缓冲时，新打开优先等旧重排序规则才适用；无法消除歧义时保持已显示的 App，无 App 就保持 `INACTIVE`，并通过 `confidence="none"` 与 `inference_reason` 说明原因。
7. 没有新事件时状态保持。重启从 `INACTIVE` 开始，不把旧 CSV 最后一条当作新的前台观测。
8. 独立 `/observation` 使用匹配的采样凭据时，具体 App 立即显示 `ACTIVE`，显式 `app=unknown` 显示 `INACTIVE`；该请求同时明确报告解锁。旧凭据的观测只保存原始记录，不改变当前状态。

默认模式在请求中直接完成状态更新，不使用 `sleep(2)` 或每事件计时器。后台推进仅用于显式开启的正值诊断缓冲。

## 输入和原始 CSV

原有请求继续可用：

```text
/event?app=WeChat&event=opened&key=YOUR_KEY
/event?app=unknown&event=closed&key=YOUR_KEY
/event?app=WeChat&event=closed&key=YOUR_KEY
/event?app=unknown&event=closed&observed_app=WeChat&key=YOUR_KEY
/event?app=WeChat&event=opened&device_locked=false&key=YOUR_KEY
```

- `opened` 必须有具体名称，不能是 `unknown`。
- `closed` 推荐固定使用 `app=unknown`，也兼容已有的具体 App 名称。为兼容旧快捷指令，明确 `event=closed` 而 `app` 缺失、为空或只有空白时，服务将其规范为 `unknown closed`，正常保存并判断：有具体观测时为 `ACTIVE`，没有时为 `INACTIVE`。
- 可选 `observed_app` 表示手机端实际读到的 App 名称。省略、空白或大小写不敏感的 `unknown` 都表示没有具体观测；`opened` 不接受额外的具体观测名称。
- 可选 `device_locked` 接受 `true/false`、`1/0`、`yes/no`、`是/否`；空值、其他值或重复参数会被拒绝，不能用空值代替 `false`。
- 缺失或非法的 `event`、缺少具体 App 名称的 `opened`，以及其他无效输入或鉴权失败仍会被拒绝，不写入事件 CSV，也不改变状态；服务不会猜测缺失的事件类型。

HTTP 通常会先解码 URL 参数。为兼容多编码了一层的中文 App 名称，若 `app` 或 `observed_app` 在这一步之后仍是 ASCII 编码文本、百分号转义完整合法、严格 UTF-8 解码成功且结果包含非 ASCII 字符，服务最多再解码一次。例如残留的 `%E5%B0%8F%E7%BA%A2%E4%B9%A6` 会规范为“小红书”，用于状态名称匹配并写入新增 CSV 记录；旧文件不改。普通 ASCII 名称、纯 ASCII 的 `%20`／`%25`／`%2F` 以及普通百分号文本保持原样，`key` 和 `event` 不额外解码。

调试模式中的 `[name decoded]` 会显示字段名和解码前后的名称，默认终端不增加输出。编码名未解码时可能被误当作另一个 App 的具名关闭而忽略；保留 `ACTIVE` 本身不代表已识别控制中心。仅修正名称编码不能补出收起面板后缺失的 `opened`，仍需独立传入具体 `observed_app`。

默认错误日志仍是一行，但会指出具体参数类别：事件类型不对、打开事件缺少 App、App 名称无效、观测只能随关闭发送、观测名称无效等，不打印请求 URL 或 Access key。这些提示用于定位后续请求，不能仅凭此前笼统的“无效事件”断定原因。

每个有效请求立即保存接收时间，重复请求也保存。CSV 按 UTC 接收日期每天生成一份，同一天追加：

```text
data/Phone/phoneAppActivityDataCollection/phone_activity_YYYY-MM-DD.csv
received_at_utc,source,app,event
```

具体 `observed_app` 会使同一次关闭请求保存两条同时间记录：原始 `app,event=closed`，以及 `app=观测名称,event=foreground_observed`。第二条是请求明确携带的观测，不是伪造的 `opened`，也不是第二次 HTTP 请求。两条记录在同一次加锁写入中保存，并作为一个复合事件立即更新状态；写入失败时不更新状态。四列表头不变，已有数据不转换、不覆盖、不删除。

每个显式 `device_locked` 还会在同次请求的 App／观测记录之后，追加 `app=unknown,event=device_locked` 或 `device_unlocked` 一行；接收时间戳与其他行相同，`source` 仍是 `iphone_shortcuts`。没有传该参数就不新增锁定行，旧数据不改。

## 独立前台观测接口

新增 `GET /observation`，供手机在解锁后重新读取当前 App，补充不触发 `opened` 的情况。原有 `/event` 地址、鉴权和处理规则保留。新接口已通过单元测试、手机手动 HTTP 回写，以及原关闭自动化触发后的短锁屏／解锁补报测试；超过 600 轮、长期后台和其他边界仍待实测。

必须先鉴权请求 `GET /state`，从其 JSON 读取 `observation_guard`，**随后立即重新采样当前 App 和锁定状态**，再发送：

```text
http://YOUR_PC_IP:8765/observation?app=[本轮名称的URL编码结果]&device_locked=false&observation_guard=[本轮state返回的凭据]&key=YOUR_EXISTING_KEY
```

方括号处是快捷指令的结果变量，不是手动填写的文字。`app`、`device_locked`、`observation_guard` 各须提供且只能出现一次。App 名称须为具体名称，或明确的 `unknown`；空 App／空名称要在手机端改成文本 `unknown`，不能省略参数。只对 App 名称 URL 编码一次；只有重新查询确认解锁时才发送 `device_locked=false`。鉴权沿用原 Access key，可用查询参数 `key` 或 `Authorization: Bearer ...`，请求头优先；非法参数返回 `400`，鉴权失败返回 `403`。

响应是 `{recorded, applied, reason}`：

| 结果 | 响应 | 状态处理 |
| --- | --- | --- |
| 凭据匹配，保存成功 | `recorded=true, applied=true, reason="foreground_observed"` | 应用本轮 App 与解锁观测 |
| 凭据已过时，保存成功 | `recorded=true, applied=false, reason="stale_observation_guard"` | 保留当前状态 |

两种有效请求都会在原有四列 CSV 中追加同时间的两行：`app=本轮App,event=foreground_observed`，以及 `app=unknown,event=device_unlocked`。应用成功时 `source=iphone_shortcuts_observation`；旧凭据时 `source=iphone_shortcuts_observation_ignored`，保留请求以供核对。写入失败时不更新状态。仍按 UTC 接收日期追加原文件，无 TTL、无新增等待窗口，默认事件缓冲仍为 `0`；不生成伪造的 `opened`。

`observation_guard` 由每次服务启动的新随机标识和事件版本组成。每个有效原始 `/event` 请求，包括重复请求、新锁定、新打开，及每个被接受的 `/observation`，都会推进版本；`GET /state` 本身不推进。它用于防止采样期间**服务器已收到**的新事件被旧观测覆盖，不是手机信号的发生时间。手机可能已切换而系统尚未上报，这种情况仍无法完全防住。被拒绝为过时后，下一轮必须重新取凭据并重新采样 App 和锁定状态，不能给旧样本换一张新凭据。

需要截图协助配置时，先遮住真实地址中的 key 和采样凭据；本说明中的地址和凭据均使用占位文字。

## 查询接口和日志

```http
GET /state
Authorization: Bearer YOUR_EXISTING_PHONE_ACCESS_KEY
```

电脑使用 `http://127.0.0.1:8765/state`，ESP32 使用电脑的局域网 IPv4 地址。也兼容 `?key=...`；若有 Authorization 请求头，以它为准。返回 UTF-8 JSON，`Cache-Control: no-store`，不返回密钥。

主要字段示例：

```json
{
  "current_app": "小红书",
  "status": "ACTIVE",
  "app_state": "ACTIVE",
  "state_label": "正在使用：小红书",
  "is_using_app": true,
  "status_scope": "app",
  "confidence": "inferred",
  "source": "iphone_shortcuts",
  "inference_reason": "latest_opened",
  "is_inferred": true,
  "pending": false,
  "buffer_seconds": 0,
  "device_locked": null,
  "lock_state_updated_at": null,
  "lock_state_source": null,
  "lock_state_age_seconds": null,
  "ttl_seconds": null,
  "expires_at": null
}
```

`last_app/last_event/last_updated` 对应最后被状态追踪器处理的事件或已接受观测；旧凭据的观测保存在 CSV 中，不改这些状态字段。`state_updated_at` 对应当前使用的状态依据，`last_known_app` 只作历史参考。`observation_guard` 是供下一次全新采样使用的凭据。查询不增加 CSV 行，也不会产生关闭事件。`GET /state` 始终返回完整 JSON，不受终端是否开启调试影响。

`device_locked` 是最后收到的原生查询布尔结果；`lock_state_updated_at` 为其接收时间，`lock_state_source` 为 `iphone_shortcuts_device_details`，`lock_state_age_seconds` 为距接收的秒数。未报告过时这四项均为 `null`。它们没有有效期，不代表此刻的实时屏幕状态；`screen_state` 仍为 `UNKNOWN`，不从锁定报告推断物理屏幕开关。

默认终端仅在使用状态或 App 名称变化时输出一行中文状态。显式开启 `--debug` 后，`[received HTTP]` 才打印原始请求与额外观测，`[state]` 才按推断结果或依据变化打印 JSON。原始 CSV 仍保存所有有效请求，包括终端没有重复打印的事件。

## 重复、迟到和漏报

推断按整个 `(app,event,observed_app,device_locked)` 识别连续重复，原始 CSV 仍保留每次请求。默认按接收顺序立即更新，没有跨请求重排序；当前输入缺少客户端发生时间或事件 ID，晚到的未知关闭可能覆盖新打开。提高这类关联的准确性需要额外的时间、ID 或新观测，不能凭空补出手机端顺序。关闭漏报、手机断网或关机而没有上报时，最后 App 也可能持续保留。

独立观测使用上节的凭据保护已经到达服务器的事件，不改变原有 `/event` 的接收顺序规则。它也不能补出手机尚未发送或已经丢失的事件。

## 手机端解锁采集：自动短锁屏补报已在本机验证

用户已确认独立原生轮询测试通过：约 15 秒和约 5 分钟锁屏后，直接上划返回原 App，无需打开快捷指令 App、无需新的 `opened`，本地通知能显示正确 App；期间原电脑采集仍正常。该候选无需 USB。

首次手机 HTTP 实测也已通过：手动启动辅助快捷指令后完成锁屏／解锁，用户确认恢复正确。原始 CSV 先有关闭与锁定记录，随后追加 `source=iphone_shortcuts_observation` 的 `foreground_observed`（匹配被测 App）和 `device_unlocked` 两行，中间没有新的 `opened`，本轮没有被忽略的观测。这验证了手机重新采样、HTTP 接收及落盘。

随后用户已配置“原关闭自动化的锁定结果为 1 → 运行 Focus Buddy”，并把辅助指令初值从 `0` 改为 `1`，确认自动触发后的短锁屏／解锁补报成功。测试基线后的 CSV 新增 33 行，其中有两对已接受的独立观测，没有被忽略的观测。**本机已验证这条短锁屏自动链路；超过 600 轮、长期后台、采样期间重新锁定和无 App 兜底仍未完成手机实测，尚不能据此保证长期完整可用。**

当前手机已确认的 38 步动作、条件嵌套及自动化入口已整理为[完整 PNG 长图](docs/focus_buddy_shortcut_full_20261117.png)和[可缩放 SVG](docs/focus_buddy_shortcut_full_20261117.svg)。图中 IP 和 Access key 均使用占位符。下方文字版另外列出变量命名整理与空 App 兜底建议，相关分支仍待手机配置和实测。

下面记录已接入 HTTP 的快捷指令 **Focus Buddy** 的配置。原有循环保留，以下四张卡片位于内层“如果已经过锁屏等于 1”内、**获取当前 App 之前**：

1. “URL”：`http://YOUR_PC_IP:8765/state?key=YOUR_EXISTING_KEY`，电脑地址和 key 沿用原值。
2. “获取 URL 内容”：输入选择第 1 张 URL，方法 **GET**。
3. “获取字典值”：键填写 `observation_guard`，输入选择第 2 张的结果。手机上的卡片正文应显示“在 URL 的内容 中获取 observation_guard 的值”，这张卡片的输出名称是 **字典值**。
4. “设置变量”：名称 **采样凭据**，值选择第 3 张输出的 **字典值**。

这四张都放在原来的“获取当前 App”上面，仍在内层“如果”里面；不要放在循环开始前。不要把凭据写成固定文本。后续完整动作顺序如下，这是卡片摆放示意，不是粘贴执行的程序：

```text
数字 1 → 设置变量“已经过锁屏”    ← 自动接入版；手动锁屏复测时先用 0

重复 600 次
    获取设备详细信息 → 设备已锁定 → 设置变量“本轮锁定”
    如果“本轮锁定”等于 1
        数字 1 → 设置变量“已经过锁屏”
    否则
        如果“已经过锁屏”等于 1
            URL：/state?key=原Key
            获取 URL 内容（GET）
            获取字典值 observation_guard（输出“字典值”）→ 设置变量“采样凭据”
            获取当前 App
            如果“当前 App”有任何值
                从当前 App 获取名称
                如果“名称”有任何值
                    设置变量“观测App”为本轮名称
                否则
                    文本 unknown → 设置变量“观测App”
                结束如果
            否则
                文本 unknown → 设置变量“观测App”
            结束如果
            URL 编码“观测App”一次 → 设置变量“编码App”
            重新获取设备详细信息 → 设备已锁定 → 设置变量“采样后锁定”
            如果“采样后锁定”等于 0
                URL：/observation，携带编码App、采样凭据、device_locked=false 和原Key
                获取 URL 内容（GET）
                获取字典值 applied（输出“字典值”）
                如果本次“字典值”（类型：数字）等于 1
                    （首次验证可临时显示通知：“已同步：［观测App］”）
                    停止此快捷指令
                结束如果
            结束如果
        结束如果
    结束如果
    等待 1 秒
结束重复
```

添加剩余卡片时，注意三个位置：

1. 原“获取当前 App → 获取名称”后，先按上面两个“如果”处理空结果，最终把具体名称或文本 `unknown` 保存为 **观测App**。接着添加“URL 编码”，输入 **观测App**，并把结果保存为 **编码App**。不要编码整个 URL 或重复编码名称。
2. 紧接着再添加一次“获取设备详细信息 → 设备已锁定”，保存为 **采样后锁定**。在它下面新增“如果采样后锁定等于 0”，仅在这个分支内放观测请求。该 URL 完整模板如下，两个方括号须插入对应彩色变量：

   ```text
   http://YOUR_PC_IP:8765/observation?app=[编码App]&device_locked=false&observation_guard=[采样凭据]&key=YOUR_EXISTING_KEY
   ```

3. 观测 URL 后添加“获取 URL 内容”（GET），再添加“获取字典值”，键为 **applied**，输入选这次请求的结果。这张卡片的输出也叫 **字典值**；下面的条件必须选择刚读取 `applied` 的这个结果，不要选前面读取 `observation_guard` 的同名结果。新增“如果”，点击它的结果变量，把类型改为 **数字**，条件设为 **字典值本身等于 1**，再把原来的“停止此快捷指令”移到这里面。原本“获取名称后立即显示通知并停止”的动作应移走；首次验证通知可临时放在停止前。

常见误选是条件显示 **文件大小是 1 MB**：这表示正在比较文件属性，无法判断 `applied`。应点击条件里的变量，改为 **数字**，选择本身的 **字典值** 与 `1` 比较，数字后面不带 MB 等单位。该 UI 误选已按用户截图修正，手动回写及自动触发后的短锁屏回写均已通过。

只有 `applied=true` 才停止。若 `applied=false`，或重新检查发现又锁定，就走到本轮末尾“等待 1 秒”，下一轮从 **重新取得凭据 → 重新读 App → 重新读锁定** 开始；不能保留旧 App 样本、仅更换凭据重发。HTTP `400`／`403` 不是成功回写，应先核对卡片参数或原鉴权配置。每秒等待是查询间隔，不是服务器的事件缓冲或状态有效期。停止动作有些版本叫“停止并输出”。

### 由原锁屏事件自动启动

原有“已打开”和“已关闭”的 `/event` URL 保持不变。本机已按以下方式在 **已关闭自动化**中接入，并通过短锁屏／解锁自动补报测试：

1. 把原来随关闭请求发送的“设备已锁定”结果保存为变量 **原请求锁定**。这是该条原始请求已经使用的结果，不是稍后重新获取的值。
2. 找到原关闭请求最后的“获取 URL 内容”。在它之后、原来所有“如果／否则”都结束的位置，新增“如果 **原请求锁定等于 1**”。
3. 只在这个新分支里添加“运行快捷指令”，选择 **Focus Buddy**，然后“结束如果”。控制中心关闭报告为 `false` 时，不运行辅助指令。

```text
原关闭自动化：采样 App 和原请求锁定 → 原 /event 请求 → 获取 URL 内容
如果“原请求锁定”等于 1
    运行快捷指令“Focus Buddy”
结束如果
```

自动接入版把辅助指令开头的 **数字 0 改为数字 1**：外层原请求已经确认过锁定，辅助指令无需再等待一次锁定。这样即使手机在辅助循环第一轮前已经快速解锁，也会继续采样。手动独立锁屏复测时用 `0`，自动接入时用 `1`。本机已经完成此初值修改和自动运行分支配置，并通过短锁屏补报；快速重锁等其他时序边界仍待手机实测。

### 超过 600 轮的可选实验

`600` 是循环次数，约十分钟加动作和请求开销，不是 App 状态有效期；服务器仍没有 TTL。若要尝试跨过这一轮上限，可在 **结束重复之后**添加“运行快捷指令 → Focus Buddy”，其后不再添加其他动作；成功回写时，前面的停止动作会先结束本次运行。[Apple 的 Repeat 文档](https://support.apple.com/en-ae/guide/shortcuts/apdc11deb2c1/ios)介绍了这种递归调用机制。

这项续跑方式尚未验证十分钟边界、整夜锁屏或系统终止后的行为；系统杀掉快捷指令后也没有已验证的自动重启保障。它属于后续实验，不能承诺无限后台运行。先验证关闭自动化触发时，可以不添加续跑。

## 全自动恢复的 USB 能力验证（实验中）

原有 HTTP 采集和原生辅助指令的自动短锁屏补报已完成本机测试，当前在线状态需另查 `/health`。原生轮询无需 USB；USB 实验仍独立进行能力验证，不能替代手机接收器，也不能把一次成功测试扩展为长期后台保证。

此前实测已确认：iOS 26.6.2 仅依靠原有打开／关闭自动化时，解锁直接返回原 App 不会产生新的 `opened` 请求。上面的原生辅助指令已能另行采样并回写，原关闭自动化触发后的短锁屏补报已在本机验证。USB 实验用于验证 Windows 能否取得锁定和显示元数据，以及是否存在可靠的前台 App 证据。仅有“已解锁”或“屏幕亮起”，不足以自动恢复 `last_known_app`。

验证使用可传数据的 USB 线和手机上已有的“信任这台电脑”配对。用户已手动开启 Developer Mode 并解锁，当前实测为 `developer_mode=true`；设置说明可参考 [Apple 官方文档](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device)。后续接口仍可能需要匹配的 DeveloperDiskImage（DDI），具体需求由能力检测确认。先只读元数据，不截屏、不发送触摸或按键输入。

项目目录较长，原工作区环境 `.venv_phone_probe` 的安装遇到 Windows 路径长度限制。诊断环境改用短路径 `$env:TEMP\FocusBuddyPhoneProbe`，工具固定为 `pymobiledevice3==11.52.1`。下面的 PowerShell 命令只创建独立 Python 环境并安装诊断工具，无需修改系统设置：

```powershell
py -m venv (Join-Path $env:TEMP 'FocusBuddyPhoneProbe')
$probePython = Join-Path $env:TEMP 'FocusBuddyPhoneProbe\Scripts\python.exe'
& $probePython -m pip install 'pymobiledevice3==11.52.1'
```

工具现已安装成功。初次枚举遇到的 `ConnectionFailedToUsbmuxdError` 已排除：当前已识别 iOS 26.6.2 设备，USB 枚举、现有信任验证、RSD 隧道、DVT 连接及进程列表查询均成功。CoreDevice 锁定和显示元数据查询返回 `InvalidServiceError`；另一次只读镜像列表查询显示当前挂载镜像数为 `0`，未执行挂载。缺少可用 DDI 等条件时，尚不能据此断言该系统不支持这些能力。

当前候选未通过前台活动验证：此次进程列表含 442 个进程，仅 2 个提供 `foregroundRunning` 字段，唯一为真的候选是 `AccessibilityUIServer`，无法据此识别用户正在使用的 App。用户已完成 60 秒受控测试：“被测 App → 下拉控制中心 → 收起 → 锁屏 → 解锁回原 App → 主屏幕”。App 状态通知共 25 条，其中 19 条为初始快照；被测 App 只在初始快照中出现 Running，此后的变化仅涉及系统进程，未随上述操作提供可区分的前台变化。

该通道的字段只有 `appName`、`execName`、`mach_absolute_time`、`pid`、`state_description`，未提供前台数值或标识。因此不能把 Running 直接映射为 `ACTIVE`。后续继续查找可靠的前台元数据接口；当前未挂载 DDI、未集成主采集服务，也未改变现有状态机。

后续只读 AX 能力与元数据结构检测中，能力查询成功，`deviceRunningApplications` 返回空 `NSMutableArray`，`deviceCurrentState` 返回整数 `0`，`deviceInspectorSupportedEventTypes` 返回整数 `2`。目前尚无经验证的枚举含义，不能把这些数值解释为锁屏或“未使用 App”，空列表也不足以证明当前没有前台 App。该结果仍未提供可靠的前台识别或解锁恢复依据。未开启辅助功能元素监测、读取元素文字或执行页面操作。

已新增独立诊断脚本 `data_collection/Phone/diagnostics/usb_capability_probe.py`。在项目根目录可重复运行默认探测，只枚举 USB 并使用现有信任读取产品元数据：

```powershell
$probePython = Join-Path $env:TEMP 'FocusBuddyPhoneProbe\Scripts\python.exe'
& $probePython -B 'data_collection/Phone/diagnostics/usb_capability_probe.py'
```

以下深度参数仍属实验，连接与进程查询已成功，但当前通知通道尚未通过前台和锁屏状态的识别验证。`--developer` 通过 RSD 连接查询 CoreDevice 与 DVT；再加 `--watch-seconds 30` 可只读订阅 App 状态通知。观察模式提供安全就绪提示、UTC 观察时段，以及字段名称与类型等结构元数据，供受控测试核对：

```powershell
& $probePython -B 'data_collection/Phone/diagnostics/usb_capability_probe.py' --developer
& $probePython -B 'data_collection/Phone/diagnostics/usb_capability_probe.py' --developer --watch-seconds 30
```

默认报告写入 `data/Phone/usb_probe/usb_capabilities_<time>_<id>.json`，该目录已验证被 `.gitignore` 排除。某项能力或传输尚不可用时，脚本可能退出为 `1`，这是检测结果，应结合报告查看具体步骤。脚本不主动配对、不改设置、不截屏、不发送输入，也不写入正式采集 CSV；不读取或修改 `.phone_access_key`，不上传配对记录，不自动 commit 或 push。本轮完整 `test_phone*.py` 共 167 项测试通过，其中包括探测器的 11 项测试。

**实验尚未完成，当前采集器没有接入 USB。** 不能把这条路线当作已可用的自动恢复方案。

## 测试

```powershell
py -B -W error -m unittest discover -s tests -p "test_phone*.py" -v
```

测试使用假密钥、临时 CSV、随机本机端口和可控时钟，验证两种展示状态、默认立即更新、复合观测、独立前台观测、凭据过时保护、接收顺序、可选诊断缓冲、重复、歧义、长期保持、鉴权、历史字节不变及 UTC 跨日。本轮共 167 项通过。不会读取真实密钥或手机记录。`.phone_access_key` 和私人数据继续由 `.gitignore` 排除；不自动 commit 或 push。
