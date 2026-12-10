# FocusBuddy Browser Sensor — 与 PC 软件活动共用 CSV

一个 `receiver.py` 接收所有浏览器事件，并与 PC logger 直接写入同一个每日文件：

```text
data/PC/activityTimeline/activity_timeline_YYYY-MM-DD.csv
```

每个事件是一行，按实际发生时间排序。统一文件只保留 8 列：`timestamp_utc,source,app_process,activity_title,domain,activity_surface,idle_seconds,event_type`，保留来源。浏览器名称体现在软件进程中，标签页／侧栏标题与 PC 窗口标题共用 `activity_title`。这次只减列，不减少采样或事件行；完整说明见 [项目 README](../../../README.md)。

## 启动与安装

更新 Python 代码后，停止旧 PC logger 和旧 receiver。以后只在一个终端启动：

```powershell
py data_collection/PC/focusbuddy_pc_logger.py
```

该命令在同一进程内同时启动 PC 采样和浏览器接收服务，日志显示在一个终端，按一次 `Ctrl+C` 两者一起停止，原生交互监测也关闭。PC logger 依赖 `psutil`，receiver 使用标准库。健康检查为 `http://127.0.0.1:8766/health`。自定义输出目录只需在这个终端设置一次 `FOCUSBUDDY_ACTIVITY_DATA_DIR`；旧 `FOCUSBUDDY_BROWSER_DATA_DIR` 不再分流输出。`receiver.py` 独立启动和 PC 的 `--pc-only` 仅用于单模块排查，正常采集不需要两个终端。

- Chrome、Edge、Brave、Opera、Vivaldi：在各自扩展管理页加载 `extension/`。
- Firefox：在 `about:debugging#/runtime/this-firefox` 加载 `extension_firefox/manifest.json`。临时附加组件可能在 Firefox 重启后被移除，长期使用需要签名包。
- Safari：`extension_safari_source/` 是供 macOS Safari Web Extension 打包的源码，不能直接在 Windows 安装，尚未实机验证。

升级 Chromium 扩展后，在 `chrome://extensions` 重新加载指向 `extension/` 的 FocusBuddy Browser Sensor，确认版本为 3.2.2。每个浏览器需开启自己的记录模式，推荐选择「仅记录当前网址和标题」。暂停、撤销权限、无痕窗口排除、敏感网站与自定义排除继续生效。即使旧扩展设置为自动正文模式，新 receiver 也不会将正文、H1、描述或网页摘录写入统一文件。

接收器运行时，在普通 Chrome 窗口打开允许记录的网页并保持在前台 15 秒。检查同一网页是否约每 4.8 秒产生一次 `heartbeat` 元数据。Loopy 的浏览器证据有效期为 12 秒，每分钟一次的恢复闹钟无法单独维持连续判断。

浏览器来源优先使用弹窗手动选择，其次通过 Firefox 身份 API、产品标记、Brave API 和 User-Agent Client Hints 自动识别。身份隐藏时保留 `chromium` 或 `other`，不猜成 Chrome；手动选择实际浏览器即可。

## 行与时间

统一行的 `source=browser`，PC 行为 `source=pc`。`app_process` 由浏览器名称对应到 `chrome.exe`、`msedge.exe`、`firefox.exe` 等；未知来源留为 `unknown`，不冒充系统采样确认的前台进程。客户端版本、内部采集器标记和重复时间列不再写进日常 CSV。

浏览器标签页／侧栏页面标题和软件窗口标题都只写入 `activity_title`。这两类事件都完整保留，不要求时间接近才能进文件，也不估算持续时间或自动推断专注程度。

`timestamp_utc` 是唯一保存的时间列。浏览器内部优先使用有效的事件时间，否则回退到接收时间；PC 使用采样时间。文件日期统一为 UTC 发生日期，次日新建文件。迟到的昨天事件会回到昨天的 CSV 按时间插入，保留原精度与同刻记录顺序。

共享存储 `../unified_activity.py` 使用线程和操作系统文件锁；正常顺序事件追加，乱序事件原子排序写入。进程内通过完整事件指纹识别重试，接收时间或客户端版本变化不会产生同一事件的副本；指纹不写入 CSV，URL 不同的同刻事件不因少列而误合并。进程重启后不强行去掉无法确认的重投，以免误删记录。不同时间的 heartbeat 仍为独立观察，已有重复行也保留。HTTP `saved:false` 表示可确认的重复或原有焦点优先规则跳过。

## Firefox AI 标签页与侧栏

普通 ChatGPT、Claude、Gemini 页面保留服务域名和会话标题。统一 CSV 不再保存 URL 或路径，也不保存会话链接或 ID。登录、账户等敏感页面和自定义排除继续优先。Chrome 普通标签页支持不代表 Chrome 内置侧栏已适配。

Windows 原生辅助代码只在确认 Firefox 浏览器结构和允许的服务后读取服务名称、页面标题，不读取编辑框值或扫描聊天正文。会话标题拿不到时回退到服务名称。已识别服务包括 ChatGPT、Claude、Gemini、Copilot、Mistral。

侧栏实际点击、滚动、拖选结束产生 `sidebar_click`、`sidebar_scroll`、`sidebar_drag`，不要求点击输入框。对应统一行 `source=browser, activity_surface=sidebar`，原事件类型与频率保留。不保存鼠标坐标、选中文字、键盘字符或聊天正文。

实际侧栏交互优先于主标签页被动心跳；冲突的 `heartbeat/updated/window_focused/page_focused` 候选被跳过，不会把主网页当成刚操作的侧栏。返回主网页的实际点击、滚动、标签切换或已授权页面内的键盘交互可恢复主页面归属。页面键盘标记只记录发生交互的事实，不读取按键内容。

原生监测只在 Firefox 扩展开启记录、且 90 秒租约有效时运行；暂停、租约到期、接收器退出会停止。仅打开 receiver 不会自动授权或启动侧栏跟踪。缺少结构、权限或平台支持时保留未知，不把侧栏打开等同正在使用。

- `page_focused`：主页面获得焦点。
- `page_unfocused`：主页面失焦且具体区域未知；网站和标题留空。
- `focus_unverified`：只能取得选中标签页元信息；`activity_surface=unknown`，不当成已确认使用。
- `sidebar_activity`：聚焦结构确认的侧栏服务／会话页面元信息。

诊断命令不写 CSV：

```powershell
py data_collection/PC/browser/sidebar_context.py --watch --seconds 30
py data_collection/PC/browser/sidebar_context.py --watch-interactions --seconds 30
```

运行后切到 Firefox，分别测试侧栏焦点或实际点击／滚动。辅助程序使用 Windows 自带 C# 编译器和 UI Automation；不会修改执行策略、注册表或系统安全设置。输入焦点不等于视觉注意力。

## 旧数据与故障排查

旧 `pcActivityDataCollection`、`pcBrowserDataCollection`、`data/PC/browser/` 中的文件保留，新的采集不再写入它们。将旧正式 daily CSV 合并进现在的单一输出：

```powershell
py data_collection/PC/build_activity_timeline.py --dry-run
py data_collection/PC/build_activity_timeline.py
```

重复导入不会新增相同事件，已有实时记录保留。以前生成的时段汇总先原字节备份至 `activityTimeline/backups/`，再改为逐事件记录。更早期的分浏览器旧目录整理工具 `migrate_browser_data.py` 仅供旧格式修复，正常采集不需要运行；不要运行 `browserOld/` 的归档程序。

无记录时检查健康检查、扩展开关、前台窗口、敏感网站排除和浏览器来源。可用「立即采集并检查连接」查看实际结果。终端显示域名、标签页标题、事件和写入状态，`text=0` 表示统一文件仅保存元信息。HTTP 409 表示统一文件表头异常，原件保留；HTTP 500 检查文件是否被 Excel 占用及目录权限。端口 8766 被占用时先停止旧 receiver。

`.gitignore` 排除数据、备份、活动 CSV 和视频。不要强制提交私人记录。自动测试命令见项目 README；测试使用临时合成数据，覆盖 PC 与浏览器共用文件、乱序、UTC 跨日、多进程并发、去重、历史备份和隐私字段。模拟测试不代表所有浏览器版本已实机验收。
