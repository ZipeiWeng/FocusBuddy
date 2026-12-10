ARCHIVED STARTER NOTES: Current paths, optional window titles and UTC activity timeline are documented in ../../README.md. The starter details below describe the original version.

FOCUSBUDDY — STARTER KIT / 第一阶段入门
=====================================

GOAL / 今日目标
----------------
Collect a timestamped time series of the currently foreground Windows application
and keyboard/mouse inactivity every 2 seconds. No hardware required.
每2秒记录一次当前前台程序和键鼠无操作时长，并保存在 CSV 文件中；今天不需要连接硬件。

SETUP / 安装（Windows PowerShell 或 VS Code Terminal）
--------------------------------------------------
1. Confirm Python / 确认 Python：
   py --version
   (If py doesn't work, try: python --version)

2. Install dependency / 安装依赖：
   py -m pip install psutil

3. Open this folder and run / 在当前文件夹运行：
   py focusbuddy_pc_logger.py

4. Switch between VS Code, browser and other apps for 1–2 minutes.
   在 VS Code、浏览器等窗口之间切换，运行 1–2 分钟。

5. Stop with Ctrl+C / 按 Ctrl+C 停止。

6. Open data/pc_activity_YYYY-MM-DD.csv in Excel or VS Code.
   在 data 文件夹中查看生成的 CSV 数据。

EXPECTED COLUMNS / 预期字段
---------------------------
timestamp_local      含本地时区的时间戳
timestamp_unix_ms    毫秒 Unix 时间戳（便于与摄像头数据对齐）
source               pc，数据源标记
app_process          前台应用程序名（例如 code.exe、chrome.exe）
idle_seconds         距离最近键盘/鼠标操作过去的秒数

NOTES / 注意事项
-----------------
- App names and idle time do not prove someone is studying or distracted.
  软件名称与无操作时长不能单独证明用户是否专注。
- Browsers are ambiguous. Do not classify browser use as studying or distraction automatically.
  浏览器使用目的不明确，不要自动判断为学习或分心。
- This intentionally does NOT record website URLs, window titles, typed text,
  screen contents, or camera footage.
  不记录网址、窗口标题、键入内容、屏幕截图或视频。
- Only record your own PC, or other users who have explicitly agreed.
  只在自己的设备上采集，若涉及他人应先获得明确同意。
- Sampling every 2 seconds is an initial prototype choice; later evaluate
  whether this interval captures meaningful changes without excessive data.
  每2秒是初始工程选择，后续需要通过实验验证采样频率是否合适。

NEXT MILESTONES / 后续阶段
-------------------------
A. Get the Yahboom camera video visible on PC (verify exact firmware/network mode).
   让亚博摄像头画面在电脑显示（先确认固件与网络模式）。
B. Use Python to detect person present/absent, log results every 1–2 seconds.
   Python 判断画面中有人/无人并记录结果，初步设置每1–2秒。
C. Timestamp-align two data sources and log states (working/away/uncertain).
   两路数据按时间戳对齐，生成状态并保存；不确定状态不要强行判断。
D. Transfer compact JSON over Wi-Fi to robot ESP32, then drive one servo/LED.
   通过 Wi-Fi 向机器人 ESP32 发紧凑 JSON 信息，驱动一个舵机或 LED。
E. Evaluate accuracy, false alarms, network delay and sampling intervals.
   评估识别准确率、误提醒率、网络延迟与采样频率。

OFFICIAL CAMERA DOCUMENTATION / 摄像头官方文档：
https://www.yahboom.net/study/ESP32-Lite
