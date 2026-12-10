# iPhone / DroidCam 摄像头接入

先在 iPhone 和电脑的 DroidCam Client 建立连接，确认客户端可以预览。手机和电脑需保持网络连接，DroidCam 也需持续提供画面。

FocusBuddy 可以读取电脑上的 DroidCam 虚拟摄像头。本机 2026-12-09 已实测 Media Foundation 编号 1 可读取 iPhone 真实画面：

```powershell
py -3.12 scripts/start_camera_live.py --camera-url msmf:1 --ai-verification off
```

设备号由 Windows 实际枚举顺序决定，**其他电脑或设备变化后不能假定一定是 1**。`camera:0`、`camera:1` 等也表示本地设备，且接受纯数字，例如 `--camera-url 1`；这些写法在 Windows 使用 DirectShow，其他平台使用 OpenCV 的整数设备入口。默认 ESP32 地址仍为 `http://192.168.1.190:81/stream`。

部分 DroidCam 安装只出现在 Windows Media Foundation 设备列表中。此时使用显式 `msmf:` 入口：

```powershell
py -3.12 scripts/start_camera_live.py --camera-url msmf:1 --ai-verification off
```

本机的只读设备枚举将 `DroidCam Video` 列为 Media Foundation 设备号 1；这不保证其他电脑或以后重连仍为 1。DirectShow 和 Media Foundation 的设备序号可能不同，应使用对应后端实际枚举得到的号。

只检查命令参数、不开摄像头：

```powershell
py -3.12 scripts/start_camera_live.py --camera-url msmf:1 --ai-verification off --prepare-only
```

本地设备号错误或被其他程序独占时，可能打不开画面。确认 DroidCam 虚拟摄像头已安装并启用，再选择实际设备号；无需把手机的 Wi-Fi IP 当作设备号。

如果 DroidCam Client 有真实预览、其他程序却只读到绿屏，这是虚拟摄像头输出仍未正常工作的情况，不能把读帧成功等同于真实画面连接成功。[DroidCam 官方说明](https://droidcam.app/windows/)建议先通过 `File → Exit` 完全退出客户端再重新打开；如果仍是绿屏，可能需要重启电脑让虚拟摄像头输出同步。重启电脑由用户自行决定，采集程序不自动重启系统。

如果手机软件另外提供可被 OpenCV 读取的 HTTP/MJPEG 地址，可将完整地址传给同一参数。**DroidCam Client 能预览，并不能证明某个 HTTP `/video` 地址存在**；需要单独验证真实流地址，不要只填 IP。

上面的正常启动命令使用本地 YOLO + Pose + Hand ROI；AI API 关闭，不默认保存视频或截图，结构化观测沿用 `data/Camera/cameraActivityDataCollection/`。现有本地模型对比及获明确授权的 AI 对比入口共用摄像头打开函数，可使用同样的设备写法。切换画面来源不改变其 API 授权、预算或模型参数。

## 对照实验的中文动作提示

`scripts/start_camera_learning_comparison.py` 现在默认使用中文动作提示，也可以显式传入 `--prompt-language zh`；`--prompt-language en` 保留英文。直接使用 `verification_trial_live` 模块时默认仍为英文，需显式加中文参数。语言设置不更改视觉模型、AI 提示词、采样窗口或费用上限。

每组 30 秒，底部按阶段显示“准备动作 → 保持动作 → 本组已采集，可以放松”，附倒计时。四组动作分别为正常操作电脑、单手拿水瓶或相机、双手拿另一件不同物品、放下物品后短暂遮挡一只手腕。拍摄手机保持固定，不要求把正在拍摄的同一部手机拿起来。

中文使用现有 Windows 字体绘制，自动换行；没有可用中文字体时明确显示字体不可用，不用问号冒充中文。实验结束后的等待阶段也有中文说明。上一轮动作未按要求完成时，原录像和 API 结果继续保留，并单独保存参与者反馈，不能擅自记成动作协议完整通过。

只检查配置，不开相机、不调用 API：

```powershell
py -3.12 scripts/start_camera_learning_comparison.py --allow-cloud-vision --camera-url msmf:1 --prompt-language zh --cost-cap-usd 1 --prepare-only
```

去掉 `--prepare-only` 会启动真实云端对照、保存本地测试媒体，并最多发送四张完整画面。每一轮必须在已授权的请求数和费用范围内，失败或重录不会自动追加付费请求。

2026-12-09 的 55 项相关模拟回归测试全部通过。真实接入测试先发现虚拟摄像头绿屏；重开 DroidCam 后恢复正常，通过 FocusBuddy 的 `_open_capture` 在 2 秒内读取 58 帧 640×480 图像，并在内存检查到真实手机画面。随后运行了限 3 帧的 YOLO26m + Pose Heavy + Hand ROI 正式单模型流程，正常结束。测试使用 `ephemeral`，未保存图片、视频或行为历史，API 关闭。场景当时无人，未验证可见人体关键点定位、手持物体识别或新环境准确率。
