# Loopy

<img align="right" width="224" src="showcase/loopy-preview.gif" alt="Loopy wakes up and waves its cardboard arm.">

**A desk robot that helps you get back to what you meant to do.**

I opened RedNote to look for a typeface. A few swipes later, I was watching a video about chicken wings. Blocking the app would have blocked my design references too. So I built Loopy, a study buddy that asks what I’m working on before it decides when to interrupt.

### Watch Loopy in action · 4 min 39 sec

https://github.com/user-attachments/assets/56f7d2a9-cd77-4d5e-8277-4a8747694eaf

**[Download the 720p MP4](https://raw.githubusercontent.com/ZipeiWeng/FocusBuddy/main/showcase/Loopy.mp4)** · Original dialogue and English captions · No voice-over

<details>
<summary>Photo and local chapter player</summary>

![Loopy at my desk, with two bright blue eyes set into a handmade cardboard case](showcase/loopy.jpg)

To jump between scenes, open `showcase/index.html` in a browser after downloading the repository. Keep the video and player files together in the same folder.

</details>

[A focus session](#a-focus-session) · [System design](#system-design) · [Setup and evidence](#setup-and-evidence)

## A focus session

**Loopy** is the robot on the desk. **FocusBuddy** is the software running on the computer. The two work together so you can set a goal, get a reminder and correct a mistake without opening a dashboard.

| In the film | What happens |
| --- | --- |
| **01:17 · Sit down** | The desk camera picks up my return. Loopy opens its eyes and greets me. I can also say “Loopy” or double-tap the eyes to start a conversation. |
| **01:50 · Set a goal** | I say “Start focus mode.” Loopy asks what I’m working on. For this session, I’m writing a report. Casual prompts pause while I work. |
| **02:09 · Get a nudge** | I open Netflix. Loopy squints silently, then warns me if I stay off task. A stronger “Go to work!” comes with a wave. Returning to the report ends the warning. |
| **02:45 · Correct a mistake** | My code editor looks unrelated, but I need the code for my report. I can say “I am working!” after the warning. Loopy stops and can save the correction for review. |
| **03:17 · Put the phone down** | The same app stays open. Watch what happens when I put the phone down, pick it up again and then move the cursor on my laptop. |
| **03:38 · Take a break** | I end Focus Mode by voice, ask for a timer and confirm the duration. The countdown appears in Loopy’s eyes. One tap silences the alarm. |
| **04:21 · Switch languages** | I switch between Mandarin and English. After each reply, Loopy listens for about ten seconds so I can continue without repeating its name. |

Loopy can also set alarms and reminders for specific events. Outside Focus Mode, the eyes show when it is listening, thinking, speaking or dozing. A sustained absence sends Loopy back to sleep.

Speech recognition runs on the computer. A local wake-word detector starts a conversation. SenseVoice transcribes English and Mandarin locally. Whisper can take over when needed. The dialogue software handles commands such as setting a timer separately from open-ended chat.

## System design

A separate Wi-Fi camera streams video to the **computer**. FocusBuddy combines it with three other sources, estimates what I’m doing and decides whether to interrupt. It sends commands over the local network to the **ESP32-S3 inside Loopy**, which drives the eyes, speaker and arm and reads touch input.

| Input | What it contributes | What it can’t tell us on its own |
| --- | --- | --- |
| [Desktop](data_collection/PC/) | Foreground window, application and recent keyboard or mouse activity | Whether a quiet user is reading or has stopped working |
| [Browser](data_collection/PC/browser/) | Active tab, site and page title matched to the foreground browser | Whether an open tab has the user’s attention |
| [Phone](data_collection/Phone/) | iPhone app transitions and lock state from Shortcuts | Which post the user is reading or whether the phone is still in hand |
| [Camera](data_collection/Camera/live_yolo.py) | Presence, movement and the position of objects relative to reliable wrist landmarks | Why someone picked up an object |

### How Loopy decides when to interrupt

1. **Align the observations.** FocusBuddy compares recent signals across devices. It pairs the active browser tab with the foreground window so one page does not count twice.
2. **Estimate the activity.** YOLO26m finds objects. MediaPipe Pose estimates body landmarks. A reliable wrist position lets the system inspect a smaller region around the hand. If the wrist is hidden, full-frame detection continues and hand use can remain unknown.
3. **Check the task.** The computer compares the activity with the task profile. Reading code might be relevant to a technical report. A page title or an idle mouse alone can leave the decision uncertain.
4. **Respond over time.** Sustained off-task evidence raises the warning level. Working again stops the reminder. A spoken correction provides feedback for later review. A single correction does not retrain the model.

Consider the search for a typeface. In the filmed prototype, apps such as RedNote get a two-minute grace period while computer work is idle. Resuming work on the computer resets that clock. The system still cannot tell exactly when a useful search turns into scrolling. A hidden wrist or a missed app event can also make it miss a pickup.

## Setup and evidence

For the demonstration, I shortened the warning intervals. In this mode, Loopy gives a gentle reminder after five seconds of continuous distraction. Five more seconds trigger a firmer warning. Use the recorded measurements below to assess response time, as the film cuts between camera angles.

- **Run the system** · [Integration guide in Chinese](docs/loopy_integration_zh.md) · [Computer launcher](scripts/start_loopy_system.py) · [Robot firmware](firmware/Loopy_ESP32_v12_3/)
- **Explore the decisions** · [Example task profile](data_fusion/focus_task.example.json) · [Fusion logic](data_fusion/focus_decision.py) · [Voice and robot bridge](data_fusion/loopy_bridge.py)
- **Check the evidence** · [Sensor fusion tests](tests/test_focus_fusion_acceptance.py) · [Voice measurements and test data](docs/evidence/) · [Experiment reports](docs/)

The vision experiments measure object recognition. Assessing distraction requires a separate record of what the user was doing and how it related to their goal.

**Privacy.** You can run wake-word detection and speech recognition locally. Cloud chat and image review are optional. Activity logs can include window titles, browsing context and app names. Keep personal recordings, raw logs, credentials and device settings out of public commits.

## Film credits

Built and filmed by **Zipei Weng** for *Sensing and Internet of Things* at Imperial College London. The video keeps the live dialogue. The sleep sound comes from Loopy’s own sound engine and was mixed in during editing.

Music by [Kevin MacLeod](https://incompetech.com/) · *Monkeys Spinning Monkeys*, *Local Forecast – Elevator* and *Bossa Antigua* · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Excerpts were trimmed, faded, mixed and synchronised to the footage.
