# FocusBuddy and Loopy: Context-Aware Desk-Work Sensing and Feedback

Editable evidence draft, 10 December 2026. DESE71003 Sensing and Internet of Things, Dyson School of Design Engineering, Imperial College London. Submission is due at 16:00 Europe/London. The six numbered sections are the six main-text pages. Cover and references are separate. The author must verify the wording, claims and individual contribution before submission.

Cover fields to complete: student name, CID, accessible supporting code, safe data and presentation links. The presentation is limited to five minutes. Check access from a signed-out or assessor-equivalent account.

## 1. Scenario, requirements and system design

FocusBuddy investigates whether a desk companion can notice a return to an unrelated activity during a self-defined work session without interrupting legitimate reading or a planned break. A phone may be part of work, stillness may be reading, and a visible object may be unused. The student specifies the current task, such as developing a learning-support robot. The system estimates the relationship between observed activity and that task and records when evidence is insufficient. Loopy is the physical interaction endpoint under integration. Its eyes, audio and bounded gestures give the desk companion a way to communicate without requiring another screen.

The prototype uses four heterogeneous time-series sources. An ESP32-S3 camera captures desk activity. Windows reports foreground software and elapsed time since input. A browser extension records page context, and an iPhone Shortcut publishes app events. A host processes the video, places time-stamped observations in local storage and makes task-context decisions. The host can emit an audible reminder. A bridge can send typed cues to Loopy's ESP32 controller, which owns screen animation, sound and actuator state. Visual cloud verification is separately optional.

**Figure 1, system architecture.** From heterogeneous input to a local decision and a desk-side cue. The host audio path is operational. The control link to the robotic actuator is evaluated separately in Section 6.

| Requirement | Observable acceptance measure |
| --- | --- |
| Use several sources without inventing missing signals | Record source freshness for each decision and retain unknown states on conflict or missing evidence. |
| Avoid repeated interruption | One cue per sustained episode. Require three consecutive eligible five-second windows. Work resumption and interruption of evidence reset the streak. |
| Make corrections auditable | Preserve raw records and bind a correction to the current source, object and track. Reject ambiguous associations. |
| Make feedback proportionate and diagnosable | Distinguish the time a rule first requests a cue, transport acknowledgement and observed eye/audio/gesture response. |

The work applies the course's design and characterisation principles to two separate questions [1-4]. First, does optional remote vision add useful recognition evidence at acceptable cost and delay? Second, can heterogeneous signals be aligned well enough to give useful feedback without mistaking sensor silence for user intent? Recognition scores and reminder latency therefore use different reference observations.

## 2. Acquisition, communication and time-series coverage

| Source | Acquisition and transport | Recorded timing and checks |
| --- | --- | --- |
| Camera | 320 x 240 Wi-Fi stream from ESP32-S3. One capture loop shares a frame across YOLO, Pose and motion processing. | UTC host observation time, frame/sample identity, inference completion and capture/processing status. |
| PC | Windows foreground app and idle sampler, configured every two seconds. | UTC sample time and input idle duration. No document bodies or typed keys. |
| Browser | Extension reports page-context events to a local HTTP receiver. Browser and PC share a CSV with distinct source values. | Event/host timestamps where available. Changes and heartbeat produce irregular arrivals. |
| Phone | Shortcut reports open/close or observed current-app events to an authenticated LAN receiver. | Legacy data record host receipt. Missing events and late reports are tracked separately from inactivity. |

The acquisition code retains identifiers and a UTC timestamp with each payload. Live fusion admits data when it is received and does not rewrite completed windows. Event-driven sources keep their semantics. Their interarrival quantiles describe observed arrivals across recordings, which include gaps between runs. Firmware and phone clocks were not synchronised or independently calibrated [E1, E5].

| Source | Rows in selected historical CSVs | UTC dates | Interarrival P50 / P95 (s) | Largest gap (s) |
| --- | ---: | ---: | ---: | ---: |
| PC | 78 | 2 | 2.023 / 2.055 | 83,006.398 |
| Browser | 405 | 2 | 1.442 / 60.676 | 45,427.281 |
| Phone | 1,040 | 4 | 5.080 / 509.972 | 531,486.376 |
| Camera | 3,638 | 1 | 0.253 / 1.138 | 17,269.939 |

The read-only audit of nine historical files found 5,161 valid timezone-aware rows. A predeclared 60-second UTC bin gave one shared PC/Browser bin and no historical Camera bins with another source. In a separately synchronised engineering run, 17 YOLO observations and 13 PC idle samples occupied eight of nine valid shared two-second bins. A later controlled four-source run yielded three of 26 windows with fresh data from every source [E1, E4, E5]. These three experiments distinguish historical coverage, engineering alignment and joint use. Available recordings span several dates with large gaps and do not demonstrate the brief's approximate week of effective collection. A longer run would need scheduled operating periods and a denominator of expected samples for acquisition-based sources [1].

## 3. Visual features, temporal fusion and actuation policy

YOLO26m supplies full-frame classes and boxes before FocusBuddy application filtering [5]. These are standard processed predictions rather than saved video or neural tensors. MediaPipe Pose Heavy estimates 33 landmarks in an image [6]. A dynamic person crop is mapped back to the original image, with full-frame fallback near a boundary or when body coverage is uncertain. Presence, visibility, geometry and temporal checks can reject suspicious wrist locations. The Hand ROI uses only a reliable wrist and retains its source for every box. The full-frame detector remains available when no wrist qualifies. A controlled same-frame YOLO26n/s/m comparison held input and inference settings constant during component selection.

Motion uses the mean absolute difference between successive 160 x 120 grey-scale frames, divided by 255. Reliable joint displacement is normalised to image dimensions and divided by the actual elapsed time. A two-second gap limit stops long interruptions producing misleading velocities. To distinguish motion in the scene from motion of the camera, phase correlation estimates translation in textured background areas outside person boxes [7]. Low response or inadequate background makes this feature unavailable. These features are expressed in intensity fraction or normalised image units per second. They do not measure physical speed.

The local policy fuses evidence in five-second windows. Each source is tested against an age limit; Camera permits up to four seconds, PC five seconds and Browser twelve seconds. Phone receipt-only events remain usable for at most twelve seconds, with stricter treatment of known delays when a device timestamp exists. An eligible phone-use episode requires current visual interaction and fresh app context. Active browser work is matched using the task's domain and title rules rather than the browser process alone. Work, rest/away, possible distraction and insufficient evidence remain distinct outcomes. A contradictory or stale observation can stop an alert sequence. Long keyboard/mouse inactivity, at least 45 seconds in the live profile, uses fresh camera presence to distinguish evidence of absence from activity that remains unobserved [E5, E6].

After three consecutive eligible windows the system requests one reminder for that episode. A return to work or evidence interruption resets the streak. If the local learned classifier has no supported candidate and multiple sources still provide task context, an opt-in asynchronous service can review a bounded set of category flags. This decision service receives no camera frames, titles, URLs, task prose or audio. It records an advisory result against the original window. The separate vision service has its own consent and may receive selected images. Neither service turns an uncertain result into a verified label.

The feedback loop has two different training targets. Explicit activity labels train a local candidate from bounded features, with chronological separation of development and verification sessions. Feedback on whether an actual quiet, ask or alert action helped is used for offline policy evaluation. Silence contributes to coverage only. This implements the observe/action/feedback pattern from Lecture 7 while preserving an independent reminder gate. The local learning workflow passed synthetic tests. No human-held-out gain has yet been established [4, E6].

## 4. Controlled recognition and interaction experiments

The three-arm desk study compared predictions from the same recorded source frames and initial local configuration. A was the frozen local model. B added user correction, memory and eligible candidate training. C added optional cloud vision to the B architecture. The branches retained separate predictions, prompts, replies, samples and model state. Both conversational branches used local Faster Whisper Base on the CPU [8]. Each adopted reply was linked to a current object. A category answer may update recognition memory, while a training sample still requires admissible image, class and box evidence [E2].

Across the three complete recordings, 145 model frames and eight automatic dialogues were logged. Five replies were adopted (three B and two C). Two eligible C samples trained an experimental candidate after the first round. That candidate was loaded only in round two. The last round returned to the initial weights while retaining branch memory. Thirty live visual requests occurred in the complete runs. Including one request in the interrupted run, the use-based estimate was US$0.00926. The estimates do not represent an invoice. B/C differed in memory and in whether a candidate model was loaded, so this compares operational systems and cannot isolate fine-tuning or the incremental effect of cloud vision [E2].

In a second comparison, iPhone/DroidCam supplied a different viewpoint. All branches shared the same local weights, Pose and Hand ROI. Training, memory and dialogue were disabled and only C could call the vision service. A/B form an identical local control for this configuration. This comparison isolates the configuration change on four reviewed frames from one capture, which cannot establish transfer to other environments [E3].

The reviewer saw candidate predictions with branch identity hidden, confirmed the actual scene classes and identified missed classes. For each frame, repeated occurrences of a class count once. True positives are classes present in both prediction and reference, false positives are predicted classes absent from the reference, and false negatives are missed reference classes. Micro precision, recall and F1 aggregate these counts before division. The 101 candidate judgements and 12 complete reviewed frames are different denominators. The reviewer could see labels, near frames were correlated and the study remained task-specific. These are class-presence metrics, with no estimate of box localisation accuracy. Following the lecture discussion of characterisation, report quality, timing and unavailability separately [2, 4].

## 5. Recognition results and a time-aligned fusion case

| Scenario and arm | TP / FP / FN | Micro precision / recall / F1 (%) |
| --- | ---: | ---: |
| Desk, A or B (12 reviewed frames) | 26 / 8 / 30 | 76.47 / 46.43 / 57.78 |
| Desk, C (same 12 frames) | 40 / 10 / 16 | 80.00 / 71.43 / 75.47 |
| Second viewpoint, A or B (4 reviewed frames) | 20 / 7 / 5 | 74.07 / 80.00 / 76.92 |
| Second viewpoint, C (same 4 frames) | 21 / 7 / 4 | 75.00 / 84.00 / 79.25 |

At the desk, C gained 17.69 F1 percentage points and recovered 14 missed frame-class pairs while adding two false positives. Improvements varied across rounds. In the isolated viewpoint comparison C gained 2.32 F1 points and recognised one additional class instance (a drink can). Every arm falsely predicted a cup and missed the camera in all four reviewed frames. C was chosen as the prototype because it helped in both comparisons, with materially different gains. A distinct early local training pilot showed no gain over the frozen baseline (37.50% F1 on two previously seen frames). Another real trial had three cloud timeouts of about 180 s and no usable answer. These failure cases motivated local-first output, bounded review and exact object association [E2-E4, E8].

**Figure 2, replay timeline.** Relationship and consecutive-eligible-window count during the natural browser trial. The time origin is the start of the unrelated phase at 02:46:50.166 UTC. The only flag was generated at the third eligible window, 14.834 seconds after that phase began.

For this trial, Camera, PC and Browser were fresh in all 16 replay windows. A heartbeat supplied current browser evidence without imposing constant clicks. Phone had no fresh events and was excluded. The five full windows in the unrelated phase all matched the expected relationship. The unconfigured and recovery phases produced no reminder. Page actions were logged independently (seven expansions and eight scrolls in the unrelated phase). The expected relation used the assigned browsing phase and the task profile, which tests the full evidence-to-rule path without supporting a claim about private intent. The 14.834 s measurement ends at the offline decision, before any audible or physical cue [E5].

## 6. Hardware integration, limitations and reproducibility

Loopy is the feedback endpoint for the same event that can play a brief local host sound. Its ESP32 firmware maps interaction states to eye expressions and handles audio and calibrated movement. The PC bridge checks firmware identity, reads the current task revision and sends allow-listed context events over authenticated HTTP to a private LAN address. It rejects stale decision windows. The board-side task revision lets the bridge bind a cue to the active task. Credentials are held separately from the report and reproducible examples. The current HTTP link has no transport encryption, so the pilot assumes a trusted local network.

In a live connectivity check, the physical controller answered an authenticated state read and identified itself as Loopy v12.3. It reported the default daily/wake mode and that the eye, speaker and servo interfaces were ready. These flags confirm network reachability and firmware state reporting. They do not measure visible movement, volume or delivery latency. End-to-end verification requires the sensor observation, rule decision and acknowledgement to be joined to the first visible or audible response. The intended reminder gesture is non-contact. Unrestricted conversation and measured actuation latency remain outside the verified results [E10].

An initial three-minute live monitor classified 16 of 35 windows as work related and 19 as insufficient evidence, with no alert. The absence of an eligible episode leaves audible and physical delivery untested in that trial. A separate synthetic v5 suite passed all 369 declared cases across 460 windows, including conflicts, repeated evidence and recovery. This verifies behaviour against specified expectations. Field sensitivity, false-alarm rate and a week of stable overnight operation require independently labelled sessions [E5-E7].

System performance was profiled in a separate short engineering run. Warm shared visual processing took median 681.86 ms and P95 743.31 ms across 16 samples. Median CPU use for the Python process tree was equivalent to about 7.9 cores and summed RSS peaked at 790.63 MiB. All 17 observations fell back to full frame, so this cannot size active hand ROI or multiple users. Multiple cameras and concurrent users would increase host compute and storage, while event-driven cues are small. Bounded request queues and local fallback protect responsiveness during review failures. Capacity and actuator cue latency remain unmeasured [E4].

The prototype stores structured evidence by default and requires separate permission for cloud images and training images. Raw recordings and personal app, web and voice data stay private. Sending allow-listed cues limits the actuator's interface. Release packaging should exclude credentials and verify file hashes, redaction and link permissions. A 395-file local source snapshot passed hash verification and an extracted eight-frame synthetic check. Its access and release version must still be confirmed. It is useful for reproducing the test path, with no claim of model accuracy. From the source root, run `py -3.12 scripts/run_focus_fusion.py demo --ai mock` to exercise the synthetic decision path. Use the archived evidence manifests and command notes to reproduce the measured cases with the same configuration [E9].

The evidence supports a limited desk-work prototype with traceable recognition gains, abstaining local decisions and a reproducible fusion case. It motivates completing one honest live sensor-to-Loopy demonstration before extending the system to longer trials and more environments.

## References and reproducibility evidence

1. Imperial College London. *Sensing and Internet of Things 2026-27: Guide and Coursework Outline*, v1.2, pp. 1-4, November 2026.
2. Imperial College London. *SIOT Lecture 4: Data Analytics*, pp. 24-25, 32, 36, 44-46.
3. Imperial College London. *SIOT Lecture 5: Design IoT*, pp. 15, 23, 31, 34, 36, 46.
4. Imperial College London. *SIOT Lecture 7: Metrics and Characterisation*, pp. 6, 11-17, 23-30, 38.
5. Ultralytics. *Ultralytics YOLO26*. https://docs.ultralytics.com/models/yolo26
6. Google AI Edge. *MediaPipe Pose Landmarker*. https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
7. OpenCV. *Motion Analysis and Object Tracking*. https://docs.opencv.org/4.x/d7/df3/group__imgproc__motion.html
8. SYSTRAN. *Faster Whisper transcription with CTranslate2*. https://github.com/SYSTRAN/faster-whisper

| Evidence ID | Reproduction location | Evidence boundary |
| --- | --- | --- |
| E1 | `docs/focusbuddy_completion_tracker.md` and the linked `coverage_audit_20261209T165203Z_cff8b1e927d1/audit.json` | Observed time-series coverage and assumptions. |
| E2 | Results index, three-round Whisper study, `quick_evaluation_24accab8988b/summary.json` | Same-frame desk study and human references. |
| E3 | Results index, same-weight mobile study, `quick_evaluation_89993f3b68de/summary.json` | Four-frame controlled comparison. |
| E4 | Engineering audit `run_655ba311409d/engineering_audit.json` and unavailable-cloud trial `sol61_max_trial_20261209T144748Z_464445a9/audit.json` | Short resource and alignment profile, remote availability diagnostic. |
| E5 | `docs/focusbuddy_live_fusion_acceptance_2026-12-10.md` | Four-source traces and offline alert case. |
| E6 | `data_fusion/focus_task_relevance.md` and live receipt `focus_live_1671e09dcfaa45ce/run.json` | Configuration, three-minute monitor result and learning workflow. |
| E7 | `tests/focus_fusion_independent_report_zh.md` and `tests/fixtures/focus_acceptance_final_run.json` | Reproducible v5 synthetic acceptance. |
| E8 | `docs/focusbuddy_c_release_2026-12-10.md` | Association, failure modes and rollback. |
| E9 | `docs/focusbuddy_evidence_catalog_2026-12-10.md` | Results index and verification of the local reproduction bundle. |
| E10 | `scripts/run_loopy.py` and `data_fusion/loopy_robot.py` | Host bridge, authenticated transport and status checks. |

**AI-use disclosure.** OpenAI Codex assisted code development, test design, evidence organisation and report editing. Vision API use is a separately identified experimental condition. Whisper is the local transcription component [1, 8].

## 中文交付清单（编辑说明，不属于六页英文主文）

1. 填作者与 CID，并确认阅卷人能访问的代码、脱敏数据和最长五分钟演示链接。作业 PDF 包含独立封面、六页以内正文、参考资料。匿名开一次链接。
2. 用实际控制链路替换第六页待验证段落。记录 ESP32 动作是否肉眼可见、声音是否听到、实际是否连上实体、独立重复次数和断连回退。离线和模拟用各自分母。
3. 取四路共同时间轴与一个真实提醒示例。30 分钟后台结果只有完成并检查后再加入。无法补足约一周的采集时保留缺口。
4. 核对 Git 与演示中的私有信息，发布脱敏材料和可运行的精简示例。作者审阅 AI 声明与个人贡献后重建 PDF。
