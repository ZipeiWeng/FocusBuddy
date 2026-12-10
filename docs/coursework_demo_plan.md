# FocusBuddy coursework demonstration plan

**Current edit.** Use the staged 4:02 local evidence cut and the updated narration, including the slot for the live ESP32 robot insert. The older timed plan below records earlier assumptions and fallback options. [Current cut and recording brief](coursework_demo_assembly.md)

**Evidence update, 10 December 2026.** Use the completed three-round Whisper study for the live-feedback and A/B/C result segments. The dated shot list below still includes fallback narration for the earlier state. [Verified recordings, scores and failure cases](focusbuddy_evidence_catalog_2026-12-10.md)

Working plan dated 9 December 2026. Submission deadline: **10 December 2026, 16:00 Europe/London**. Target edited duration **4 minutes 45 seconds**, leaving 15 seconds below the five-minute limit. This file is a script and shot list, not evidence that the demonstration has been recorded or shared.

Author/CID: **[TO PROVIDE]**. Final video location and accessible submission link: **[TO PROVIDE AND TEST]**. Public code/data links: **[TO PROVIDE AND TEST]**. Use the same final claims and metrics as the report.

## Demonstration principles

- Show the actual software, source frame IDs, status and output. Historical recordings and offline replay must display **RECORDED / OFFLINE**, with their actual date; never present them as a current live test.
- Default to local-only capture and no new cloud image upload. New remote requests, audio upload, raw-media recording and training-image retention need their corresponding explicit choices; previous completed experiments do not authorise unlimited new paid calls.
- Before recording the desktop, hide keys, access URLs, private titles, notifications and unrelated windows. Use prepared non-private sample material for PC/browser interactions. Inspect the final exported video and audio before sharing.
- A failed or unavailable feature is demonstrated honestly. Do not wait on a remote timeout for minutes inside the five-minute video; show the actual log and measured limitation, then local fallback.
- Current evidence includes a real short Camera/PC-idle engineering alignment, failed historical cloud interaction and no proven model improvement. Do not turn basic co-observation into participant-action, causal/task-fusion, week-long or 80% acceptance. Independent Local/User and A/B/C entries are implemented; genuine natural dialogue remains to be validated.

## Timed English script and shot list

The script below is deliberately shorter than the available screen time. Rehearse at a natural pace; pauses are for visible operation and evidence inspection, not speeding up the video.

| Time | Screen / operation | Spoken script |
| --- | --- | --- |
| 0:00–0:20 | Title, author/CID, one clean architecture diagram. No private camera frame required. | “FocusBuddy is a desk-work IoT prototype combining camera, computer, browser and phone observations. My focus is reliable evidence: what the system actually observed, what remains uncertain, and whether cloud vision improves the result enough to justify its cost.” |
| 0:20–1:00 | Show ESP32 camera and actual Single Model preview. Move a phone once; show frame ID/status and wrist/ROI fallback. If using old video, mark it recorded. | “One ESP32 stream supplies the local visual pipeline. YOLO records its original detections. Pose and reliable wrists identify optional hand regions; missing wrists keep full-frame detection available. A visible object, a hand movement and a task judgement are different things. The camera does not directly declare that someone is on or off task.” |
| 1:00–1:50 | Show E6's actual engineering audit and aligned-bin CSV, labelled RECORDED ENGINEERING CHECK, 9 December. Display NO_POSE/full-frame fallback and missing-bin handling. Do not substitute a person-action video; E6 saved no raw media. | “This short real engineering check recorded seventeen successful YOLO observations and thirteen valid PC-idle samples. Eight of nine two-second bins contained both. Every pose result was NO_POSE, so full-frame fallback was used. This verifies basic integration, not hand-ROI accuracy or participant actions. Same-host timestamps do not establish hardware clock synchronisation, and there were too few pairs for correlation.” |
| 1:50–2:35 | Preferred: demonstrate the new B branch with a genuine current target, audible short question, answer, provenance event and admission status. Only do this after a real successful check. Otherwise show pipeline plus clearly labelled synthetic test receipt and describe as pending. | **If verified:** “This is the user-learning branch without cloud vision. I answer about the currently displayed object. The answer is bound to that source and track. A class answer does not verify the box. Eligible, consented samples enter a separate queue; batch candidates require validation before use.” **If not verified:** “The revised user-learning path has synthetic checks, but this recording cannot establish successful live dialogue. I retain that limitation instead of substituting a scripted answer or silently using a historical photograph.” |
| 2:35–3:35 | A/B/C schematic, frozen plan ID/SHA, measured-versus-pending table. Show E6 timing/resource scope and a concise historical timeout row. | “A is frozen local recognition. B adds user feedback and learning. C adds cloud vision. The key comparison is C minus B under matched effort. A 97-class, three-environment protocol is frozen, but its eight-call cloud proposal is not approved or executed. Historical cloud requests timed out, and a tiny training pilot showed no improvement. The short fallback-only run measured about 682 milliseconds median shared processing; it does not predict two-hand ROI performance.” |
| 3:35–4:20 | Class-set metric example using synthetic non-private labels, then real available metrics. Show uncertainty/timeout and privacy toggles. | “Evaluation checks which classes appear in each frame; duplicate objects of one class count once. I report precision, recall and F1 against complete human references, plus time to a useful answer, questions, failures and cost. Training and test sessions stay separate. Uploading images and retaining training pictures are separate permissions, and the original detections and weights remain available for audit and rollback.” |
| 4:20–4:45 | Final measured-vs-pending table, code/safe-data/demo link labels only when real links exist. | “The main contribution is an auditable local sensing and correction architecture, and evidence showing where remote verification failed. The next decision is empirical: retain cloud vision only if it improves quality or reduces user effort enough to justify its measured overhead. Remaining gaps and reproducible commands are documented.” |

Do not read bracketed alternatives aloud. Replace each conditional segment with the evidence actually available at recording time. If new A/B/C results become available, replace the historical paragraph with measured sample counts, protocol and effect sizes; do not simply append more narration beyond five minutes.

## Rehearsal and recording checklist

| Check | Acceptance | Present status / action |
| --- | --- | --- |
| Final identification | Correct author/CID, course and project title | User fields pending |
| Clean recording surface | No keys, access URLs, personal titles, unrelated notification/audio | Inspect immediately before recording |
| Real camera path | One source; current IDs and statuses visible; no competing Camera process | Need current preview check; do not assume historical run is current |
| Two-source integrated case | Common collection interval and concrete joint analysis, with clock/missingness caveats | E6 real engineering alignment complete: 8/9 bins; participant-marked task/conflict cases remain pending |
| User interaction | Real question, actual answer, correct source binding; show admitted or rejected status honestly | New B real dialogue evidence required |
| Results | Same metric and denominator as final report; failed requests retained | E1–E6 actual evidence and E7 frozen plan available; participant A/B/C quality results pending |
| Robustness | Show local continuation/UNKNOWN rather than remote answer invented after failure | Existing timeout report supports historical example |
| Duration and playback | Final export ≤5:00; spoken audio audible; labels readable at normal playback | Target4:45; check exported file, not editor timeline alone |
| Accessibility | Submission links open under intended assessor permissions | User must provide/test links; local file existence is insufficient |
| Consent and minimisation | Only authorised media; local-only default; no accidental private uploads | Inspect final package; keep unnecessary raw recordings private |

## Next participant-marked synchronous collection: operator plan, not executed

The smallest engineering co-recording has now been measured: E6's 17 YOLO/13 PC-idle observations and 8/9 shared bins. It used full-frame fallback throughout, verified no participant actions and does **not** satisfy an approximately week-long study. The next useful test adds a participant-marked sequence, starting with **PC idle + Camera**; no broader PC/browser collection is necessary for this minimum case.

1. **Prepare.** Stop duplicate Camera programs. Keep visible shoulders, elbows and wrists if testing Hand ROI. Use a development environment, a new capture-group ID and actual UTC start/stop markers. The isolated PC sampler records only keyboard/mouse idle, never app/title/URL/content; default cadence and analysis bin are two seconds. Cloud verification and raw-media retention stay off.
2. **Start one explicitly enabled study**, from project root, using the frozen development plan:

   ```powershell
   py -3.12 scripts/run_camera_ai_value_study.py live `
     --plan data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_fb3ea4c9af814f15/plan.json `
     --environment desk_development --capture-group participant_sync_01 `
     --round-seconds 120 --max-wall-seconds 240 --imgsz 320 `
     --collect-pc-idle --execute
   ```

   This is an operator command, **not executed by this documentation task**. Do not provide a cloud-authorisation token: the Luna eight-call/US$0.20 proposal is still unapproved and C remains unavailable. If separately testing B dialogue after the microphone check, add `--local-voice-feedback`; audio upload and training-image retention remain separately controlled. This command starts neither the main PC logger nor the browser receiver.

3. **Collect a two-minute declared sequence:** 0–30 s keyboard/mouse interaction with wrists visible; 30–60 s leave keyboard/mouse idle while moving a visible hand; 60–90 s hold the phone; 90–120 s obscure a wrist. Confirm completed actions afterward; these are scenario labels, not attention labels. Preserve stale-frame or connection failures instead of assuming the timer means every action was captured.
4. **Preserve the actual stop state.** Identify the study's `raw_observations.jsonl` and `synchronised_pc_idle/pc_idle_samples.csv`; preserve hashes, UTC interval, warnings and actual process return code. E6 produced valid completed artifacts but PowerShell stderr redirection raised NativeCommandError/shell1; it is not evidence of a clean exit. Do not suppress the warnings or interpret shell output alone as data loss.
5. **Analyse the explicit session.** Use `scripts/analyse_sensing_alignment.py` with those two paths and actual `--start-utc`/`--end-utc`, ending exclusively. Fixed two-second bins have no forward-fill. Plot availability, basic person/motion evidence and recent input; report conflicts and unknowns. Only sufficient variable pairs permit descriptive correlations; no task judgement, causality or hardware-sync conclusion follows.
6. **Optional Phone.** Only after network/shortcut readiness, run the existing Phone receiver explicitly and send real test events. Never print the access key or full authenticated URL. Use receiver timestamps as receipt evidence and record the device-time uncertainty; do not infer continuous phone use from silence. No USB requirement should be invented by this test plan.

The final report must state the actual duration and actions achieved. It cannot relabel a short engineering or two-minute participant case as a week monitored or final multi-source task-fusion acceptance.

## Engineering evidence retained for the recording

- E6 audit: `data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/captures/run_655ba311409d/engineering_audit.json`.
- Alignment: `data/Camera/comparison_exports/sensing_alignment_20261209T171900Z_8ac09102aaaa/`.
- Shared-processing median/P95: 681.86/743.31 ms across 16 observations, cold first observation excluded. All 17 poses were NO_POSE, with no active hand ROI.
- Python-tree CPU median789.6% uses one-core=100%, approximately7.9 cores; it is not total-machine utilisation. Peak summed RSS790.63MiB may double-count shared pages. This is a short fallback-only scope, not representative two-hand or multi-user capacity.
- Completed artifacts and unchanged warnings coexist with PowerShell NativeCommandError/shell1; do not claim a clean exit. No E6 cloud calls, training, raw images or video were saved. No participant action or recognition accuracy was verified.

## 中文交付提醒

- 本文件没有启动PC、Phone、Browser或Camera采集，也没有录视频、调用API或训练。
- E6已证明短Camera／PCidle工程对齐，不能当有人动作验收；B独立入口已实现但真实问答仍待参加者。若无法完成，演示中直接讲限制，不剪成成功效果。
- 正式97类／3环境计划已冻结；Luna8次／US$0.20只是未批准提案，0调用，不在演示中悄悄启用。CID／分享链接仍待用户提供。
- root根据最新结果替换脚本中的条件段，制作实际5分钟以内视频；用户提供CID、最终分享方式并检查访问权限。
- 截止前留出导出与上传时间。最终只提交经过作者核对的内容；不要把本地占位路径当可访问链接。
