# FocusBuddy and Loopy demonstration cut

The 4:02 local rough cut uses the existing camera recordings and scored test receipts. Its longest remaining insert is the live robot demonstration. Record that insert once the device responds to a real FocusBuddy event, keep the hardware audio, and add the narrator track below. The local cut contains private workspace footage and is silent. Review all frames and content before making an assessor copy. [Local rough cut](../data/Fusion/coursework_video_20261210/FocusBuddy_evidence_cut_local.mp4) · [Edit points and source hashes](../data/Fusion/coursework_video_20261210/cut_receipt.json)

The local 4:02 fallback replaces the editing slot with five labeled cards from the hash-verified upload and the real ESP32's muted state readback. The intro and outro are preserved. A full decode verified all 7,260 H.264 frames and a silent AAC track. For the filmed take, use the original rough cut in the assembly command below. [Telemetry fallback](../data/Fusion/coursework_video_20261210/FocusBuddy_demonstration_telemetry_fallback.mp4) · [Telemetry source receipt](../data/Fusion/coursework_video_20261210/telemetry_insert_receipt.json)

## Edit and narration

| Time | Picture | English narrator text |
| --- | --- | --- |
| 00:00–00:14 | Project title | “FocusBuddy combines four kinds of desk activity evidence. Loopy is the physical interface. The aim is to interrupt only when the available evidence makes an intervention worthwhile.” |
| 00:14–00:38 | Data and decision path | “One ESP32 camera stream supplies the vision pipeline. PC activity, browser metadata and iPhone app events give it context. The system aligns fresh evidence in five-second windows and can leave a window unknown when the signals are weak or conflicting.” |
| 00:38–00:56 | Recorded round 1, source 00:05–00:23 | “This is an extract from the recorded desk study. The original camera capture and model overlays stay linked. A reliable wrist supports a local hand region. When the wrist is missing, the whole-frame view is still available.” |
| 00:56–01:14 | Four-source receipt | “The first integration check had all four sources fresh in three of 26 replay windows. Asking the participant to click repeatedly changed the work flow. The follow-up therefore used natural scrolling and item expansion as independent action markers.” |
| 01:14–01:42 | Recorded browser-phase replay | “The follow-up produced one alert flag, 14.834 seconds after the unrelated page opened. That is an offline policy timestamp. The other phases remained quiet. The second run supplied no new phone events, so the evidence for all four inputs comes from the first run.” |
| 01:42–02:18 | **Replace with live hardware shot and real speaker sound** | Briefly state the task at the start. Keep the natural room audio around Loopy’s response. Only name actions actually visible and events that appear in the run log. |
| 02:18–02:38 | Recorded round 3, source 00:11–00:31 | “A question refers to the object shown in the box. Earlier questions could lose that target before audio playback. In the revised version the target is bound first, while the camera remains live. A confirmed category still needs a usable box before it becomes training data.” |
| 02:38–03:03 | Main F1 scores and phone-camera check | “Across twelve reviewed frames from three rounds, the class-set F1 was 57.78 percent for local recognition and 75.47 percent for the cloud-plus-feedback branch. A four-frame phone-camera check showed a smaller gap. These scores measure recognition on these particular scenes.” |
| 03:03–03:25 | Feedback and iteration receipt | “Five of eight automatic conversations yielded an adopted answer. Object recognition, successful dialogue and safe model adoption needed distinct checks. A revision could solve one failure mode while leaving another unresolved.” |
| 03:25–03:47 | Privacy and reproduction | “Every decision has a timestamp and recorded reasons. The task profile and reviewed labels permit an independent replay. Raw media retention and cloud calls are opt-in, and the shared evidence set should contain anonymised records.” |
| 03:47–04:02 | Conclusion | “The next evaluation is end-to-end: how often Loopy wrongly interrupts, how quickly useful feedback arrives and how those quantities change across independent tasks and rooms.” |

## Record the hardware insert in one take

1. Use a fresh task and a clean local browser test page. Keep the actual robot, eyes and loudspeaker in the shot. Avoid credentials, desktop notifications, personal browser tabs and private titles.
2. Begin with an identifiable timestamp or event ID. Capture the task declaration, short work interval, unrelated interaction and alert in sequence. Keep the physical movement within the clear bench area.
3. Show the event ID, device response and the visible or audible physical result. A device response only verifies delivery to firmware. The uncut clip supplies evidence of movement and sound.
4. Use original room audio for the insert. For a rehearsed or manually triggered bench check, label the action accordingly. For an offline trigger, label it as a replay-driven device test.
5. Replace the reserved slot, add a short voiceover and export in a playable format. If the insert exceeds 36 seconds, shorten the case-introduction or summary slides to stay below five minutes. Inspect the exported picture and sound before checking the link with assessor-like permissions.

## Assemble the final picture and sound on Windows

Save the hardware recording as `robot_live.mp4` in the private edit directory. The local assembler inserts it with its audio track, renders H.264/AAC and checks the five-minute limit against the actual clip duration. The following command uses the rough cut already staged above.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File scripts/assemble_coursework_video.ps1 `
  -RobotClip data/Fusion/coursework_video_20261210/robot_live.mp4 `
  -Output data/Fusion/coursework_video_20261210/FocusBuddy_demonstration.mp4
```

Add `-NarrationBefore <opening.wav>` and `-NarrationAfter <closing.wav>` to position narration around the hardware audio. Record the spoken text before the hardware shot as one file and everything after it as a second file. The assembler checks their lengths against the surrounding footage. `RemoteSigned` applies to this PowerShell process. The local rough cut and the source recordings remain intact.

## Rebuild the rough cut

```powershell
py -3.12 -X utf8 -B scripts/build_coursework_demo_cut.py `
  --output-directory data/Fusion/coursework_video_20261210/rebuild
```

The command uses local OpenCV, NumPy and Pillow. It checks every output frame and records the exact clip in and out points, source file hashes and missing hardware/audio status. Source recordings remain intact. [Evidence catalogue](focusbuddy_evidence_catalog_2026-12-10.md) · [Browser-phase acceptance](focusbuddy_live_fusion_acceptance_2026-12-10.md)
