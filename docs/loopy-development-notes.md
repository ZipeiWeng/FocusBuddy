# Loopy · Tests on 10 December 2026

Two commits captured the release and a measurement update. The controller continued recording tests after the second commit. This log distinguishes those tests from what the repository contained at the time.

## What the two commits contained

| Time | Contribution | Evidence |
| --- | --- | --- |
| 15:46:32 | Published the coursework prototype, including collectors, sensor fusion, voice interaction, firmware, tests and documentation. The 571 changed files represent accumulated work since the preceding commit. | [Release diff · 68bdf72](https://github.com/ZipeiWeng/FocusBuddy/commit/68bdf728ae0ac985b83844b51545281c6682c82b) |
| 15:50:29 | Added four measured replies, bringing the published sample to 11. Documented one fallback to the computer and one audio cache hit. Updated the README to clarify test coverage. | [Timing diff · 70d54a1](https://github.com/ZipeiWeng/FocusBuddy/commit/70d54a1216d4c8d35d820fb5aea6ed02b1a14f19) |

## Testing and design decisions

**02:46–02:47 · Testing with natural input.** Repeated button clicks interfered with the activity under test. The second trial used scrolling, expanding content and typing instead. Offline replay flagged one sustained off-task episode at 02:47:05. The first trial had fresh data from all four sensors in 3 of 26 windows. The second trial had no new phone event. These trials tested different parts of the system. [Acceptance notes](https://github.com/ZipeiWeng/FocusBuddy/blob/68bdf728ae0ac985b83844b51545281c6682c82b/docs/focusbuddy_live_fusion_acceptance_2026-12-10.md)

**04:21–04:23 · Checking the physical controller.** A muted board test checked how the firmware handled injected observations. A second check recorded six display states through firmware readback. This establishes what the controller reported. Visual inspection and audible playback require separate evidence. [Evidence archive](https://github.com/ZipeiWeng/FocusBuddy/blob/68bdf728ae0ac985b83844b51545281c6682c82b/docs/evidence/FocusBuddy_Loopy_coursework_evidence_complete_2026-12-10.zip), file `updates/loopy/board_smoke_summary.json`.

**15:42–15:43 · Feedback and warning levels.** The controller recorded a confirmed task relation at 15:42:07. With just one confirmed session, training remained pending. The warning level then changed from 0 to 1 at 15:42:20, to 2 at 15:42:25 and back to 0 at 15:42:28. At 15:43:00 the controller logged an English voice exit and a return to daily mode. State transitions alone cannot establish what the user saw or heard.

## Further tests after the last commit

The [event extract](evidence/loopy-bridge-extract.csv) contains selected records from two local controller runs. The following events occurred after the last commit and before 16:00.

| Time | What the controller recorded |
| --- | --- |
| 15:50:32–15:50:38 | Accepted Mandarin then English input. Focus Mode went from waiting for a task to having one. The demo used five seconds to the first warning and another five to the second. |
| 15:52:06 | Accepted a Mandarin voice exit and synchronised daily mode about 186 ms later. This interval starts after recognition. |
| 15:53:14 and 15:53:40 | Two conversational replies started playback. Both turns subsequently completed. |
| 15:53:49–15:53:54 | Re-entered Focus Mode and registered a task. |
| 15:56:24–15:56:52 | Recorded an activity, queued a follow-up and left task relevance unresolved. |
| 15:59:44–15:59:50 | A third reply started playback and the turn completed. |

Across this interval the controller queued seven clarification prompts and logged four unusable speech events. A queued prompt does not prove the user heard it. These observations support further work on repeated questioning and recognition failures.

### After 16:00

The same run logged another Mandarin voice exit at 16:08:07 and closed at 16:10:59. These events are separate from the earlier results.

## How to read the evidence

The extract uses two anonymous run labels and the original line numbers from each local `bridge_events.jsonl`. Run A covers selected events between 15:42:00 and 15:43:02. Run B covers selected events from 15:50:30 until 16:00, followed by only the final exit, mode sync and closure. It excludes speech content, task text, app history, addresses, images and audio.

The timestamps identify test events. They do not establish when source files were written. The later showcase, edited film and redesigned README are outside this record.
