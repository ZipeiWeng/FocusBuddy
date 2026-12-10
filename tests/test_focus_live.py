"""Live scheduler acceptance with local synthetic events, without devices."""
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_fusion.focus_decision import UNKNOWN, UNRELATED, WORK, FusionConfig, TaskProfile
from data_fusion.focus_evidence import Evidence, _verification_sample, read_timeline
from data_fusion.focus_live import EvidencePoller, LiveFocus


START = datetime(2026, 12, 10, 23, 59, 50, tzinfo=timezone.utc)
TIMELINE_FIELDS = ("timestamp_utc", "source", "app_process", "activity_title", "domain",
                   "activity_surface", "idle_seconds", "event_type")
PROFILE = TaskProfile.from_dict({
    "task_id": "report", "work_browser": [{"domain": "work.example"}],
    "unrelated_browser": [{"domain": "leisure.example"}],
})


def at(seconds):
    return START + timedelta(seconds=seconds)


def browsing(seconds, *, work=False):
    stamp = at(seconds)
    process = "chrome.exe"
    return [
        Evidence(f"pc-{seconds}", "pc", stamp, stamp, "pc_sample",
                 {"status": "ok", "process": process, "surface": "browser_window", "idle_seconds": 0.}),
        Evidence(f"browser-{seconds}", "browser", stamp, stamp, "browser_event",
                 {"status": "ok", "process": process, "surface": "main_tab", "title": "Page",
                  "domain": "work.example" if work else "leisure.example"}),
    ]


class LiveSchedulerTests(unittest.TestCase):
    def test_incremental_windows_match_full_replay_through_rollover_and_interruptions(self):
        options = dict(start_utc=START, include_review_context=True, include_workstation=True)
        full = LiveFocus(PROFILE, **options)
        live = LiveFocus(PROFILE, **options, incremental=True)
        daily_rows = []
        for end in range(5, 201, 5):
            if end != 115:
                daily_rows.extend(browsing(end - 1, work=end in (105, 150)))
            if end == 75:
                # Same timestamp, competing tab metadata.
                browser = browsing(end - 1, work=True)[1]
                daily_rows.append(Evidence("other-tab", "browser", browser.observed_at,
                                           browser.available_at, browser.kind, browser.values))
            if end == 120:
                # Very late duplicated export cannot change an already closed window.
                daily_rows.extend(browsing(15, work=True))
            stamp = at(end - 1)
            camera = Evidence(f"camera-{end}", "camera", stamp, stamp, "camera_sample",
                              {"status": "ok", "present": True, "person_boxes": ((.2, .1, .8, .9),)})
            for monitor in (full, live):
                monitor.ingest([*daily_rows, camera], received_utc=at(end - .5))
            if end % 20:
                self.assertEqual(live.advance(at(end)), full.advance(at(end)))
        self.assertEqual(live.advance(at(205)), full.advance(at(205)))
        self.assertLessEqual(len(live._originals), 3)
        self.assertEqual(live._evidence, [])

    def test_incremental_carries_unconsumed_receipts_and_no_seven_day_session_expiry(self):
        live = LiveFocus(PROFILE, start_utc=START, config=FusionConfig(window_seconds=60), incremental=True)
        live.ingest(browsing(59), received_utc=at(60))
        self.assertEqual(live.advance(at(60))[0]["source_health"]["pc"]["status"], "missing")
        live.ingest(browsing(59), received_utc=at(61))
        self.assertEqual(live.advance(at(120))[0]["source_health"]["pc"]["status"], "stale")
        for day in range(1, 9):
            end = day * 86400
            live.ingest(browsing(end - 1), received_utc=at(end - .5))
            rows = live.advance(at(end))
            self.assertEqual(rows[-1]["relation"], UNRELATED)
            self.assertEqual(len(rows), 1440 if day > 1 else 1438)

    def setUp(self):
        self.scheduler = LiveFocus(PROFILE, start_utc=START)

    def window(self, ending, *, work=False):
        values = browsing(ending - 1, work=work)
        self.scheduler.ingest(values, received_utc=at(ending - .5))
        return self.scheduler.advance(at(ending))[0]

    def test_one_alert_per_streak_and_work_resets_it(self):
        windows = [self.window(end, work=(end == 25)) for end in range(5, 41, 5)]
        self.assertEqual([row["relation"] for row in windows], [UNRELATED] * 4 + [WORK] + [UNRELATED] * 3)
        self.assertEqual([row["alert"] for row in windows], [False, False, True, False, False, False, False, True])
        self.assertEqual(self.scheduler.advance(at(40.99)), [])

    def test_closed_windows_stay_closed_after_delayed_evidence_and_clock_regression(self):
        rows = self.scheduler.advance(at(15))
        self.assertEqual([row["relation"] for row in rows], [UNKNOWN] * 3)
        self.scheduler.ingest(browsing(14), received_utc=at(9))
        self.assertEqual(self.scheduler.advance(at(15)), [])
        self.assertEqual(self.scheduler.advance(at(20))[0]["relation"], UNKNOWN)
        self.assertFalse(self.window(25)["alert"])

    def test_ingestion_preserves_identity_and_first_local_receipt(self):
        recorded = browsing(4, work=True)
        self.scheduler.ingest(recorded, received_utc=at(4.5))
        self.scheduler.ingest(recorded, received_utc=at(4.75))
        [row] = self.scheduler.advance(at(5))
        available = {entry["evidence_id"]: datetime.fromisoformat(entry["available_utc"]) for entry in row["evidence"]}
        self.assertEqual(available, {"pc-4": at(4.5), "browser-4": at(4.5)})

    def test_sensor_gap_stops_streak_without_repeating_alert(self):
        self.assertFalse(self.window(5)["alert"])
        self.assertFalse(self.window(10)["alert"])
        [gap] = self.scheduler.advance(at(15))
        self.assertEqual(gap["relation"], UNKNOWN)
        self.assertEqual([self.window(end)["alert"] for end in (20, 25, 30)], [False, False, True])


class SnapshotIntakeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def timeline(self, path, second):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(TIMELINE_FIELDS)
            writer.writerow([at(second).isoformat(), "pc", "chrome.exe", "", "", "browser_window", 0, "sample"])

    def camera_rows(self, second):
        identity = {"session_id": "s", "sample_id": f"sample-{second}", "frame_id": second,
                    "timestamp_utc": at(second).isoformat()}
        raw = {**identity, "source_frame_sha256": "a" * 64}
        predictions = {**raw, "contract": "local_then_ai_current_frame_v1", "operational_policy": "local_then_ai",
                       "effective_predictions": [{"accepted": True, "class_name": "person", "source": "local"}]}
        verification = {**identity, "status": "OK", "event_type": "observation",
                        "evidence_json": json.dumps({**raw, "current_predictions": predictions})}
        observation = {**identity, "camera_status": "CONNECTED", "yolo_inference_status": "OK",
                       "yolo_model_name": "local-test", "pose_status": "OK"}
        return verification, observation

    def write_camera(self, path, row, *, append=False, header_only=False):
        with path.open("a" if append else "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if not append:
                writer.writeheader()
            if not header_only:
                writer.writerow(row)

    def test_read_retries_while_snapshot_is_changing(self):
        source = self.root / "timeline.csv"
        self.timeline(source, 1)
        poller = EvidencePoller(timeline=[source])

        def concurrent_read(path):
            values = list(read_timeline(path))
            with path.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            return values

        with patch("data_fusion.focus_live.read_timeline", side_effect=concurrent_read):
            self.assertEqual(poller.read(at(2)), [])
        self.assertEqual(poller.source_errors, {"timeline": "snapshot_changed"})
        self.assertEqual(len(poller.read(at(2))), 1)
        self.assertEqual(poller.source_errors, {})
        self.assertEqual(poller.read(at(2)), [])

    def test_utc_date_rollover_resolves_both_daily_files(self):
        previous = self.root / "activity_timeline_2026-12-10.csv"
        current = self.root / "activity_timeline_2026-12-11.csv"
        self.timeline(previous, 8)
        self.timeline(current, 12)
        poller = EvidencePoller(timeline=[self.root])
        self.assertEqual([value.observed_at for value in poller.read(at(13))], [at(8), at(12)])

    def test_malformed_growing_source_does_not_block_other_sources(self):
        source = self.root / "timeline.csv"
        self.timeline(source, 2)
        phone = self.root / "phone.csv"
        phone.write_text('received_at_utc,source,app,event\n"2026', encoding="utf-8")
        poller = EvidencePoller(timeline=[source], phone=[phone])
        self.assertEqual(Counter(item.source for item in poller.read(at(3))), {"pc": 1})
        self.assertEqual(poller.source_errors, {"phone": "snapshot_unavailable"})

    def test_camera_waits_for_successful_partner_but_retains_real_disconnect(self):
        path = self.root / "camera_verification_v1.csv"
        observed = self.root / "camera_observations_v4.csv"
        identity = {"session_id": "s", "sample_id": "one", "frame_id": 1, "timestamp_utc": at(1).isoformat()}
        raw = {**identity, "source_frame_sha256": "a" * 64}
        predictions = {**raw, "contract": "local_then_ai_current_frame_v1", "operational_policy": "local_then_ai",
                       "effective_predictions": [{"accepted": True, "class_name": "person", "source": "local"}]}
        verification_row = {**identity, "status": "OK", "event_type": "observation",
                            "evidence_json": json.dumps({**raw, "current_predictions": predictions})}
        observation_row = {**identity, "camera_status": "CONNECTED", "yolo_inference_status": "OK",
                           "yolo_model_name": "local-test", "pose_status": "OK"}

        def write(path, sample, values):
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sample.keys())
                writer.writeheader()
                writer.writerows(values)

        write(path, verification_row, [verification_row])
        write(observed, observation_row, [])
        poller = EvidencePoller(camera=path, observations=observed)
        self.assertEqual(poller.read(at(1.5)), [])
        disconnected = {**observation_row, "frame_id": 2, "sample_id": "two", "timestamp_utc": at(2).isoformat(),
                        "camera_status": "DISCONNECTED", "yolo_inference_status": "NOT_RUN"}
        write(observed, observation_row, [observation_row, disconnected])
        self.assertEqual([item.values["status"] for item in poller.read(at(3))], ["ok", "disconnected"])
        self.assertEqual(poller.read(at(3.5)), [])

    def test_camera_accepts_captured_complete_prefix_while_journal_keeps_appending(self):
        verification = self.root / "camera_verification_v1.csv"
        observation = self.root / "camera_observations_v4.csv"
        first_verification, first_observation = self.camera_rows(1)
        self.write_camera(verification, first_verification)
        self.write_camera(observation, first_observation)
        poller = EvidencePoller(camera=verification, observations=observation)

        def append_during_decode(*args, **kwargs):
            new_verification, new_observation = self.camera_rows(2)
            self.write_camera(verification, new_verification, append=True)
            self.write_camera(observation, new_observation, append=True)
            return _verification_sample(*args, **kwargs)

        with patch("data_fusion.focus_live._verification_sample", side_effect=append_during_decode):
            self.assertEqual([item.observed_at for item in poller.read(at(3))], [at(1)])
        self.assertEqual([item.observed_at for item in poller.read(at(3.5))], [at(2)])
        self.assertEqual(poller.source_errors, {})
        self.assertEqual(poller.read(at(4)), [])

    def test_camera_does_not_commit_newline_inside_unfinished_csv_record(self):
        verification = self.root / "camera_verification_v1.csv"
        observation = self.root / "camera_observations_v4.csv"
        source, frame = self.camera_rows(1)
        frame["pose_model_name"] = "pose\nmodel"
        self.write_camera(verification, source)
        self.write_camera(observation, frame, header_only=True)
        row = io.StringIO(newline="")
        csv.DictWriter(row, fieldnames=frame).writerow(frame)
        first, tail = row.getvalue().split("\n", 1)
        with observation.open("a", encoding="utf-8", newline="") as stream:
            stream.write(first + "\n")
        poller = EvidencePoller(camera=verification, observations=observation)
        self.assertEqual(poller.read(at(1.5)), [])
        self.assertEqual(poller.source_errors, {})
        with observation.open("a", encoding="utf-8", newline="") as stream:
            stream.write(tail)
        [sample] = poller.read(at(2))
        self.assertEqual(sample.values["pose_model_version"], "pose\nmodel")

    def test_camera_replacement_drops_unmatched_rows_from_prior_file(self):
        verification = self.root / "camera_verification_v1.csv"
        observation = self.root / "camera_observations_v4.csv"
        source, frame = self.camera_rows(1)
        self.write_camera(verification, source)
        self.write_camera(observation, frame, header_only=True)
        poller = EvidencePoller(camera=verification, observations=observation)
        self.assertEqual(poller.read(at(1.3)), [])

        replacement = self.root / "replacement.csv"
        new_source, new_frame = self.camera_rows(2)
        self.write_camera(replacement, new_source)
        replacement.replace(verification)
        self.write_camera(observation, frame, append=True)
        self.assertEqual(poller.read(at(2.1)), [])
        self.assertEqual(poller.source_errors, {"camera": "snapshot_changed"})
        self.assertEqual(poller.read(at(2.2)), [])
        self.write_camera(observation, new_frame, append=True)
        self.assertEqual([item.observed_at for item in poller.read(at(3))], [at(2)])

    def test_camera_truncate_and_regrow_does_not_publish_staged_old_rows(self):
        verification = self.root / "camera_verification_v1.csv"
        observation = self.root / "camera_observations_v4.csv"
        source, frame = self.camera_rows(1)
        self.write_camera(verification, source)
        self.write_camera(observation, frame)
        poller = EvidencePoller(camera=verification, observations=observation)

        def rewrite_during_decode(*args, **kwargs):
            for second in (2, 3):
                new_source, new_frame = self.camera_rows(second)
                self.write_camera(verification, new_source, append=second > 2)
                self.write_camera(observation, new_frame, append=second > 2)
            return _verification_sample(*args, **kwargs)

        with patch("data_fusion.focus_live._verification_sample", side_effect=rewrite_during_decode):
            self.assertEqual(poller.read(at(3.5)), [])
        self.assertEqual(poller.source_errors, {"camera": "snapshot_changed"})
        self.assertEqual([item.observed_at for item in poller.read(at(4))], [at(2), at(3)])

    def test_camera_large_csv_import_does_not_reparse_processed_prefix(self):
        verification = self.root / "camera_verification_v1.csv"
        observation = self.root / "camera_observations_v4.csv"
        for index in range(1, 8):
            source, frame = self.camera_rows(index)
            self.write_camera(verification, source, append=index > 1)
            self.write_camera(observation, frame, append=index > 1)
        poller = EvidencePoller(camera=verification, observations=observation)
        with patch("data_fusion.focus_live._CAMERA_BATCH_BYTES", 1800):
            batch = poller.read(at(8))
            self.assertLess(len(batch), 7)
            for index in range(8, 16):
                batch.extend(poller.read(at(index)))
        self.assertEqual([item.observed_at for item in batch], [at(index) for index in range(1, 8)])
        with patch("data_fusion.focus_live._verification_sample", wraps=_verification_sample) as decoder:
            self.assertEqual(poller.read(at(16)), [])
            decoder.assert_not_called()
