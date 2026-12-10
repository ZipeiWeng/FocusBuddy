"""Chinese participant guidance must not change controlled sampling or AI caps."""
import contextlib
import io
import json
import unittest
import numpy as np
from data_collection.Camera import verification_trial_live as trial


class ControlledPromptLanguageTests(unittest.TestCase):
    def test_language_changes_instructions_but_not_source_identity_or_windows(self):
        english = trial.ControlledSchedule(samples_per_stage=1, selection="best")
        chinese = trial.ControlledSchedule(samples_per_stage=1, selection="best", prompt_language="zh")
        self.assertEqual([s["target_seconds"] for s in english.slots], [s["target_seconds"] for s in chinese.slots])
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        for index, seconds in enumerate((0, 8, 19, 22, 30, 38, 49, 52, 60, 79, 90, 109, 120)):
            values = []
            for schedule in (english, chinese):
                meta = dict(session_id="test", frame_id=index, sample_id=str(index), received_monotonic=100+seconds)
                schedule.register(frame, meta)
                label = schedule.latest_label
                values.append((meta["source_frame_sha256"], meta["event_id"], label["controlled_phase"], label["stage_remaining_seconds"]))
                self.assertIs(label["test_prompt_is_ground_truth"], False)
            self.assertEqual(*values)
        self.assertEqual(chinese.report()["prompt_language"], "zh")

    def test_chinese_preparation_hold_switch_and_finished_are_explicit(self):
        schedule = trial.ControlledSchedule(samples_per_stage=1, selection="best", prompt_language="zh")
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        for index, (seconds, expected) in enumerate(((0,"准备动作"),(8,"保持这个动作"),(22,"可以放松"),(30,"第 2/4 组"),(120,"动作已完成"))):
            schedule.register(frame, dict(session_id="s",frame_id=index,sample_id=str(index),received_monotonic=seconds))
            text = trial.format_action_prompt(schedule.latest_label, selection="best", language="zh")
            self.assertIn(expected, text)
            self.assertIn("\n", text)
            self.assertNotIn("STAGE", text)
            if seconds < 120:
                self.assertIn("倒计时", text)

    def test_launcher_defaults_to_chinese_without_opening_camera_or_api(self):
        from scripts import start_camera_learning_comparison as launcher
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            launcher.main(["--allow-cloud-vision", "--prepare-only", "--camera-url", "msmf:1"])
        result = json.loads(output.getvalue())
        self.assertEqual(result["prompt_language"], "zh")
        self.assertFalse(result["camera_opened"])
        self.assertEqual(result["api_calls"], 0)

    def test_explicit_english_remains_available(self):
        args = trial.get_args(["--prompt-language", "en", "--controlled-samples-per-stage", "1"])
        self.assertEqual(args.controlled_prompt_language, "en")
        args = trial.get_args(["--prompt-language", "zh", "--controlled-samples-per-stage", "1"])
        self.assertEqual(args.controlled_prompt_language, "zh")


if __name__ == "__main__":
    unittest.main()
