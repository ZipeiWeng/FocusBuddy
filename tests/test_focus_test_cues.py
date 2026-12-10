from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch

from data_fusion.focus_decision import FusionConfig
from data_fusion.focus_test_scoring import score_test_cues
from scripts.run_focus_live import _sound_events


class SeparateCueTests(unittest.TestCase):
    def test_single_window_and_sustained_are_distinct(self):
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        row = {"window_end_utc": now.isoformat(), "unrelated_streak_windows": 1, "alert": False}
        with patch("scripts.run_focus_live._utc_now", return_value=now), \
                patch("scripts.run_focus_live._test_beep") as play, \
                patch("scripts.run_focus_live.time.sleep"):
            opts = {"is_latest": True, "config": FusionConfig(), "sound": True, "testing": True}
            early = _sound_events(row, **opts)
            self.assertEqual([(v["kind"], v["status"]) for v in early], [("single_window", "played")])
            sustained = _sound_events({**row, "unrelated_streak_windows": 3, "alert": True}, **opts)
            self.assertEqual([event["kind"] for event in sustained], ["single_window", "sustained"])
            self.assertEqual([call.args[0] for call in play.call_args_list], ["single_window", "single_window", "sustained"])
            self.assertEqual(_sound_events({**row, "unrelated_streak_windows": 0}, **opts), [])
            self.assertEqual(_sound_events(row, **{**opts, "testing": False}), [])

    def test_neither_mode_plays_a_stale_alert(self):
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        row = {"window_end_utc": (now - timedelta(seconds=6)).isoformat(), "unrelated_streak_windows": 3, "alert": True}
        with patch("scripts.run_focus_live._utc_now", return_value=now), patch("scripts.run_focus_live._test_beep") as play:
            events = _sound_events(row, is_latest=True, config=FusionConfig(), sound=True, testing=True)
        self.assertEqual([event["status"] for event in events], ["skipped_expired", "skipped_expired"])
        play.assert_not_called()

    def test_scores_once_per_real_episode_and_holdout_short_duration(self):
        start = datetime(2026, 12, 10, tzinfo=timezone.utc)

        def episode(first, cue_sets, label):
            values = []
            for index, cues in enumerate(cue_sets, first):
                left = start + timedelta(seconds=5 * index)
                right = left + timedelta(seconds=5)
                values.append({'window_start_utc': left.isoformat(), 'window_end_utc': right.isoformat(),
                               'test_sound_events': [{'kind': cue, 'status': 'played', 'attempt_utc': right.isoformat()}
                                                     for cue in cues]})
            return {'session_id': '1', 'confirmed_by': 'user', 'label': label, 'decisions': values}

        short = episode(0, [('single_window',)], 'possibly_unrelated')
        long = episode(1, [('single_window',), ('single_window',), ('sustained',)], 'possibly_unrelated')
        reading = episode(4, [('single_window',)], 'work_related')
        result = score_test_cues([short, long, reading])['cues']
        self.assertEqual(result['single_window']['episode_recall'], 1)
        self.assertEqual(result['single_window']['precision'], .75)
        self.assertEqual(result['sustained']['eligible_episodes'], 1)
        self.assertEqual(result['sustained']['median_seconds_from_labeled_window_start'], 15)
