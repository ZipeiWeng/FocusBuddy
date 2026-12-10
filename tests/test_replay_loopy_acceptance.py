import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from unittest.mock import patch

from scripts import replay_loopy_acceptance as replay


class AcceptanceReplay(unittest.TestCase):
    def test_default_is_synthetic_and_anonymous(self):
        output = io.StringIO()
        with patch.object(replay, "load_session", side_effect=AssertionError), redirect_stdout(output):
            replay.main([])
        data = json.loads(output.getvalue())
        self.assertEqual(data["input"], "synthetic")
        result = data["sessions"][0]
        self.assertEqual(set(result["source_events"]), {"pc", "camera", "phone", "browser"})
        self.assertEqual(result["current_demo"]["matches"], 20)
        self.assertEqual(result["current_demo"]["alerts"], 1)
        self.assertNotIn("project.example", output.getvalue())
        self.assertNotIn("browser.exe", output.getvalue())

    def test_transition_and_partial_tail_excluded(self):
        profile, records, _, config, start, _ = replay.synthetic()
        end = start + timedelta(seconds=9)
        phases = [(start + timedelta(seconds=1), end, replay.WORK, 0)]
        result = replay.replay((profile, records, phases, config, start, end))
        self.assertEqual(result["reference_config"]["windows"], 0)
        self.assertEqual(result["current_demo"]["windows"], 3)

    def test_remote_or_invalid_directory_does_not_leak(self):
        error = io.StringIO()
        with patch.object(replay, "local_path", side_effect=AssertionError), redirect_stderr(error):
            with self.assertRaises(SystemExit) as raised:
                replay.main(["--session", "//private-host/secret-folder"])
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("private-host", error.getvalue())
