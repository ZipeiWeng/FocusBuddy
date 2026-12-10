"""Synthetic quick-review navigation and key-release tests; no GUI/devices/API."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

from data_collection.Camera.verification_quick_review_gui import (
    KEY_VERDICTS, ReleaseShortcutGate, ReviewApp, ReviewSession, editing_widget,
    next_review_target, parse_class_names, progress_summary, review_targets)


class FakeBackend:
    def __init__(self):
        self.manifest = {"sources": [{"source_id": "A"}, {"source_id": "B"}],
            "candidates": [{"candidate_id": "A1", "source_id": "A", "proposed_class_name": "bottle"},
                           {"candidate_id": "A2", "source_id": "A", "proposed_class_name": "keyboard"}]}
        self.state = {"answers": {}, "frames": {}, "audit": []}
        self.evaluations = 0

    def load_review(self, directory):
        return Path(directory), deepcopy(self.manifest), deepcopy(self.state)

    @staticmethod
    def normalize_review_class(text):
        return {"水瓶": "bottle", "键盘": "keyboard", "显示器": "monitor", "laptop": "monitor"}.get(
            text.strip(), text.strip().lower())

    @staticmethod
    def label_zh(value):
        return {"bottle": "水瓶", "keyboard": "键盘", "monitor": "显示器"}.get(value, value)

    def record_answer(self, directory, candidate_id, verdict, *, corrected_class, reviewer, equivalent_class=None):
        item = next(item for item in self.manifest["candidates"] if item["candidate_id"] == candidate_id)
        self.state["answers"][candidate_id] = {"verdict": verdict, "corrected_class": corrected_class,
            "confirmed_class": (equivalent_class or item["proposed_class_name"]) if verdict == "correct" else corrected_class}
        self.state["frames"].setdefault(item["source_id"], {})["complete"] = False
        self.state["audit"].append(("answer", candidate_id, verdict, reviewer))

    def frame_summary(self, directory, source_id):
        frame = self.state["frames"].get(source_id, {})
        confirmed, uncertain, unanswered, unresolved = set(frame.get("missing_classes", [])), set(), [], []
        for item in self.manifest["candidates"]:
            if item["source_id"] != source_id:
                continue
            answer = self.state["answers"].get(item["candidate_id"])
            if answer is None:
                unanswered.append(item["candidate_id"])
            else:
                if answer["confirmed_class"]:
                    confirmed.add(answer["confirmed_class"])
                if answer["verdict"] == "uncertain":
                    uncertain.add(item["proposed_class_name"])
                if answer["verdict"] == "wrong" and not answer["corrected_class"]:
                    unresolved.append(item["candidate_id"])
        return {"confirmed_classes": sorted(confirmed), "uncertain_classes": sorted(uncertain),
            "missing_classes": frame.get("missing_classes", []), "unanswered_candidate_ids": unanswered,
            "unresolved_wrong_candidate_ids": unresolved, "complete": frame.get("complete", False)}

    def save_frame_review(self, directory, source_id, **values):
        self.state["frames"][source_id] = {"complete": values["confirmed_complete"],
            "missing_classes": values["missing_classes"], "uncertain_classes": values["uncertain_classes"]}
        self.state["audit"].append(("frame", source_id, values["confirmed_complete"]))

    def evaluate_review(self, directory):
        self.evaluations += 1
        return {"report_path": "new-synthetic-report.md"}


class QuickReviewNavigationTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.session = ReviewSession("synthetic-review", self.backend)

    def test_targets_include_explicit_whole_frame_and_empty_frame(self):
        self.assertEqual(review_targets(self.backend.manifest), [
            {"kind": "candidate", "source_id": "A", "candidate_id": "A1"},
            {"kind": "candidate", "source_id": "A", "candidate_id": "A2"},
            {"kind": "frame", "source_id": "A"}, {"kind": "frame", "source_id": "B"}])

    def test_each_answer_is_saved_but_all_candidate_answers_do_not_complete_frame(self):
        self.session.answer("correct")
        self.assertEqual(self.backend.state["answers"]["A1"]["verdict"], "correct")
        self.assertEqual(self.session.target["candidate_id"], "A2")
        self.session.answer("uncertain")
        self.assertEqual(self.session.target, {"kind": "frame", "source_id": "A"})
        self.assertFalse(self.backend.state["frames"]["A"]["complete"])
        self.assertEqual(self.session.frame_summary()["uncertain_classes"], ["keyboard"])
        self.assertFalse(progress_summary(self.session.manifest, self.session.state)["complete"])

    def test_unanswered_candidate_prevents_explicit_frame_confirmation(self):
        self.session.index = 2
        with self.assertRaises(ValueError):
            self.session.save_frame("", "", complete=True)
        self.assertEqual(self.backend.state["audit"], [])

    def test_optional_equivalent_wording_preserves_correct_verdict(self):
        self.session.answer("correct", "水瓶")
        self.assertEqual(self.backend.state["answers"]["A1"], {"verdict": "correct", "corrected_class": None,
            "confirmed_class": "bottle"})

    def test_wrong_can_wait_for_whole_frame_correction_and_empty_frame_is_explicit(self):
        self.session.answer("wrong")
        self.session.answer("no_object")
        self.assertEqual(self.session.frame_summary()["unresolved_wrong_candidate_ids"], ["A1"])
        self.session.save_frame("键盘，显示器", "", complete=True)
        self.assertEqual(self.backend.state["frames"]["A"]["missing_classes"], ["keyboard", "monitor"])
        self.assertEqual(self.session.target, {"kind": "frame", "source_id": "B"})
        self.assertFalse(progress_summary(self.session.manifest, self.session.state)["complete"])
        self.session.save_frame("", "", complete=True)
        self.assertTrue(progress_summary(self.session.manifest, self.session.state)["complete"])
        self.assertEqual(self.backend.state["frames"]["B"]["missing_classes"], [])

    def test_resume_keeps_saved_answers_and_stops_at_unconfirmed_frame(self):
        self.session.answer("wrong", "显示器")
        resumed = ReviewSession("synthetic-review", self.backend)
        self.assertEqual(resumed.target["candidate_id"], "A2")
        resumed.answer("correct")
        reopened = ReviewSession("synthetic-review", self.backend)
        self.assertEqual(reopened.target, {"kind": "frame", "source_id": "A"})
        reopened.move(-1)
        self.assertEqual(reopened.target["candidate_id"], "A2")
        self.assertEqual(self.backend.state["answers"]["A1"]["corrected_class"], "monitor")

    def test_evaluation_requires_all_frame_confirmations_and_reediting_invalidates_it(self):
        with self.assertRaises(ValueError):
            self.session.evaluate()
        self.session.answer("correct")
        self.session.answer("correct")
        with self.assertRaises(ValueError):
            self.session.evaluate()
        self.session.save_frame("", "", complete=True)
        self.session.save_frame("", "", complete=True)
        self.assertEqual(self.session.evaluate()["report_path"], "new-synthetic-report.md")
        self.session.index = 0
        self.session.answer("uncertain")
        with self.assertRaises(ValueError):
            self.session.evaluate()
        self.assertEqual(self.backend.evaluations, 1)

    def test_unicode_class_input_is_canonicalized_and_deduplicated(self):
        self.assertEqual(parse_class_names("水瓶，bottle; 键盘\n显示器、laptop，", self.backend.normalize_review_class),
                         ["bottle", "keyboard", "monitor"])
        self.assertEqual(parse_class_names("", self.backend.normalize_review_class), [])

    def test_no_unrelated_answer_keys_or_empty_review_can_create_completion(self):
        state = {"answers": {"unrelated": {}}, "frames": {}}
        self.assertEqual(progress_summary(self.backend.manifest, state)["answered_count"], 0)
        self.assertIsNone(next_review_target([], state))
        self.assertFalse(progress_summary({"sources": [], "candidates": []}, state)["complete"])


class KeyReleaseSafetyTests(unittest.TestCase):
    def test_supported_letters_numbers_and_no_quit_shortcut(self):
        self.assertEqual(KEY_VERDICTS["y"], KEY_VERDICTS["1"])
        self.assertEqual(KEY_VERDICTS["n"], KEY_VERDICTS["2"])
        self.assertEqual(KEY_VERDICTS["u"], KEY_VERDICTS["3"])
        self.assertEqual(KEY_VERDICTS["0"], "no_object")
        self.assertNotIn("q", KEY_VERDICTS)
        self.assertNotIn("escape", KEY_VERDICTS)

    def test_entry_and_combobox_focus_disable_shortcuts(self):
        for name in ("Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"):
            self.assertTrue(editing_widget(SimpleNamespace(winfo_class=lambda n=name: n)))
        self.assertFalse(editing_widget(SimpleNamespace(winfo_class=lambda: "Button")))
        self.assertFalse(editing_widget(None))

    def test_windows_held_key_only_consumes_one_release(self):
        gate = ReleaseShortcutGate()
        for _ in range(30):
            gate.press("y")
        token = gate.release("y")
        self.assertTrue(gate.consume("y", token))
        self.assertFalse(gate.consume("y", token))
        self.assertIsNone(gate.release("y"))

    def test_release_press_autorepeat_cancels_earlier_scheduled_answer(self):
        gate = ReleaseShortcutGate()
        gate.press("1")
        old = gate.release("1")
        gate.press("1")
        self.assertFalse(gate.consume("1", old))
        actual = gate.release("1")
        self.assertTrue(gate.consume("1", actual))

    def test_typing_cannot_answer_even_when_focus_changes_before_release(self):
        gate = ReleaseShortcutGate()
        gate.press("n", editing=True)
        self.assertIsNone(gate.release("n", editing=False))
        gate.press("y")
        self.assertIsNone(gate.release("y", editing=True))
        gate.press("u")
        token = gate.release("u")
        gate.clear()
        self.assertFalse(gate.consume("u", token))

    def test_app_shortcuts_are_settled_only_after_release_without_opening_tk(self):
        jobs, choices = {}, []
        root = SimpleNamespace(focus_get=lambda: None)
        root.after = lambda delay, fn: jobs.setdefault(len(jobs) + 1, fn) and len(jobs)
        app = object.__new__(ReviewApp)
        app.root, app._gate, app._release_jobs = root, ReleaseShortcutGate(), set()
        app._closing = False
        app.choose = choices.append
        app.move = lambda delta: choices.append(delta)
        event = SimpleNamespace(keysym="Y", state=0)
        app.key_press(event)
        self.assertEqual(choices, [])
        app.key_release(event)
        self.assertEqual(choices, [])
        list(jobs.values())[0]()
        self.assertEqual(choices, ["correct"])


class ImagePresentationTests(unittest.TestCase):
    def app(self, *, boxed=True):
        from PIL import Image, ImageDraw
        class Widget:
            def __init__(self): self.options = {}; self.hidden = False
            def winfo_width(self): return 320
            def winfo_height(self): return 220
            def grid_configure(self, **values): self.options.update(values)
            def configure(self, **values): self.options.update(values)
            def grid_remove(self): self.hidden = True
            def grid(self): self.hidden = False
        backend = FakeBackend()
        backend.manifest["candidates"][0]["bbox_xyxy"] = [20, 10, 60, 50] if boxed else None
        app = object.__new__(ReviewApp)
        app.session = ReviewSession("synthetic-review", backend)
        app.Image, app.ImageDraw = Image, ImageDraw
        app.ImageTk = SimpleNamespace(PhotoImage=lambda picture: picture.copy())
        app.context_label, app.crop_label = Widget(), Widget()
        app.context_caption, app.crop_caption = Widget(), Widget()
        original = Image.new("RGB", (100, 80), "#123456")
        app._image = lambda source: original.copy()
        return app, original

    def test_context_and_crop_show_white_box_without_modifying_original(self):
        app, original = self.app()
        before = original.tobytes()
        app.draw_images()
        self.assertEqual(len(app.photos), 2)
        self.assertNotEqual(app.photos[0].size, app.photos[1].size)
        self.assertIn((255, 255, 255), set(app.photos[0].getdata()))
        self.assertIn((255, 255, 255), set(app.photos[1].getdata()))
        self.assertEqual(original.tobytes(), before)

    def test_missing_box_and_whole_frame_page_keep_full_context(self):
        app, original = self.app(boxed=False)
        app.draw_images()
        self.assertEqual(app.photos[0].tobytes(), app.photos[1].tobytes())
        self.assertIn("没有定位框", app.crop_caption.options["text"])
        app.session.index = 2
        app.draw_images()
        self.assertEqual(len(app.photos), 1)
        self.assertTrue(app.crop_label.hidden)
        self.assertEqual(app.context_label.options["columnspan"], 2)
        self.assertEqual(set(app.photos[0].getdata()), {(18, 52, 86)})


if __name__ == "__main__":
    unittest.main()
