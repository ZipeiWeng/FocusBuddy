"""Offline warning feedback and task-scoped suppression tests."""

from pathlib import Path
import tempfile
import unittest

from data_fusion.focus_corrections import WarningLearning, parse_focus_feedback
from data_fusion.loopy_voice import parse_focus_reply


class WarningSpeechTests(unittest.TestCase):
    def test_corrections_are_distinct_from_activity_clarifications(self):
        for phrase in (
            "我没有在分心", "我在工作", "我没分心啊！", "我不是在摸鱼", "我没走神，我在认真学习",
            "Loopy，我刚才一直在工作。", "我 沒 有 在 分 心。", "不是，这跟我的任务有关。",
            "这是我当前任务的一部分", "你误判了", "我正在做我的任务", "我还在专注", "我没分心，我是在工作",
            "No, this is part of my work", "I’m not distracted!", "No I wasn't off-task.",
            "I didn't get distracted.", "I'm working.", "I'm not distracted, I'm on task.",
            "That’s related to my current project.", "It is work-related.", "False alarm.",
            "That's a false alarm.", "I'm focused on my project.", "I'm doing my work.",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_focus_feedback(phrase), "related")
        for text in ("我没有再分新", "我没再分心啊", "我没有在分心！", "我没在分芯，我在工作"):
            self.assertEqual(parse_focus_feedback(text), "related")
        for text in ("我没有在分析", "我没有再分新工作", "他说我没有再分心"):
            self.assertIsNone(parse_focus_feedback(text))
        self.assertIsNone(parse_focus_reply("我没有在分心"))
        self.assertIsNone(parse_focus_reply("No, this is part of my work"))

    def test_confirmations_can_reverse_a_previous_correction(self):
        for phrase in (
            "我刚才分心了", "是的，我分心了", "我在摸鱼", "我确实走神了", "我没有在工作",
            "我不是在做我的任务", "这和任务无关", "这不是我的工作", "跟工作没有关系",
            "I got distracted", "Yes, I was distracted.", "I'm off task.", "I wasn't working.",
            "I'm not focused.", "It isn’t part of my project.", "That is unrelated to my task.",
            "This has nothing to do with my work.",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_focus_feedback(phrase), "unrelated")

    def test_ambiguous_or_unaddressed_words_do_not_train(self):
        for phrase in (
            None, "", "  ", "嗯", "对", "不", "不是", "是的", "好", "专注", "分心", "分心了吗", "我在工作吗？",
            "我在工作的时候", "我在剪视频", "你说我分心了", "他说，我在工作", "“我在工作”",
            "我不是没分心", "我没有说我在工作", "我没说我分心了", "我也许分心了", "请不要分心",
            "我在工作，我分心了", "我没有分心但是我在摸鱼", "结束专注", "取消闹钟", "换个任务，我现在要写论文",
            "No", "Yes", "Maybe", "I might be distracted.", "Am I distracted?", "Is this part of my work?",
            "I am not not distracted.", "He said I'm working.", "I didn't say I was distracted.",
            "“I got distracted.”", "Please repeat: I'm working.", "I am working, I got distracted.",
            "No, I'm not sure.", "I was distracted or maybe I was not.", "Stop focus mode.", "x" * 513,
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(parse_focus_feedback(phrase))


class WarningLearningTests(unittest.TestCase):
    def setUp(self):
        self.memory = WarningLearning(":memory:")
        self.addCleanup(self.memory.close)
        self.task = "Write the report"
        self.context = "browser_docs"

    def record(self, episode, now, label="related"):
        return self.memory.record(self.task, self.context, label, now, episode)

    def suppressed(self, now):
        return self.memory.suppresses(self.task, self.context, now)

    def test_one_warning_cannot_count_twice_or_change_its_vote(self):
        self.assertFalse(self.suppressed(0))
        self.assertTrue(self.record("a", 1))
        self.assertFalse(self.record("a", 2))
        self.assertFalse(self.record("a", 3, "unrelated"))
        self.assertFalse(self.suppressed(4))
        self.assertTrue(self.record("b", 5))
        self.assertTrue(self.suppressed(5))
        self.assertFalse(self.record("b", 6, "unrelated"))
        self.assertTrue(self.suppressed(7))

    def test_latest_contradiction_resets_even_many_earlier_corrections(self):
        for i in range(10):
            self.assertTrue(self.record(f"earlier-{i}", i))
        self.assertTrue(self.suppressed(10))
        self.assertTrue(self.record("warning", 10, "unrelated"))
        self.assertFalse(self.suppressed(10))
        self.assertTrue(self.record("later-a", 11))
        self.assertFalse(self.suppressed(12))
        self.assertTrue(self.record("later-b", 12))
        self.assertTrue(self.suppressed(13))

    def test_scope_is_one_normalized_task_and_exact_context(self):
        self.assertTrue(self.record("a", 10))
        self.assertTrue(self.memory.record("  write THE  REPORT ", self.context, "related", 11, "b"))
        self.assertTrue(self.suppressed(11))
        self.assertFalse(self.memory.suppresses("Edit a video", self.context, 11))
        self.assertFalse(self.memory.suppresses(self.task, "browser_mail", 11))

    def test_first_vote_expires_independently_and_future_votes_cannot_suppress(self):
        self.assertTrue(self.record("a", 100))
        self.assertTrue(self.record("b", 110))
        self.assertFalse(self.suppressed(105))
        self.assertTrue(self.suppressed(110))
        self.assertFalse(self.suppressed(100 + WarningLearning.WINDOW))
        self.assertTrue(self.record("c", 101 + WarningLearning.WINDOW))
        self.assertTrue(self.suppressed(101 + WarningLearning.WINDOW))
        self.assertFalse(self.suppressed(110 + WarningLearning.WINDOW))

    def test_silence_missing_context_and_unknown_labels_do_not_consume_an_episode(self):
        for label in (None, "", "unknown", "silent", True):
            self.assertFalse(self.record("a", 10, label))
        self.assertTrue(self.record("a", 11))
        for context in (None, "", " ", "unknown", "stale", "inactive_present", "activity_unobserved"):
            self.assertFalse(self.memory.record(self.task, context, "related", 12, "b"))
        self.assertFalse(self.memory.record("", self.context, "related", 12, "b"))
        self.assertFalse(self.record(" ", 12))
        for now in (None, float("inf"), float("nan"), -1):
            self.assertFalse(self.record("b", now))
            self.assertFalse(self.suppressed(now))
        self.assertFalse(self.suppressed(13))
        self.assertTrue(self.record("b", 14))
        self.assertTrue(self.suppressed(14))

    def test_restart_keeps_votes_and_deduplication_without_plaintext(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "warning.sqlite"
            memory = WarningLearning(path)
            try:
                self.assertTrue(memory.record(self.task, self.context, "related", 1, "private-episode"))
            finally:
                memory.close()
            for secret in (self.task.lower(), self.context, "private-episode"):
                self.assertNotIn(secret.encode(), path.read_bytes().lower())
            memory = WarningLearning(path)
            try:
                self.assertFalse(memory.record(self.task, self.context, "related", 2, "private-episode"))
                self.assertFalse(memory.suppresses(self.task, self.context, 2))
                self.assertTrue(memory.record(self.task, self.context, "related", 3, "new-episode"))
                self.assertTrue(memory.suppresses(self.task, self.context, 4))
            finally:
                memory.close()
