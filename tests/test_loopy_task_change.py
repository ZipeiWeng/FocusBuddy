"""Direct goal changes must stay distinct from ordinary focus-check answers."""

import unittest
from unittest.mock import Mock

from data_fusion.loopy_voice import LoopyTranscriber, parse_focus_task_change


class FocusTaskChangeTests(unittest.TestCase):
    def test_chinese_commands_extract_the_goal(self):
        for phrase, goal in (
            ("把当前任务改成写论文", "写论文"),
            ("换个任务，我现在要剪视频", "剪视频"),
            ("Loopy，请帮我把任务换成做 PPT 吧。", "做 PPT"),
            ("现在改成复习数学。", "复习数学"),
            ("我想换一个任务现在我要编辑视频", "编辑视频"),
            ("把 我 的 专注 任务 切换 到 写 代码", "写代码"),
            ("換個任務，我現在要剪視頻", "剪視頻"),
            ("切换当前任务到写论文", "写论文"),
            ("我的新任务是修改 ESP32 固件", "修改 ESP32 固件"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_focus_task_change(phrase), goal)
                self.assertTrue(LoopyTranscriber._clear_intent(phrase))

    def test_english_commands_preserve_case_and_goal_details(self):
        for phrase, goal in (
            ("change my task to editing a video", "editing a video"),
            ("Hey Loopy, switch my task to writing Sam’s IoT report.", "writing Sam’s IoT report"),
            ("Could you please change my current focus task to preparing slides?", "preparing slides"),
            ("Switch tasks, I'm now coding.", "coding"),
            ("Update the current task to writing, including research on YouTube, please.",
             "writing, including research on YouTube"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_focus_task_change(phrase), goal)
                self.assertTrue(LoopyTranscriber._clear_intent(phrase))

    def test_descriptions_mentions_questions_and_negations_do_not_replace_the_task(self):
        for phrase in (
            "我现在要剪视频", "我正在改论文", "这和任务有关", "开始专注模式，我要写论文",
            "不要把当前任务改成写论文", "我没说换个任务，我现在要剪视频", "‘把任务换成看书’",
            "他说现在改成看书", "换个任务，我现在不想写论文", "把任务换成什么", "把任务换成读书吗？",
            "换个任务是什么意思", "现在改成十分钟", "现在改成明早七点", "现在改成日常模式",
            "换个任务，结束专注", "换个任务，我现在没想写论文了", "把任务改成写论文，算了",
            "I'm editing a video.", "This is part of my task.", "Start focus mode to read.",
            "Don't change my task to coding.", "Could you not switch my task to writing?",
            "I said change my task to reading.", "“Change my task to reading”",
            "How do I switch my task to writing?", "Change my task to what?",
            "Change my task to maybe editing the video.", "Switch tasks, I'm not writing.",
            "Change my task to editing a video, no wait.", "Change my task to stop the alarm.",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(parse_focus_task_change(phrase))

    def test_incomplete_goals_and_firmware_byte_limit(self):
        for phrase in ("", "换个任务", "换个任务，我现在要", "换个任务，我现在", "把任务改成嗯，啊", "现在改成…",
                       "Change my task to please", "Switch tasks, I",
                       "change my task to", "Switch tasks, um.", "Switch my task to ...", "把任务改成写\x00论文"):
            with self.subTest(phrase=phrase):
                self.assertIsNone(parse_focus_task_change(phrase))
        goal = "字" * 127 + "AB"
        self.assertEqual(parse_focus_task_change("把当前任务改成" + goal), goal)
        self.assertIsNone(parse_focus_task_change("把当前任务改成" + goal + "C"))

    def test_auto_language_keeps_a_clear_goal_in_the_first_pass(self):
        decoder = Mock()
        decoded = dict(status="local_ai_transcribed", speech_detected=True, text="换个任务，我现在要剪视频",
                       detected_language="zh-CN", quality={"audio_duration_seconds": 2.5})
        decoder.transcribe.return_value = decoded
        self.assertEqual(LoopyTranscriber(decoder).transcribe(b"voice", language="auto"), decoded)
        decoder.transcribe.assert_called_once()
