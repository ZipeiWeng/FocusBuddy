import unittest

from data_fusion.loopy_moods import LoopyMoods, MoodCommand, parse_mood_command, requests_playful_arm_wave


class LoopyMoodCommandTests(unittest.TestCase):
    def test_playful_arm_commands_handle_bilingual_politeness_and_asr_spacing(self):
        for text, language in (
            ("Loopy，可 以 生 气 一 下 嘛？", "zh-CN"),
            ("Loopy 挥挥手", "zh-CN"),
            ("Can you act a little angry?", "en-US"),
            ("Loopy, wave your arm, please.", "en-US"),
        ):
            with self.subTest(text=text):
                self.assertTrue(requests_playful_arm_wave(text))
                self.assertEqual(parse_mood_command(text), MoodCommand("angry", language))
        for text in ("打我一下", "展示生气的样子", "他让我挥挥手", "don't wave your arm"):
            with self.subTest(text=text):
                self.assertFalse(requests_playful_arm_wave(text))

    def test_explicit_moods_in_english(self):
        requests = {
            "Loopy, show me a happy face!": "happy",
            "Can you look a little sad?": "sad",
            "Hey Loopy, show sleepy eyes please.": "sleepy",
            "Make a grumpy face, please.": "grumpy",
            "Please act angry.": "angry",
            "Could you switch to a neutral expression?": "neutral",
        }
        for text, expected in requests.items():
            with self.subTest(text=text):
                self.assertEqual(parse_mood_command(text), MoodCommand(expected, "en-US"))

    def test_explicit_moods_in_mandarin(self):
        requests = {
            "Loopy，请做一个开心的表情。": "happy",
            "能做个伤心的表情吗？": "sad",
            "Loopy你可以假装打瞌睡吗？": "sleepy",
            "给我看看气鼓鼓的表情。": "grumpy",
            "露皮，展示生氣的樣子。": "angry",
            "换成平静的表情。": "neutral",
        }
        for text, expected in requests.items():
            with self.subTest(text=text):
                self.assertEqual(parse_mood_command(text), MoodCommand(expected, "zh-CN"))

    def test_questions_or_descriptions_do_not_become_commands(self):
        for text in ("Are you angry?", "Why are you sad?", "I'm sad.", "I haven't been happy lately.",
                     "Don't be grumpy.", "I said show a sad face earlier.", "你生气了吗？", "我很伤心。",
                     "有个开心的表情是什么意思？", "别生气。", "他让我做一个开心的表情。"):
            with self.subTest(text=text):
                self.assertIsNone(parse_mood_command(text))

    def test_colloquial_display_requests_keep_their_intended_mood(self):
        requests = (
            ("Loopy，哭一下。", "sad", "zh-CN"),
            ("打个瞌睡吧。", "sleepy", "zh-CN"),
            ("开心点！", "happy", "zh-CN"),
            ("生气一下。", "angry", "zh-CN"),
            ("Could you pretend to be sad?", "sad", "en-US"),
            ("Take a nap, please.", "sleepy", "en-US"),
        )
        for text, mood, language in requests:
            with self.subTest(text=text):
                self.assertEqual(parse_mood_command(text), MoodCommand(mood, language))
        for text in ("I need to take a nap.", "I pretend to be sad when I act.", "我要哭一下。", "我想打个瞌睡。"):
            with self.subTest(text=text):
                self.assertIsNone(parse_mood_command(text))


class LoopyMoodPolicyTests(unittest.TestCase):
    def test_confirmed_absence_return_and_duplicate_suppression(self):
        policy = LoopyMoods()
        self.assertIsNone(policy.observe("unknown", idle_seconds=120, now=0.))
        self.assertEqual(policy.observe("absent", now=1.).mood, "sleepy")
        self.assertIsNone(policy.observe("absent", now=2.))
        self.assertIsNone(policy.observe("unknown", now=3.))
        result = policy.observe("present", idle_seconds=300, now=4.)
        self.assertEqual((result.mood, result.reason, result.explicit), ("happy", "returned", False))
        self.assertIsNone(policy.observe("present", idle_seconds=300, now=8.))
        self.assertEqual(policy.observe("present", idle_seconds=300, now=9.).mood, "neutral")

    def test_idle_threshold_respects_recent_real_speech(self):
        policy = LoopyMoods(idle_after=90.)
        self.assertIsNone(policy.observe("present", idle_seconds=89., now=1.))
        self.assertEqual(policy.observe("present", idle_seconds=90., now=2.).reason, "inactivity")
        self.assertEqual(policy.on_user_text("Could you explain how this works?", now=3.).mood, "neutral")
        self.assertIsNone(policy.observe("present", idle_seconds=92., now=4.))
        self.assertEqual(policy.observe("present", idle_seconds=190., now=93.).mood, "sleepy")

    def test_explicit_override_survives_sensor_updates_under_ten_seconds(self):
        policy = LoopyMoods()
        update = policy.on_user_text("Loopy, make an angry face.", now=1.)
        self.assertEqual((update.mood, update.language, update.explicit), ("angry", "en-US", True))
        self.assertIsNone(policy.observe("present", idle_seconds=0., now=3.))
        self.assertIsNone(policy.observe("absent", now=10.))
        self.assertEqual(policy.observe("absent", now=11.).mood, "sleepy")

    def test_natural_bilingual_reactions_are_separate_from_requests(self):
        for text, language, mood in (
                ("Hi, Loopy!", "en-US", "happy"),
                ("好消息，我考过了！", "zh-CN", "happy"),
                ("I'm very sad today.", "en-US", "sad"),
                ("我好烦。", "zh-CN", "grumpy"),
                ("I'm absolutely livid.", "en-US", "angry"),
                ("我太困了。", "zh-CN", "sleepy")):
            with self.subTest(text=text):
                policy = LoopyMoods()
                update = policy.on_user_text(text, language=language, now=0.)
                self.assertEqual((update.mood, update.language, update.explicit), (mood, language, False))
                self.assertIsNone(policy.on_user_text(text, language=language, now=1.))

    def test_ordinary_or_hypothetical_speech_keeps_current_mood(self):
        policy = LoopyMoods()
        for text in ("Why are people sad?", "I don't feel sad.", "She said she was excited.",
                     "If I am upset, tell me how to deal with that.", "我并不难过。", "她说她很开心。"):
            with self.subTest(text=text):
                self.assertIsNone(policy.on_user_text(text, now=0.))
                self.assertEqual(policy.mood, "neutral")


if __name__ == "__main__":
    unittest.main()
