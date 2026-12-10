"""Local-only spoken scheduling checks, no network or physical robot required."""

import unittest
from datetime import UTC, datetime, timedelta

from data_fusion.loopy_time_intents import (
    clock_reply, is_alarm_request, is_direct_alarm, parse_reminder_control, parse_timer,
)


class SpokenTimeTests(unittest.TestCase):
    now = datetime(2026, 12, 12, 15, 7, 33, tzinfo=UTC)

    def test_alarm_intent_without_a_clock_always_asks(self):
        for prompt in ("我说我要设一个闹钟", "我想设置一下闹钟", "你能不能帮我定一个闹铃",
                       "可以帮我添加一个闹钟吗", "我说。我要设一个闹钟。", "我说的是我要设置一个闹钟",
                       "Can you set. An alarm.", "Set an. Alarm.", "Give me an alarm", "Get me a new alarm",
                       "可以设置闹钟吗", "设一个脑中", "定个闹中", "帮我设置下闹钟", "闹钟",
                       "Loopy, set an alarm.", "Can I set an alarm?", "I need an alarm clock.",
                       "Could you set an alarm for me?", "Set an alarm at five.", "我想要一个闹钟",
                       "An alarm please", "Set an alarm clock", "帮我定个起床闹钟", "Wake me up"):
            with self.subTest(prompt=prompt):
                self.assertTrue(is_direct_alarm(prompt))
                self.assertTrue(is_alarm_request(prompt))
                with self.assertRaisesRegex(ValueError, "^missing_reminder_time$"):
                    parse_timer(prompt, now=self.now)

    def test_alarm_repair_retains_clock(self):
        for prompt in ("我说我要设一个明早七点的闹钟", "我想设置一下闹钟，明天早上七点",
                       "你能不能帮我定一个明早七点的闹铃", "请设一个明早七点的脑中",
                       "Can I set an alarm at 7 am tomorrow?", "Could you set an alarm clock for 7 am tomorrow?"):
            with self.subTest(prompt=prompt):
                self.assertTrue(is_direct_alarm(prompt))
                self.assertEqual(parse_timer(prompt, now=self.now)["due_utc"],
                                 int(datetime(2026, 12, 13, 7, tzinfo=UTC).timestamp()))

    def test_alarm_mentions_are_not_requests(self):
        for prompt in ("我脑中有个想法", "不要设一个脑中", "他说我要设一个闹钟", "我说“设一个闹钟”",
                       "你会设置闹钟吗", "设置闹钟和倒计时有什么区别", "倒计时是什么", "倒计时还有五分钟吗",
                       "如何设置倒计时", "我不想，帮我设置倒计时", "同事说，帮我设置五分钟的倒计时",
                       "How do I set up a timer?", "I said, start a countdown", "Don't set a timer",
                       "闹钟几点响", "刚才设置的闹钟是几点", "你设好闹钟了吗", "取消闹钟", "我已经设了闹钟",
                       "他想设个闹钟", "我已经设置了一个闹钟", "She wants to set an alarm.",
                       "Did you set an alarm?", "How do I set an alarm?", "Stop the alarm.",
                       "What time is the alarm set for?", "Don't set an alarm for 8 am."):
            with self.subTest(prompt=prompt):
                self.assertFalse(is_direct_alarm(prompt))
                self.assertFalse(is_alarm_request(prompt))
                self.assertIsNone(parse_timer(prompt, now=self.now))

    def test_timer_sentences_reach_the_same_intent_before_and_after_asr_join(self):
        for prompt in ("我有点累了，帮我设个五分钟的倒计时", "那你帮我开始倒计时五分钟",
                       "五分钟倒计时", "设置一个五分钟的定时器", "我想要一个五分钟的计时器",
                       "Set a five minute timer", "Can you set up a timer for five minutes?",
                       "Timer for five minutes", "I want a five-minute timer", "Start a five minute countdown",
                       "Set a countdown for five minutes", "I'm tired, could you set me a five minute timer?"):
            with self.subTest(prompt=prompt):
                self.assertTrue(is_alarm_request(prompt))
                self.assertFalse(is_direct_alarm(prompt))
                self.assertEqual(parse_timer(prompt, now=self.now)["seconds"], 300)

    def test_clock_and_date_are_derived_from_pc_not_a_model(self):
        self.assertEqual(clock_reply("Loopy，现在几点了？", now=self.now, language="zh-CN"), "现在是15点07分。")
        self.assertEqual(clock_reply("你能告诉我现在几点钟了吗？", now=self.now, language="zh-CN"), "现在是15点07分。")
        self.assertEqual(clock_reply("What's the time?", now=self.now, zone="Asia/Shanghai"), "It's 11:07 pm.")
        self.assertEqual(clock_reply("今天星期几", now=self.now, language="zh-CN"), "今天是12月12号，星期六。")
        self.assertEqual(clock_reply("What day is it?", now=self.now), "Today is Saturday, 12 December.")
        for prompt in ("你明天几点叫我", "What time is the meeting?", "How do you say what time is it?", "专注模式"):
            self.assertIsNone(clock_reply(prompt, now=self.now))

    def test_relative_time(self):
        for prompt, seconds in (
                ("计时十五秒", 15), ("计时十五分钟", 900),
                ("倒计时2分钟零5秒", 125), ("一点五分钟后叫我", 90),
                ("提醒我1个小时零5分钟后开会", 3900), ("Set a 1 minute 30 second timer", 90),
                ("Set a timer for 1 hour 30 minutes and 15 seconds", 5415),
                ("Loopy，帮我定个十五分钟的闹钟。", 900),
                ("麻烦你给我设置一个五秒的定时器", 5),
                ("计时两分半", 150),
                ("定时 20 秒", 20),
                ("帮我定个时，十秒钟", 10),
                ("帮我计个时，2个小时以后叫我", 7200),
                ("两分钟后提醒我喝水", 120),
                ("倒计时一分钟三十秒", 90),
                ("Loopy, could you set a five-minute timer, please?", 300),
                ("Set a two and a half hour timer", 9000),
                ("Start a countdown for ninety seconds", 90),
                ("Wake me up in an hour and a half", 5400),
                ("Remind me to stretch in two hours and five minutes", 7500)):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_timer(prompt, now=self.now)["seconds"], seconds)

    def test_local_wall_time_and_dst(self):
        for prompt, hour, minute in (
                ("今晚十二点叫我", 0, 0),
                ("明天晚八点零5分叫我", 20, 5),
                ("Wake me up tomorrow evening at 8:15", 20, 15),
                ("Set an alarm for 4.30 pm tomorrow", 16, 30),
                ("请帮我设一个明早七点半的闹钟。", 7, 30),
                ("Loopy，明天早上七点一刻叫醒我。", 7, 15),
                ("明早8点帮我设个闹钟", 8, 0),
                ("请你帮我明天晚上 8:30 设一个闹钟", 20, 30),
                ("Wake me up at eight tomorrow morning", 8, 0),
                ("Could you please set an alarm for seven thirty pm tomorrow?", 19, 30),
                ("Set an alarm for 5:30 pm tomorrow.", 17, 30)):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_timer(prompt, now=self.now)["due_utc"],
                                 int(datetime(2026, 12, 13, hour, minute, tzinfo=UTC).timestamp()))
        summer = parse_timer("Wake me tomorrow at 8 am", now=datetime(2026, 7, 9, tzinfo=UTC))
        self.assertEqual(summer["due_utc"], int(datetime(2026, 7, 10, 7, tzinfo=UTC).timestamp()))
        with self.assertRaisesRegex(ValueError, "ambiguous_or_nonexistent"):
            parse_timer("Remind me on 2027-03-28 at 1:30 am", now=self.now)

    def test_lead_time(self):
        for prompt in ("明天晚上六点开会，提前一小时三十分钟提醒我",
                       "Remind me an hour and thirty minutes before the meeting tomorrow at 6 pm"):
            with self.subTest(prompt=prompt):
                timer = parse_timer(prompt, now=self.now)
                self.assertEqual(timer["target_utc"] - timer["due_utc"], 5400)
                self.assertEqual(timer["due_utc"], int(datetime(2026, 12, 13, 16, 30, tzinfo=UTC).timestamp()))
        for prompt in ("八号晚上六点我要开会，提前十分钟提醒我",
                       "Remind me ten minutes before the meeting on January 8 at 6 pm"):
            with self.subTest(prompt=prompt):
                timer = parse_timer(prompt, now=self.now)
                self.assertEqual(timer["kind"], "meeting")
                self.assertEqual(timer["target_utc"], int(datetime(2027, 1, 8, 18, tzinfo=UTC).timestamp()))
                self.assertEqual(timer["target_utc"] - timer["due_utc"], 600)

    def test_cancel_query_and_stop_are_distinct(self):
        for prompt, control in (("帮我取消三号闹钟", ("cancel", 3)), ("把这个计时器取消了", ("cancel", None)),
                                ("定时器还剩多少秒", ("query", None)),
                                ("cancel all my timers please", ("cancel_all", None)),
                                ("我还有多久", None), ("闹钟还剩多久", ("query", None)),
                                ("Loopy, what time is my alarm?", ("query", None)),
                                ("别响了", ("stop", None)), ("Stop the alarm.", ("stop", None))):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_reminder_control(prompt), control)
                self.assertIsNone(parse_timer(prompt, now=self.now))

    def test_clock_variants_share_the_same_absolute_time(self):
        for text in ("设置一个4：56pm的闹钟", "把闹钟调到下午四点五十六分", "设一个4点56分pm的闹钟",
                     "下午4:56的闹钟", "Alarm at 4:56pm", "I need an alarm at 4.56 p.m.",
                     "Can I have an alarm for 4:56 p.m.?", "Please set a 4:56 pm alarm",
                     "Loopy, set me an alarm for four fifty-six PM", "Set up an alarm for 4 56 p m",
                     "I'd like to set an alarm for 16:56", "Can you wake me up at four fifty six pm?"):
            with self.subTest(text=text):
                for now, day in ((self.now, 12), (self.now.replace(hour=18), 13)):
                    timer = parse_timer(text, now=now)
                    self.assertNotIn('seconds', timer)
                    self.assertEqual(timer['due_utc'], timer['target_utc'])
                    self.assertEqual(timer['due_utc'], int(datetime(2026, 12, day, 16, 56, tzinfo=UTC).timestamp()))

    def test_sunday_meeting_equivalent_phrases(self):
        for text in ("我有一个周日晚上6点的会议，开会前十分钟提醒我",
                     "周日晚上六点开会，提前10分钟提醒一下我",
                     "请提前十分钟提醒我周日晚上六点开会",
                     "星期天晚上六点有一个会议，请在开会前十分钟提醒我",
                     "I have a meeting on Sunday at 6 pm, remind me ten minutes before.",
                     "I have a meeting at 6 on Sunday evening, can you remind me 10 minutes before it starts?",
                     "Can you remind me ten minutes ahead of my meeting Sunday at six in the evening?",
                     "Remind me 10 minutes before my meeting on Sunday evening at six.",
                     "My meeting is this Sunday at 18:00, please remind me ten minutes in advance."):
            with self.subTest(text=text):
                timer = parse_timer(text, now=self.now)
                self.assertEqual(timer['kind'], 'meeting')
                self.assertRegex(timer['label'].lower(), r'会议|开会|meeting')
                self.assertEqual(timer['target_utc'], int(datetime(2026, 12, 13, 18, tzinfo=UTC).timestamp()))
                self.assertEqual(timer['target_utc'] - timer['due_utc'], 600)

    def test_one_off_weekdays_and_time_safety(self):
        for text, day in (("Wake me Monday at 7 am", 14), ("星期六上午七点叫醒我", 19),
                          ("周六晚上七点叫我", 12), ("下周日晚上七点叫我", 20)):
            with self.subTest(text=text):
                self.assertEqual(datetime.fromtimestamp(parse_timer(text, now=self.now)['due_utc'], UTC).day, day)
        for text in ("每周日六点叫我", "上周一五点提醒我", "本周一上午七点叫我",
                     "Wake me on Sunday or Monday at 7 am", "Sunday tomorrow at six pm remind me to work",
                     "今天下午三点十分提醒我开会，提前十分钟", "周六下午三点十分开会，提前十分钟提醒我",
                     "周日开会，提前十分钟提醒我", "Wake me up on Sundays at 8 am"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_timer(text, now=self.now)

    def test_clock_and_weekday_matrix(self):
        """Compare both timestamps to a calendar oracle independent of the parser."""
        def check(text, target, lead_minutes=0):
            with self.subTest(text=text):
                timer = parse_timer(text, now=self.now)
                self.assertEqual(timer['target_utc'], int(target.timestamp()))
                self.assertEqual(timer['due_utc'], int(target.timestamp()) - 60 * lead_minutes)

        for hour in range(24):
            for minute in (0, 5, 15, 30, 45, 56):
                target = self.now.replace(hour=hour, minute=minute, second=0)
                if target <= self.now:
                    target += timedelta(days=1)
                twelve = f"{hour % 12 or 12}:{minute:02d}" + ('pm' if hour >= 12 else 'am')
                for text in (f"设置一个{twelve}的闹钟", f"set an alarm for {twelve}",
                             f"alarm at {hour:02}:{minute:02}", f"设个{hour:02}：{minute:02}的闹钟"):
                    check(text, target)
        for i, day in enumerate("一二三四五六日"):
            target = self.now.replace(hour=18, minute=0, second=0) + timedelta(days=(i-self.now.weekday()) % 7)
            weekday = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()[i]
            for n in (5, 10, 15, 30):
                for text in (f"我有一个周{day}晚上6点的会议，开会前{n}分钟提醒我",
                             f"我在星期{day}下午六点有会，请提前{n}分钟提醒我",
                             f"I have a meeting on {weekday} at 6pm, remind me {n} minutes before",
                             f"Please remind me {n} minutes before my meeting at six on {weekday} evening"):
                    check(text, target, n)

    def test_no_action_for_quoted_negated_or_ambiguous_prompts(self):
        for prompt in ("他说十秒后提醒我", "如果明天八点叫我会怎么样", "请不要帮我设置五分钟的闹钟",
                       "不要取消计时器", "为什么你不提醒我", "Don't remind me in ten minutes", "I said remind me in five minutes",
                       'Translate "wake me in one minute"', "How to set a timer for 10 seconds?", "I should set a timer"):
            with self.subTest(prompt=prompt):
                self.assertIsNone(parse_reminder_control(prompt))
                self.assertIsNone(parse_timer(prompt, now=self.now))
        for prompt in ("定时十或二十分钟", "帮我定个闹钟", "明天提醒我", "每天早上八点叫我",
                       "设置倒计时1:30", "Set a timer for 1:30", "计时一分二十", "计时15分30",
                       "倒计时5分钟然后再10秒", "八点二十秒提醒我",
                       "明天8点25分30秒叫我", "计时十分钟，不，十五分钟", "set a timer for one minute and thirty",
                       "set a timer for one hundred and twenty seconds", "set a timer for ten minutes no fifteen minutes",
                       "wake me at five past eight tomorrow morning", "set an alarm for 7 pm tomorrow morning",
                       "六点和七点分别叫我", "设置一个明早七点左右的闹钟", "set an alarm for 7 am and 9 am",
                       "set an alarm for 7 or 8 am", "Set a timer for 8 days", "wake me every Monday at 7 am"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                parse_timer(prompt, now=self.now)
