import unittest

from data_fusion.loopy_reminder_text import chat_event_label, event_label, event_message


class LoopyReminderTextTest(unittest.TestCase):
    def test_named_alarm_preserves_what_to_announce(self):
        for request, label in (
            ("帮我设个明天下午三点的闹钟提醒我交报告", "交报告"),
            ("设置明天八点的闹钟去取快递", "取快递"),
            ("设个闹钟，明天早上七点去上课", "上课"),
            ("帮我定一个明天早上八点交实验报告的闹铃", "交实验报告"),
            ("明天下午三点开会，记得设个闹钟", "开会"),
            ("明天要交报告，设个上午八点的闹钟", "交报告"),
            ("设个闹钟，明天下午三点调试机器人", "调试机器人"),
        ):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="zh-CN"), label)
                self.assertIn(label, event_message(label, 0, "zh-CN"))
        for request, label in (
            ("Set an alarm at 5 pm to submit my report", "submit my report"),
            ("Please set me an alarm tomorrow at eight am to call Mum.", "call Mum"),
            ("Set an alarm for my team meeting at 9 am on Monday.", "team meeting"),
            ("Set an alarm for 5 pm to remind me to collect the parcel", "collect the parcel"),
        ):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="en-GB"), label)

    def test_clock_only_alarm_never_names_an_event(self):
        for request in ("设置一个4:56pm的闹钟", "设一个4点56分pm的闹钟", "把闹钟调到下午四点五十六分",
                        "设个闹钟，明天早上七点", "我想设置一下闹铃，明天八点", "请设一个明早7点的闹钟",
                        "你能不能帮我设一个闹钟，定在明天上午九点"):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="zh-CN"), "")
        for request in ("Set an alarm for tomorrow at 8 am.", "Set me an alarm to go off at 6 pm.",
                        "Could you set an alarm clock for 7 am tomorrow?", "Please set a 4:56 pm alarm",
                        "Can I have an alarm for 4:56 pm?", "Loopy, alarm at noon.", "Can I set an alarm for 9am?",
                        "Set an alarm for 7 am on the 13th of December"):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="en-US"), "")

    def test_reminder_after_spoken_event(self):
        for text in (
            "明天下午三点开会，别忘了提醒我",
            "我明天下午三点开会，记得提醒一下",
            "明天下午三点开会，帮我设个提醒",
            "明天下午三点开会你提醒下我",
            "我明天下午三点开会，到时候给我提个醒",
            "我明天下午三点开会，别忘记提前十分钟提醒我哦。",
        ):
            with self.subTest(text=text):
                self.assertEqual(chat_event_label(text, "zh-CN"), "开会")
                self.assertEqual(event_label(text, language="zh-CN"), "开会")

    def test_chinese_schedule_statements(self):
        for text, label in (
            ("对了，我周日晚上六点有个组会", "组会"),
            ("我今天下午五点二十要开会，提前一分钟提醒一下", "开会"),
            ("明早八点得起床", "起床"),
            ("我下午三点要去图书馆还书", "去图书馆还书"),
            ("我今晚六点有场面试", "面试"),
            ("我的项目会议明天下午三点半开始", "项目会议"),
            ("Loopy，我们周四上午10点还要交报告。", "交报告"),
            ("明天四点我要还书", "还书"),
            ("我明早九点有课", "上课"),
        ):
            with self.subTest(text=text):
                self.assertEqual(chat_event_label(text, "zh-CN"), label)

    def test_english_schedule_statements(self):
        for text, label in (
            ("By the way, I have a team meeting on Sunday at 6 pm", "team meeting"),
            ("I need to call Mum at four fifty six pm", "call Mum"),
            ("My lecture starts at 10 am tomorrow", "lecture"),
            ("I'm due to meet Jamie at 3 pm.", "meet Jamie"),
            ("I should take my medication at 7 pm.", "take my medication"),
            ("I've got an appointment tomorrow morning at 8:30.", "appointment"),
            ("I have to submit my report at five oh five pm", "submit my report"),
            ("My dentist appointment is scheduled for 9 am on Monday", "dentist appointment"),
            ("I have a team meeting at 6 pm on Sunday, remind me ten minutes before", "team meeting"),
        ):
            with self.subTest(text=text):
                self.assertEqual(chat_event_label(text, language="en-GB"), label)

    def test_no_specific_event_in_chat(self):
        for text in ("明天上午八点", "我下午两点有点事", "我有个事情", "我可能明早8点去上课", "我周日晚上六点有空吗？",
                     "我下午三点有事要做", "我今天下午五点要做点事情", "明天六点有课？"):
            with self.subTest(text=text):
                self.assertEqual(chat_event_label(text, "zh-CN"), "")
        for text in ("Tomorrow at noon.", "I've got something at 8 am.", "I need to do that at nine pm",
                     "I have no plans on Monday", "Is my lecture at 10 am?"):
            with self.subTest(text=text):
                self.assertEqual(chat_event_label(text, "en-GB"), "")

    def test_chinese_event_on_either_side_of_time(self):
        for request, expected in (
            ("我有一个周日晚上6点的会议，开会前十分钟提醒我", "会议"),
            ("我周日晚上6点有项目组会，提前10分钟提醒我", "项目组会"),
            ("明天上午九点提醒我交报告", "交报告"),
            ("请提醒我周日下午五点半去买菜", "买菜"),
            ("提醒我在周日晚上六点开会，提前十分钟", "开会"),
            ("我周日晚上六点有个小组会议，请提前10分钟通知我", "小组会议"),
            ("帮我设一个明天下午三点交报告的提醒", "交报告"),
            ("请帮我设置一个明天4：56pm交报告的提醒。", "交报告"),
            ("提醒我明天上午九点交报告", "交报告"),
            ("明天上午九点开会，提前半小时提醒我", "开会"),
            ("Loopy，五分钟后提醒我关烤箱", "关烤箱"),
            ("提醒我十五分钟后关烤箱", "关烤箱"),
            ("我周日晚上6点有项目会议，帮我提前10分钟提醒我", "项目会议"),
            ("周日晚上6点项目会议前十分钟提醒我", "项目会议"),
            ("我明天上午九点有一场面试，请提前10分钟提醒我", "面试"),
        ):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="zh-CN"), expected)

    def test_english_event_on_either_side_of_time(self):
        for request, expected in (
            ("remind me to submit my report tomorrow at 9 am", "submit my report"),
            ("remind me to call Mum at five oh five pm on Sunday", "call Mum"),
            ("Remind me to call Mum at quarter to five pm on Sunday", "call Mum"),
            ("I have a team meeting at 6 pm on Sunday, remind me ten minutes before", "team meeting"),
            ("remind me 10 minutes before my meeting at 6 pm on Sunday", "meeting"),
            ("Remind me to call Mum in 20 minutes.", "call Mum"),
            ("Remind me in 20 minutes to call Mum.", "call Mum"),
            ("I need a reminder to collect the parcel tomorrow at 2 pm.", "collect the parcel"),
            ("Give me a reminder for my dentist appointment on Sunday at 9 am.", "dentist appointment"),
            ("Hey Loopy, remind me to bring my laptop tomorrow morning at seven thirty.", "bring my laptop"),
            ("I have an interview on Friday at 16:00, please remind me 15 minutes early.", "interview"),
        ):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="en-GB"), expected)

    def test_no_event(self):
        for request in ("明早八点叫我", "设置一个7点半的闹钟", "5分钟之后提醒我", "明天晚上八点提醒我", "倒计时十五秒",
                        "设置一个4：56pm的闹钟", "明天4：56pm提醒我", "帮我设一个明天下午三点的提醒", "你能帮我晚上九点提醒我吗"):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="zh-CN"), "")
        for request in ("Set an alarm for 7 am.", "Wake me up tomorrow at eight.", "Set a 5 minute timer",
                        "Remind me tomorrow at 8 am", "Remind me in an hour",
                        "Would you please remind me at five oh five pm on Sunday?",
                        "Help me set a reminder for tomorrow at 9 am.",
                        "I'd like you to remind me in fifteen minutes."):
            with self.subTest(request=request):
                self.assertEqual(event_label(request, language="en-US"), "")

    def test_messages_and_firmware_bounds(self):
        label = event_label("明天上午九点提醒我" + "看报告" * 40, language="zh-CN")
        self.assertLessEqual(len(label.encode("utf-8")), 127)
        self.assertNotIn("\ufffd", label)
        self.assertEqual(event_message("", 0, "en-US"), "")
        self.assertIn("10分钟后有项目组会", event_message("项目组会", 600, "zh-CN"))
        self.assertIn("交报告", event_message("交报告", 0, "zh-CN"))
        self.assertEqual(event_message("team meeting", 600, "en-GB"), "Your team meeting is in 10 minutes.")
        self.assertIn("submit your report", event_message("submit my report", 0, "en-US"))
