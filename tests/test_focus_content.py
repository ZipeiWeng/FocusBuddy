"""Synthetic foreground observations only. No browser, model, or network required."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import Mock, patch

from data_collection.PC.unified_activity import make_browser_record
from data_fusion.focus_content import LivePageContent, TaskRelevance
from data_fusion.focus_decision import UNKNOWN, UNRELATED, WORK, TaskProfile
from data_fusion.focus_evidence import Evidence
from data_fusion.loopy_bridge import profile_for_task


START = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def event(seconds=0, title='Lesson 1', kind='updated', **changes):
    raw = dict(browser='chrome', domain='example.org', page_title=title, event_type=kind,
               event_at_utc=(START + timedelta(seconds=seconds)).isoformat())
    return make_browser_record(dict(raw, **changes))


def browser(record, **changes):
    stamp = datetime.fromisoformat(record['timestamp_utc'])
    values = dict(process=record['app_process'], domain=record['domain'], title=record['activity_title'],
                  event=record['event_type'], surface=record['activity_surface'], status='ok')
    return Evidence('test', 'browser', stamp, stamp, 'browser_event', dict(values, **changes))


class LivePageContentTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.timer = self.enterContext(patch('data_fusion.focus_content.Timer'))
        self.pages = LivePageContent(clock=lambda: self.now)
        self.first = event()
        self.pages(self.first, 'Synthetic excerpt')

    def test_exact_join_only(self):
        self.assertEqual(self.pages.text(browser(self.first)), 'Synthetic excerpt')
        for changes in [dict(status='unknown'), dict(surface='sidebar'), dict(title='Lesson 2'),
                        dict(domain='other.org'), dict(process='firefox.exe'), dict(event='activated')]:
            with self.subTest(changes=changes):
                self.assertEqual(self.pages.text(browser(self.first, **changes)), '')
        self.assertEqual(self.pages.text(browser(event(1))), '')
        self.assertEqual(self.pages.text(replace(browser(self.first), source='pc')), '')
        self.assertNotIn('Synthetic excerpt', repr(self.first))

    def test_only_matching_heartbeats_keep_the_page_alive(self):
        for second in range(5, 41, 5):
            self.now = second
            beat = event(second, kind='heartbeat')
            self.pages(beat, '')
            self.assertEqual(self.pages.text(browser(beat)), 'Synthetic excerpt')
        self.now += 15
        self.assertEqual(self.pages.text(browser(beat)), '')
        self.pages(event(55, kind='heartbeat'), '')
        self.assertEqual(self.pages.text(browser(event(55, kind='heartbeat'))), '')

    def test_timer_discards_text_even_after_receiver_stops(self):
        self.now = 15
        self.timer.call_args.args[1]()
        self.assertFalse(self.pages._text)
        self.assertIsNone(self.pages._page)

    def test_boundaries_end_a_page_even_when_the_title_is_reused(self):
        for boundary in [event(1, kind='page_unfocused'), event(1, kind='focus_unverified'),
                         event(1, kind='sidebar_activity'), event(1, kind='activated'),
                         event(1, kind='updated'), event(1, 'Lesson 2', 'heartbeat'),
                         event(1, kind='heartbeat', browser='firefox'), event(1, kind='heartbeat', domain='b.org'),
                         event(23, kind='heartbeat'), event(0, title='Contested'), {}]:
            with self.subTest(boundary=boundary):
                pages = LivePageContent()
                pages(self.first, 'Original')
                pages(boundary, '')
                self.assertEqual(pages.text(browser(self.first)), '')
                beat = event(24, kind='heartbeat')
                pages(beat, '')
                self.assertEqual(pages.text(browser(beat)), '')

    def test_new_text_cannot_be_used_for_an_older_observation(self):
        newer = event(2)
        self.pages(newer, 'New text')
        self.pages(event(1), 'Late text')
        self.assertEqual(self.pages.text(browser(self.first)), '')
        self.assertEqual(self.pages.text(browser(newer)), 'New text')
        self.pages.clear()
        self.assertEqual(self.pages.text(browser(newer)), '')

    def test_revocation_rejects_a_still_in_flight_capture(self):
        self.pages.clear(before=START + timedelta(seconds=2))
        self.pages(event(1), 'Captured before revocation')
        beat = event(3, kind='heartbeat')
        self.pages(beat, '')
        self.assertEqual(self.pages.text(browser(beat)), '')
        self.pages(event(4), 'Newly authorized')
        self.assertEqual(self.pages.text(browser(event(4))), 'Newly authorized')


class TaskRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('data_fusion.focus_content.Timer'))
        self.pages = LivePageContent()
        self.goal = '开发一个学习机器人'
        self.resolve = TaskRelevance(self.goal, self.pages)

    def test_streaming_foreground_is_not_lost_for_untemplated_goals(self):
        goal = 'Organise invoices'
        review = Mock(return_value=WORK)
        profile = profile_for_task(TaskProfile('demo'), goal)
        profile = replace(profile, content_resolver=TaskRelevance(goal, self.pages, review))
        self.assertFalse(profile.browser)
        for domain, title in [('www.kubb.tv', 'iYifan'), ('iyf.tv', 'Home'),
                              ('www.netflix.com', 'Netflix'), ('netflix.com', '')]:
            with self.subTest(domain=domain):
                page = event(title=title, domain=domain, kind='activated')
                self.pages(page, 'Recommended programme about invoices')
                self.assertEqual(profile.desktop_relation(browser(page)), UNRELATED)
        review.assert_not_called()

    def test_streaming_rule_respects_host_boundaries_and_missing_focus(self):
        page = event(title='Netflix', domain='netflix.com')
        for changes in [dict(domain='notnetflix.com'), dict(domain='netflix.com.example.org'),
                        dict(surface='sidebar'), dict(status='unknown')]:
            with self.subTest(changes=changes):
                self.assertEqual(self.resolve(browser(page, **changes), UNKNOWN), UNKNOWN)

    def test_streaming_research_and_explicit_task_allowances(self):
        page = browser(event(title='Netflix', domain='www.netflix.com'))
        for goal in ['写奈飞报告', '写影视分析报告', 'Study Netflix', 'Research documentaries']:
            with self.subTest(goal=goal):
                profile = profile_for_task(TaskProfile('demo'), goal)
                profile = replace(profile, content_resolver=TaskRelevance(goal, None))
                self.assertNotEqual(profile.desktop_relation(page), UNRELATED)
        for rule in [dict(domain='netflix.com'), dict(domain='netflix.com', title_contains='Netflix')]:
            profile = TaskProfile.from_dict(dict(task_id='explicit', work_browser=[rule]))
            self.assertEqual(replace(profile, content_resolver=self.resolve).desktop_relation(page), WORK)

    def test_mixed_content_on_one_site_and_mixed_languages(self):
        for title, relation in [('ESP32开发入门', WORK), ('Servo wiring tutorial', WORK),
                                ('Arduino for beginners', WORK), ('游戏直播', UNRELATED),
                                ('Game stream highlights', UNRELATED), ('Gameplay walkthrough', UNRELATED),
                                ('Robot gameplay', UNKNOWN), ('Another tutorial', UNKNOWN)]:
            with self.subTest(title=title):
                self.assertEqual(self.resolve(browser(event(title=title)), UNKNOWN), relation)
        self.assertEqual(TaskRelevance('Study calculus', self.pages)(
            browser(event(title='微积分第一课')), UNKNOWN), WORK)
        self.assertEqual(TaskRelevance('Write a report on photosynthesis', self.pages)(
            browser(event(title='Photosynthesis explained')), UNKNOWN), WORK)
        self.assertEqual(TaskRelevance('游戏设计', self.pages)(
            browser(event(title='Gameplay walkthrough')), UNKNOWN), UNKNOWN)

    def test_body_fills_a_generic_title_but_does_not_override_a_specific_title(self):
        page = event()
        self.pages(page, 'ESP32 peripheral programming')
        self.assertEqual(self.resolve(browser(page), UNKNOWN), WORK)
        self.assertNotIn('ESP32', repr(browser(page)))
        switched = event(1, 'Gameplay walkthrough')
        self.pages(switched, 'recommended next: ESP32 programming')
        self.assertEqual(self.resolve(browser(switched), WORK), UNRELATED)
        self.assertEqual(self.resolve(browser(page), UNKNOWN), UNKNOWN)

    def test_pc_titles_and_unverified_observations(self):
        pc = Evidence('p', 'pc', START, START, 'pc_sample', dict(status='ok', process='editor.exe',
                      surface='application', title='esp32_driver.cpp - Editor'))
        self.assertEqual(self.resolve(pc, UNKNOWN), WORK)
        self.assertEqual(self.resolve(replace(pc, values=dict(pc.values, surface='browser_window')), WORK), UNKNOWN)
        self.assertEqual(self.resolve(browser(event(title='ESP32'), status='unknown'), WORK), UNKNOWN)

    def test_explicit_title_rule_has_priority_over_content(self):
        profile = TaskProfile.from_dict(dict(task_id='demo', goal=self.goal, work_browser=[
            dict(domain='example.org', title_contains='Gameplay walkthrough')]))
        profile = replace(profile, content_resolver=self.resolve)
        self.assertEqual(profile.desktop_relation(browser(event(title='Gameplay walkthrough'))), WORK)

    def test_existing_timeline_can_use_only_titles(self):
        resolve = TaskRelevance(self.goal, None)
        self.assertEqual(resolve(browser(event(title='ESP32 demo')), UNKNOWN), WORK)
        self.assertEqual(resolve(browser(event(title='Other demo')), UNKNOWN), UNKNOWN)

    def test_ask_local_reviewer_only_when_meaningful_and_unresolved(self):
        review = Mock(return_value=WORK)
        resolve = TaskRelevance(self.goal, self.pages, review)
        for title in ['', 'Example', 'New Tab', '加载中', 'Chat (Firefox sidebar)']:
            self.assertEqual(resolve(browser(event(title=title)), UNKNOWN), UNKNOWN)
        self.assertEqual(resolve(browser(event(title='ESP32 tutorial')), UNKNOWN), WORK)
        self.assertEqual(resolve(browser(event(title='Game livestream')), UNKNOWN), UNRELATED)
        page = event(title='Acoustic feedback')
        self.assertEqual(resolve(browser(page), WORK), WORK)
        review.assert_not_called()
        self.pages(page, 'Prevent microphone echoes')
        self.assertEqual(resolve(browser(page), UNKNOWN), WORK)
        review.assert_called_once_with(self.goal, 'browser', 'Acoustic feedback', 'Prevent microphone echoes')
        review.return_value = 'unsupported'
        self.assertEqual(resolve(browser(page), UNKNOWN), UNKNOWN)
        review.side_effect = RuntimeError
        self.assertEqual(resolve(browser(page), UNKNOWN), UNKNOWN)
