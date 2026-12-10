"""Synthetic foreground pages, with no network, real browsing, or device access."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock, patch

from data_fusion.focus_content import LivePageContent, TaskRelevance
from data_fusion.focus_decision import TaskProfile, UNKNOWN, UNRELATED, WORK
from data_fusion.focus_evidence import Evidence


class PageTopicTests(TestCase):
    def setUp(self):
        self.enterContext(patch('data_fusion.focus_content.Timer'))
        self.pages = LivePageContent()
        self.stamp = datetime(2026, 12, 12, tzinfo=timezone.utc)
        self.goal = '开发学习机器人'

    def page(self, title, body='', *, host='portal.example', status='ok'):
        self.stamp += timedelta(seconds=1)
        key = self.stamp.isoformat()
        self.pages(dict(timestamp_utc=key, source='browser', app_process='chrome.exe',
                        activity_surface='main_tab', domain=host, activity_title=title,
                        event_type='activated'), body)
        return Evidence(key, 'browser', self.stamp, self.stamp, 'browser_event',
                        dict(process='chrome.exe', surface='main_tab', event='activated',
                             status=status, domain=host, title=title))

    def test_store_identity_and_goal_exceptions(self):
        resolve = TaskRelevance(self.goal, self.pages)
        for host in ('joybuy.co.uk', 'www.joybuy.co.uk', 'www.joybuy.com', 'item.jd.com',
                     'store.steampowered.com', 'steamcommunity.com'):
            self.assertEqual(resolve(self.page('Home', host=host), UNKNOWN), UNRELATED)
        for host in ('notjoybuy.co.uk', 'joybuy.co.uk.example.org', 'portal.example'):
            self.assertEqual(resolve(self.page('Steam and Joybuy', host=host), UNKNOWN), UNKNOWN)
        shop = self.page('Kettle | Joybuy', 'Recommended ESP32', host='www.joybuy.co.uk')
        self.assertEqual(resolve(shop, UNKNOWN), UNRELATED)
        self.assertEqual(resolve(shop, WORK), WORK)
        self.assertEqual(resolve(self.page('ESP32 servo | Joybuy', host='www.joybuy.co.uk'), UNKNOWN), WORK)
        self.assertEqual(resolve(self.page('Home', 'ESP32 servo', host='www.joybuy.co.uk'), UNKNOWN), WORK)
        self.assertEqual(resolve(self.page('Home', host='joybuy.com', status='unknown'), UNKNOWN), UNKNOWN)
        for goal in ('采购配件', 'Compare prices', 'Study e-commerce'):
            self.assertEqual(TaskRelevance(goal, None)(shop, UNKNOWN), UNKNOWN)

    def test_steam_requires_foreground_app_and_phone_names_are_exact(self):
        resolve = TaskRelevance(self.goal, None)
        def window(process, surface='application'):
            return Evidence('pc', 'pc', self.stamp, self.stamp, 'pc',
                            dict(process=process, surface=surface, title='', status='ok'))
        for process in ('Steam.exe', 'steamwebhelper.exe'):
            self.assertEqual(resolve(window(process), UNKNOWN), UNRELATED)
            for goal in ('开发游戏', 'Test Steamworks integration', 'Make a game'):
                self.assertEqual(TaskRelevance(goal, None)(window(process), UNKNOWN), UNKNOWN)
        self.assertEqual(resolve(window('steamservice.exe'), UNKNOWN), UNKNOWN)
        self.assertEqual(resolve(window('steam.exe', 'background'), UNKNOWN), UNKNOWN)
        for app in ('Steam', 'Steam Mobile', 'Joybuy', '京东'):
            self.assertEqual(resolve.phone_category(app), UNRELATED)
        self.assertEqual(resolve.phone_category('Steam Notes'), UNKNOWN)
        self.assertEqual(TaskRelevance('比价', None).phone_category('Joybuy'), UNKNOWN)

    def test_free_form_task_compares_the_same_page_against_each_goal(self):
        page = self.page('Autumn migration', 'Field observations of migratory birds')
        review = Mock(return_value=UNRELATED)
        for goal, expected in [('Map autumn migration', WORK), ('Organise invoices', UNRELATED)]:
            with self.subTest(goal=goal):
                resolve = TaskRelevance(goal, self.pages, review=review)
                self.assertEqual(resolve(page, UNKNOWN), expected)
        review.assert_called_once_with('Organise invoices', 'browser', 'Autumn migration',
                                       'Field observations of migratory birds')

    def test_feed_home_and_specific_lesson_are_separate_activities(self):
        reviewer = Mock(return_value=UNKNOWN)
        resolve = TaskRelevance(self.goal, self.pages, topic_review=reviewer)
        for host, title in [('www.youtube.com', 'YouTube'), ('m.youtube.com', '(32) YouTube'),
                            ('bilibili.com', 'Home - bilibili'), ('feed.example', 'For You'),
                            ('unseen.example', '推荐视频'), ('twitch.tv', 'Twitch')]:
            with self.subTest(host=host):
                item = self.page(title, 'Recommended next: Arduino projects', host=host)
                self.assertEqual(resolve(item, UNKNOWN), UNRELATED)
        self.assertEqual(resolve(self.page('Servo wiring - YouTube', host='www.youtube.com'), UNKNOWN), WORK)
        self.assertEqual(resolve(self.page('YouTube', host='www.youtube.com'), WORK), WORK)
        self.assertEqual(resolve(self.page('New tab', host='www.youtube.com'), UNKNOWN), UNKNOWN)
        reviewer.assert_not_called()
        page = self.page('Field notes - YouTube', 'Up next: Arduino', host='www.youtube.com')
        self.assertEqual(resolve(page, UNKNOWN), UNKNOWN)
        reviewer.assert_called_once()
        for goal in ('Research YouTube', '分析社交媒体', 'Video editing'):
            self.assertEqual(TaskRelevance(goal, self.pages)(
                self.page('YouTube', host='www.youtube.com'), UNKNOWN), UNKNOWN)

    def test_unseen_brand_routes_to_semantics_instead_of_a_domain_rule(self):
        review = Mock(return_value=UNRELATED)
        resolve = TaskRelevance(self.goal, self.pages, topic_review=review)
        self.assertEqual(resolve(self.page('Eclipsemart', host='eclipsemart.example'), UNKNOWN), UNRELATED)
        self.assertEqual(review.call_args.args[1].name, 'eclipsemart.example')
        review.return_value = UNKNOWN
        self.assertEqual(resolve(self.page('YouTube', host='youtube.com.example.org'), UNKNOWN), UNKNOWN)
        self.assertEqual(resolve(self.page('My YouTube Review', host='research.example'), UNKNOWN), UNKNOWN)
        self.assertEqual(review.call_count, 3)
        self.assertEqual(resolve(self.page('New Tab'), UNKNOWN), UNKNOWN)
        self.assertEqual(review.call_count, 3)

    def test_general_work_domain_does_not_approve_unrelated_subjects(self):
        profile = TaskProfile.from_dict(dict(task_id='robot', goal=self.goal,
                                             work_browser=[dict(domain='portal.example')]))
        review = Mock(return_value=UNRELATED)
        profile = replace(profile, content_resolver=TaskRelevance(self.goal, self.pages, review=review))
        self.assertEqual(profile.desktop_relation(self.page('ESP32 pinout')), WORK)
        review.assert_not_called()
        page = self.page('The causes of the French Revolution', 'An essay on taxation in 1789')
        self.assertEqual(profile.match('browser', page.values['domain']), WORK)
        self.assertEqual(profile.desktop_relation(page), UNRELATED)
        review.assert_called_once_with(self.goal, 'browser', page.values['title'], 'An essay on taxation in 1789')
        self.assertEqual(profile.desktop_relation(self.page('Arduino development guide')), WORK)

    def test_distinct_distractions_on_general_sites_need_no_model_guess(self):
        review = Mock(return_value=WORK)
        resolve = TaskRelevance(self.goal, self.pages, review=review)
        for title in ['buy shoes with free shipping', '篮球赛直播', '限时秒杀', 'Gameplay walkthrough']:
            with self.subTest(title=title):
                page = self.page(title, 'Recommended next: ESP32 projects')
                self.assertEqual(resolve(page, WORK), UNRELATED)
        review.assert_not_called()

    def test_shopping_for_task_components_still_counts_as_work(self):
        resolve = TaskRelevance(self.goal, self.pages)
        page = self.page('Buy ESP32 development board with free shipping', '限时秒杀', host='shop.example')
        self.assertEqual(resolve(page, UNKNOWN), WORK)

    def test_explicit_work_title_exception_is_limited_to_selected_page(self):
        profile = TaskProfile.from_dict(dict(task_id='robot', goal=self.goal, work_browser=[
            dict(domain='portal.example', title_contains='篮球赛直播延迟测试')]))
        resolve = TaskRelevance(self.goal, self.pages)
        profile = replace(profile, content_resolver=resolve)
        self.assertEqual(profile.desktop_relation(self.page('篮球赛直播延迟测试', '体育赛事')), WORK)
        self.assertEqual(profile.desktop_relation(self.page('篮球赛直播', '体育赛事')), UNRELATED)

    def test_empty_or_unverified_page_cannot_reuse_a_previous_excerpt(self):
        review = Mock(return_value=UNRELATED)
        resolve = TaskRelevance(self.goal, self.pages, review=review)
        self.assertEqual(resolve(self.page('Home', 'ESP32 pinout and wiring'), UNKNOWN), WORK)
        self.assertEqual(resolve(self.page('Home'), UNKNOWN), UNKNOWN)
        self.assertEqual(resolve(self.page('Basketball tournament', status='unknown'), WORK), UNKNOWN)
        review.assert_not_called()
