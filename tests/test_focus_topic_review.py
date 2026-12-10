"""Artificial foreground events, no network or device access."""
from argparse import Namespace
from contextlib import redirect_stderr
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from data_fusion.focus_content import LivePageContent, TaskRelevance, Page, Topic
from data_fusion.focus_decision import UNKNOWN, UNRELATED, WORK, TaskProfile
from data_fusion.focus_evidence import Evidence
from data_fusion.focus_live import LiveFocus
from data_fusion.focus_topic_review import RESERVE, TopicCloud, _payload, configured_cloud
from data_fusion.loopy_bridge import InteractionEvidence
from data_fusion.loopy_focus_policy import LocalReview
from scripts.run_loopy import _FOCUS_DEMO_CONFIG
from scripts.start_loopy_system import _args

START = datetime(2026, 12, 12, tzinfo=timezone.utc)
GOAL = 'Organise invoices'


def event(source, t=1, **values):
    at = START + timedelta(seconds=t)
    return Evidence(f'{source}-{t}', source, at, at, source, {'status': 'ok', **values})


def response(label='unrelated'):
    return dict(status='completed', usage=dict(input_tokens=153, output_tokens=11),
                output=[dict(type='message', content=[dict(type='output_text',
                        text=json.dumps({'relation': label}))])])


class TopicReviewTests(TestCase):
    def setUp(self):
        self.enterContext(patch('data_fusion.focus_content.Timer'))
        self.pages = LivePageContent()
        self.work = InteractionEvidence(focus_demo=True, pages=self.pages)
        self.transport = Mock(return_value=response())
        self.log = Mock()
        self.review = LocalReview(None)
        self.cloud = self.review.cloud = TopicCloud(self.transport, scope='all', max_usd='0.10', log=self.log)
        self.addCleanup(self.review.close)
        self.profile = TaskProfile('demo', goal=GOAL, content_resolver=TaskRelevance(
            GOAL, self.pages, topic_review=self.review.topic))
        self.live = LiveFocus(self.profile, start_utc=START, incremental=True,
                              config=replace(_FOCUS_DEMO_CONFIG, adaptive_devices=True))

    def browser(self, t=1, route='a', title='Plant propagation handbook', kind='activated'):
        tab = event('browser', t, process='chrome.exe', surface='main_tab', event=kind,
                    title=title, domain='portal.example')
        self.pages(dict(timestamp_utc=tab.observed_at.isoformat(), source='browser',
                        activity_surface='main_tab', app_process='chrome.exe', activity_title=title,
                        domain='portal.example', event_type=kind), 'Local metadata',
                   route=route * 64 if route else None, visible='Cuttings from roses')
        return [tab, event('pc', t, process='chrome.exe', surface='browser_window', idle_seconds=0)]

    def observe(self, *items):
        now = items[0].observed_at
        camera = event('camera', (now - START).total_seconds(), present=True)
        self.work.ingest([*items, camera], now)
        self.live.ingest([*items, camera], received_utc=now)
        self.live.advance(now)
        return self.live.preview(now)

    def finish(self):
        self.cloud.pending[3].result(timeout=2)
        self.assertTrue(self.cloud.poll())

    def test_store_fronts_need_no_model_or_cloud_even_without_window_title(self):
        self.review.review = Mock(return_value=WORK)
        for t in range(1, 8):
            if t < 4:
                items = [event('pc', t, process='steamwebhelper.exe', surface='application',
                               title='', idle_seconds=0)]
            else:
                items = [event('browser', t, process='chrome.exe', surface='main_tab',
                               event='activated' if t == 4 else 'heartbeat',
                               title='Joybuy UK', domain='www.joybuy.co.uk'),
                         event('pc', t, process='chrome.exe', surface='browser_window', idle_seconds=0)]
            row = self.observe(*items)
            self.assertEqual(row['relation'], UNRELATED)
            self.cloud.consider(row, self.work, self.pages, GOAL)
        self.review.review.assert_not_called()
        self.transport.assert_not_called()

    def test_only_domain_field_accepts_a_valid_www_host(self):
        topic = Topic('browser', 'www.portal.example', 'Public article', Page(route='a' * 64))
        wire = _payload(GOAL, topic, 'web')
        self.assertEqual(json.loads(wire['input'])['domain'], 'portal.example')
        for name in ('www.portal.example/a', 'www.example', 'www.127.0.0.1', '127.0.0.1',
                     'www.portal.example?user', 'www.example@evil.org'):
            self.assertIsNone(_payload(GOAL, replace(topic, name=name), 'web'))
        self.assertIsNone(_payload('Visit www.example.org', topic, 'web'))
        self.assertIsNone(_payload(GOAL, replace(topic, title='www.example.org'), 'web'))
        page = replace(topic.page, visible='www.example.org')
        self.assertIsNone(_payload(GOAL, replace(topic, page=page), 'web'))

    def test_browser_local_abstention_then_async_result_no_retroactive_vote(self):
        unblock = Event()
        self.review.review = Mock(side_effect=lambda *args: UNKNOWN if unblock.wait(3) else WORK)
        items = self.browser()
        row = self.observe(*items)
        self.assertEqual(row['relation'], UNKNOWN)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.transport.assert_not_called()
        unblock.set()
        self.review.pending[1].result(timeout=2)
        row = self.live.preview(items[0].observed_at)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.finish()
        self.assertEqual(row['relation'], UNKNOWN)
        self.assertEqual(self.live.preview(items[0].observed_at)['relation'], UNRELATED)
        self.assertEqual(self.live.advance(START + timedelta(seconds=2))[0]['unrelated_streak_windows'], 1)
        self.assertEqual(self.transport.call_count, 1)
        wire, = self.transport.call_args.args
        self.assertEqual(json.loads(wire['input']), dict(source='browser', task=GOAL, domain='portal.example',
                         title='Plant propagation handbook', visible='Cuttings from roses'))
        self.assertFalse(wire['store'])
        self.assertNotIn('Plant', str(self.log.mock_calls))
        self.assertLess(self.cloud.spent, RESERVE)

    def delayed_local_result(self, result, *items):
        unblock = Event()
        self.review.review = Mock(side_effect=lambda *args: result if unblock.wait(3) else UNKNOWN)
        try:
            row = self.observe(*items)
        finally:
            unblock.set()
        self.assertEqual(row['relation'], UNKNOWN)
        self.review.pending[1].result(timeout=2)
        return self.review.poll()

    def test_unknown_service_weak_work_guess_can_be_corrected_in_same_window(self):
        self.assertTrue(self.delayed_local_result(WORK, *self.browser(title='Portal')))
        self.assertFalse(self.review.poll())
        now = START + timedelta(seconds=1.3)
        row = self.live.preview(now)
        self.assertEqual(row['relation'], UNKNOWN)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.cloud.pending[3].result(timeout=2)
        ready = (self.review.poll(), self.cloud.poll())
        row = self.live.preview(now)
        self.assertEqual(row['relation'], UNRELATED)
        self.assertTrue(self.review.ready_for(ready, GOAL, row, self.work, self.pages))
        self.assertFalse(self.review.ready_for(ready, 'New goal', row, self.work, self.pages))
        self.assertIsNone(self.work.focus_change(row, set(), 'present', None))
        self.assertEqual(self.work.focus_change(row, set(), 'present', None, reviewed=True)[0], 'unrelated')
        self.assertIsNone(self.work.focus_change(row, set(), 'absent', None, reviewed=True))
        new = self.observe(*self.browser(1.6, route='b', title='Invoices'))
        self.assertEqual(new['relation'], WORK)
        self.assertFalse(self.review.ready_for(ready, GOAL, new, self.work, self.pages))
        self.transport.assert_called_once()

    def test_brand_only_abstention_and_private_pages_do_not_turn_into_warnings(self):
        self.transport.return_value = response('unknown')
        self.delayed_local_result(UNRELATED, *self.browser(title='Portal'))
        row = self.live.preview(START + timedelta(seconds=1.3))
        self.assertEqual(row['relation'], UNKNOWN)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.finish()
        self.assertEqual(self.live.preview(START + timedelta(seconds=1.4))['relation'], UNKNOWN)
        self.assertFalse(self.cloud.can_check(GOAL, Topic('browser', 'private.example', 'Private')))
        self.assertFalse(self.cloud.can_check(GOAL, Topic('pc', 'outlook.exe', 'Inbox')))

    def test_new_software_model_result_can_trigger_before_next_pc_sample(self):
        pc = event('pc', process='unseen.exe', surface='application', title='Top game replays', idle_seconds=0)
        ready = (self.delayed_local_result(UNRELATED, pc), None)
        row = self.live.preview(START + timedelta(seconds=1.3))
        self.assertEqual(row['relation'], UNRELATED)
        self.assertTrue(self.review.ready_for(ready, GOAL, row, self.work, self.pages))
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.transport.assert_not_called()

    def test_badge_change_reuses_only_the_same_document(self):
        ready = (self.delayed_local_result(UNRELATED, *self.browser(title='(1) Cooking lamb')), None)
        row = self.observe(*self.browser(1.2, title='(2) Cooking lamb'))
        self.assertTrue(self.review.ready_for(ready, GOAL, row, self.work, self.pages))
        self.assertEqual(row['relation'], UNRELATED)
        self.review.review.assert_called_once()
        new = self.observe(*self.browser(1.5, title='(2) Invoices'))
        self.assertFalse(self.review.ready_for(ready, GOAL, new, self.work, self.pages))

    def test_work_return_and_new_page_cannot_inherit_late_classification_or_correction(self):
        hold = Event()
        self.transport.side_effect = lambda wire: response() if hold.wait(2) else None
        row = self.observe(*self.browser())
        detail = self.work.context(row, precise=True)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        new = self.observe(*self.browser(t=1.2, route='b'))
        self.assertNotEqual(detail, self.work.context(new, precise=True))
        hold.set()
        self.finish()
        self.assertEqual(self.live.preview(START + timedelta(seconds=1.3))['relation'], UNKNOWN)
        self.assertEqual(self.observe(*self.browser(t=1.5, title='Invoices for April'))['relation'], WORK)
        self.assertEqual(self.transport.call_count, 1)

    def test_departure_revocation_or_different_goal_before_dispatch(self):
        row = self.observe(*self.browser())
        self.cloud.consider(row, self.work, self.pages, 'Learn guitar')
        row = self.live.preview(START + timedelta(seconds=1.2))
        self.pages.clear()
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.cloud.consider(dict(row, activity='away_or_idle'), self.work, self.pages, GOAL)
        self.transport.assert_not_called()

    def test_first_heartbeat_and_changed_route_never_inherit_previous_text(self):
        for n, kind, route in [(1, 'heartbeat', 'a'), (2, 'activated', 'a'), (3, 'heartbeat', 'b')]:
            tab = self.browser(t=n, kind=kind, route=route)[0]
            snapshot = self.pages.snapshot(tab)
            self.assertEqual(snapshot.route, route * 64)
            self.assertEqual(bool(snapshot.visible), kind == 'activated')
            self.assertEqual(bool(snapshot.text), kind == 'activated')

    def test_pc_title_can_override_general_work_app_and_must_stay_in_that_document(self):
        app = event('pc', process='editor.exe', surface='application', title='Pasta recipes', idle_seconds=0)
        p = TaskProfile.from_dict(dict(task_id='demo', goal=GOAL, work_pc=[dict(process='editor.exe')]))
        self.live.profile = replace(p, content_resolver=self.profile.content_resolver)
        row = self.observe(app)
        self.cloud.consider(row, self.work, self.pages, GOAL)
        self.finish()
        self.assertEqual(self.live.preview(app.observed_at)['relation'], UNRELATED)
        self.assertEqual(json.loads(self.transport.call_args.args[0]['input']),
                         dict(source='pc', task=GOAL, app='editor.exe', title='Pasta recipes'))
        self.assertEqual(self.observe(event('pc', 1.5, **dict(app.values, title='Invoices 2026')))['relation'], WORK)

    def test_phone_name_only_and_chat_exception(self):
        for app, expected in [('微信', 'phone_chat_grace'), ('WhatsApp', 'phone_chat_grace'),
                              ('小红书', 'phone_chat_grace'), ('Travel guide', 'phone_in_hand')]:
            with self.subTest(app=app):
                live = LiveFocus(self.profile, start_utc=START, incremental=True,
                                 config=replace(_FOCUS_DEMO_CONFIG, adaptive_devices=True))
                items = [event('phone', 0.2, app=app, status='active', event='opened', title='Not for upload'),
                         event('pc', surface='application', process='editor.exe', idle_seconds=5),
                         event('camera', present=True, interaction='phone_near_hand', interaction_source='local')]
                now = items[-1].observed_at
                work = InteractionEvidence(focus_demo=True)
                work.ingest(items, now)
                live.ingest(items, received_utc=now)
                row = live.preview(now)
                self.assertEqual(row['device_reason'], expected)
                self.cloud.consider(row, work, self.pages, GOAL)
                if expected == 'phone_chat_grace':
                    self.transport.assert_not_called()
        self.finish()
        self.assertEqual(json.loads(self.transport.call_args.args[0]['input']),
                         dict(source='phone', task=GOAL, app='travel guide'))
        self.assertEqual(live.preview(now)['relation'], UNRELATED)

    def test_privacy_limits_and_opt_in(self):
        self.assertIsNone(configured_cloud(Namespace(), self.log))
        flags = ['--address', '192.168.1.10', '--profile', 'task.json']
        for extra in [['--cloud-topic-review', 'web'], ['--topic-max-usd', '0.10'],
                      ['--cloud-topic-review', 'all', '--topic-max-usd', 'NaN']]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                _args(flags + extra)
        _, args = _args(flags + ['--cloud-topic-review', 'all', '--topic-max-usd', '0.10'])
        self.assertFalse(args.allow_cloud_chat)
        for topic in [Topic('browser', 'portal.example', 'Private'),
                      Topic('pc', 'outlook.exe', 'Hello'), Topic('pc', 'editor.exe', 'C:\\a\\private.txt'),
                      Topic('pc', 'app.exe', 'https://example.org'), Topic('phone', '微信'),
                      Topic('phone', 'someone@example.org'), Topic('pc', 'app.exe', '密码')]:
            self.assertIsNone(_payload(GOAL, topic, 'all'))
        self.assertIsNone(_payload(GOAL, Topic('pc', 'player.exe', 'A title'), 'web'))
        valid = Topic('browser', 'portal.example', 'Short', Page('not sent', 'b' * 64, '苹果 ' * 150))
        self.assertEqual(len(json.loads(_payload(GOAL, valid, 'web')['input'])['visible']), 300)

    def test_timeout_keeps_reservation_and_blocks_next_charge(self):
        self.cloud.limit = RESERVE
        self.transport.side_effect = TimeoutError
        row = self.observe(*self.browser())
        self.cloud.consider(row, self.work, self.pages, GOAL)
        with self.assertRaises(TimeoutError):
            self.cloud.pending[3].result(timeout=2)
        self.cloud.poll()
        self.assertTrue(self.cloud.exhausted)
        self.assertEqual(self.cloud.spent, RESERVE)
        self.assertEqual(self.live.preview(START + timedelta(seconds=1.2))['relation'], UNKNOWN)
        self.cloud.consider(self.observe(*self.browser(t=1.5, route='b')), self.work, self.pages, GOAL)
        self.assertEqual(self.transport.call_count, 1)
