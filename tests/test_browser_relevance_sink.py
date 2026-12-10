"""Exercise the local browser callback with synthetic requests and no live browser."""

import importlib
from hashlib import sha256
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data_collection/PC/browser'))
receiver = importlib.import_module('receiver')


class BrowserRelevanceSinkTests(unittest.TestCase):
    def setUp(self):
        self.sink = Mock()
        self.server = SimpleNamespace(focus_content=self.sink)
        self.store = self.enterContext(patch.object(receiver, 'STORE'))
        self.store.append.return_value = (None, True)
        self.log = self.enterContext(patch.object(receiver, 'log'))

    def post(self, *, route='/event', **changes):
        event = dict(source='browser_extension', browser='chrome', event_type='updated',
                     event_at_utc='2026-11-12T07:08:09.123Z', domain='Example.com',
                     path='/lesson', url='https://example.com/lesson', page_title='  A  lesson  ',
                     content_allowed=True, page_h1='Heading', meta_description='Section',
                     visible_text_excerpt='Synthetic\nbody')
        if route == '/focus-content-reset':
            event = {'source': 'browser_extension'}
        event.update(changes)
        data = json.dumps(event).encode()
        handler = receiver.Handler.__new__(receiver.Handler)
        handler.server = self.server
        handler.path = route
        handler.headers = {'Content-Length': str(len(data)), 'Content-Type': 'application/json',
                           'X-FocusBuddy-Source': 'browser-extension-v1'}
        handler.rfile = io.BytesIO(data)
        handler.respond = Mock()
        handler.do_POST()
        return handler.respond.call_args.args[:2]

    def test_sink_receives_normalized_saved_event_and_separate_text(self):
        order = Mock()
        order.attach_mock(self.store.append, 'append')
        order.attach_mock(self.sink, 'consume')
        status, reply = self.post()
        self.assertEqual((status, json.loads(reply)), (200, {'ok': True, 'saved': True}))
        self.assertEqual([call[0] for call in order.mock_calls], ['append', 'consume'])
        stored, = self.store.append.call_args.args
        self.assertEqual(stored['content_allowed'], 0)
        for key in ('page_h1', 'meta_description', 'visible_text_excerpt'):
            self.assertEqual(stored[key], '')
        record, text = self.sink.call_args.args
        self.assertEqual(record, receiver.make_browser_record(stored))
        self.assertEqual(list(record), receiver.UNIFIED_FIELDS)
        self.assertEqual(record['timestamp_utc'], '2026-11-12T07:08:09.123000+00:00')
        self.assertEqual(record['activity_title'], 'A lesson')
        self.assertEqual(record['domain'], 'example.com')
        self.assertEqual(text, 'Heading Section Synthetic body')
        self.assertNotIn('Synthetic', str(self.log.mock_calls))

    def test_each_field_and_combined_text_are_bounded(self):
        self.post(page_h1='a' * 400, meta_description='b' * 400, visible_text_excerpt='c' * 700)
        self.assertEqual(self.sink.call_args.args[1], 'a' * 200 + ' ' + 'b' * 300 + ' ' + 'c' * 598)
        self.post(page_h1={'unexpected': 'body'}, meta_description=None, visible_text_excerpt='  ')
        self.assertEqual(self.sink.call_args.args[1], '')

    def test_opted_in_context_is_separate_from_local_excerpt_and_csv(self):
        self.sink.supports_page_context = True
        self.post(visible_text_excerpt='  Content\t' + '字' * 350)
        record, local = self.sink.call_args.args
        self.assertEqual(local, 'Heading Section Content ' + '字' * 350)
        route = sha256(b'example.com/lesson').hexdigest()
        self.assertEqual(self.sink.call_args.kwargs, dict(route=route, visible='Content ' + '字' * 292))
        self.assertEqual(list(record), receiver.UNIFIED_FIELDS)
        self.assertNotIn('/lesson', str(self.sink.call_args))
        self.assertNotIn(route, str(self.store.append.call_args))
        self.assertNotIn('Content', str(self.store.append.call_args))
        self.assertNotIn(route, str(self.log.mock_calls))
        self.post(visible_text_excerpt=None)
        self.assertEqual(self.sink.call_args.kwargs, dict(route=route, visible=''))

    def test_title_only_and_heartbeat_get_a_local_route_but_never_text(self):
        self.sink.supports_page_context = True
        route = sha256(b'example.com/lesson').hexdigest()
        for changes in [dict(content_allowed=False), dict(content_allowed=1), dict(content_allowed='true'),
                        dict(event_type='heartbeat'), dict(event_type='heartbeat', domain='EXAMPLE.COM.',
                                                           path='/l%65sson', url='https://EXAMPLE.COM./l%65sson')]:
            with self.subTest(changes=changes):
                self.post(**changes)
                self.assertEqual(self.sink.call_args.args[1], '')
                self.assertEqual(self.sink.call_args.kwargs, dict(route=route, visible=''))
        self.post(event_type='heartbeat', path='/other', url='https://example.com/other')
        self.assertNotEqual(self.sink.call_args.kwargs['route'], route)

    def test_no_review_context_for_unfocused_malformed_or_sensitive_routes(self):
        self.sink.supports_page_context = True
        cases = [dict(event_type=t) for t in ('page_unfocused', 'focus_unverified')]
        cases += [dict(browser='firefox', event_type='sidebar_activity', domain='chatgpt.com'),
                  dict(incognito=True), dict(url='https://other.example.com/lesson'),
                  dict(url='https://example.com/lesson?secret'), dict(url='https://example.com/lesson#secret'),
                  dict(url='https://user@example.com/lesson'), dict(url='https://example.com:bad/lesson'),
                  dict(url='https://example.com:8766/lesson'), dict(path='/private')]
        for host in (*receiver.NO_TEXT_HOSTS, 'my.slack.com', 'vpn.example.com', '127.0.0.1', 'local.lan',
                     'docs.internal', 'local.home.arpa', 'not-a..host', 'localhost', 'user.sharepoint.com'):
            cases.append(dict(domain=host, url=f'https://{host}/lesson'))
        for path in ('/l%6Fgin', '/l%256Fgin', '/inbox', '/my/account/settings', '/%70rivate',
                     '/admin/', '/messages/1', '/password', '/medical/profile', '/%FF'):
            cases.append(dict(path=path, url=f'https://example.com{path}'))
        for changes in cases:
            with self.subTest(changes=changes):
                self.sink.reset_mock()
                self.assertEqual(self.post(**changes)[0], 200)
                self.sink.assert_called_once()
                self.assertEqual(self.sink.call_args.kwargs, dict(route=None, visible=''))

    def test_legacy_callback_keeps_two_positional_arguments(self):
        results = []
        self.server.focus_content = lambda record, text: results.append((record['domain'], text))
        self.post()
        self.assertEqual(results, [('example.com', 'Heading Section Synthetic body')])

    def test_opt_out_and_focus_boundaries_forward_empty_text(self):
        cases = [{'content_allowed': flag} for flag in (False, 1, 'true', None)]
        cases.extend({'event_type': kind} for kind in ('heartbeat', 'page_unfocused', 'focus_unverified'))
        cases.append(dict(browser='firefox', event_type='sidebar_activity', domain='chatgpt.com',
                          url='https://chatgpt.com/lesson'))
        for changes in cases:
            with self.subTest(changes=changes):
                self.sink.reset_mock()
                self.assertEqual(self.post(**changes)[0], 200)
                self.sink.assert_called_once()
                record, text = self.sink.call_args.args
                self.assertEqual(text, '')
                self.assertEqual(record['event_type'], changes.get('event_type', 'updated'))

    def test_private_or_mismatched_pages_cannot_supply_excerpts(self):
        hosts = (*receiver.AI_METADATA_HOSTS, 'sub.ChatGPT.com.', 'mail.google.com', 'docs.google.com',
                 'bank.example.com', 'sub.paypal.com', '127.0.0.1', 'mail.example.com', 'app.internal')
        cases = [dict(domain=host, url=f'https://{host}/lesson') for host in hosts]
        cases.extend(dict(path=path, url=f'https://example.com{path}')
                     for path in ('/l%6Fgin', '/account/settings', '/checkout', '/reset-password'))
        cases.extend([dict(url='https://other.example/lesson'), dict(url='https://[bad'),
                      dict(path='/login'), dict(incognito=True)])
        for changes in cases:
            with self.subTest(changes=changes):
                self.sink.reset_mock()
                self.assertEqual(self.post(**changes)[0], 200)
                self.sink.assert_called_once()
                self.assertEqual(self.sink.call_args.args[1], '')

    def test_denied_duplicate_and_failed_events_never_reach_sink(self):
        self.assertEqual(self.post(event_type='invalid')[0], 400)
        with patch.object(receiver.TRACKING, 'append_page_event', return_value=(None, False, 'interaction_priority')):
            self.assertEqual(self.post(browser='firefox')[0], 200)
        self.store.append.assert_not_called()
        self.store.append.return_value = (None, False)
        self.assertFalse(json.loads(self.post()[1])['saved'])
        self.store.append.side_effect = OSError('write failed')
        self.assertEqual(self.post()[0], 500)
        self.sink.assert_not_called()

    def test_failure_is_private_and_receiver_can_run_without_sink(self):
        self.sink.side_effect = RuntimeError('Synthetic body')
        status, reply = self.post()
        self.assertEqual((status, json.loads(reply)), (200, {'ok': True, 'saved': True}))
        self.assertNotIn('Synthetic', str(self.log.mock_calls))
        del self.server.focus_content
        self.assertEqual(self.post()[0], 200)
        self.sink.assert_called_once()

    def test_revocation_only_clears_the_live_cache(self):
        with patch.object(receiver, 'utc_now') as clock:
            status, reply = self.post(route='/focus-content-reset')
            self.assertEqual((status, json.loads(reply)), (200, {'ok': True}))
            self.sink.clear.assert_called_once_with(before=clock.return_value)
        self.assertEqual(self.post(route='/focus-content-reset', page_title='unused')[0], 400)
        self.sink.clear.assert_called_once()
        self.sink.assert_not_called()
        self.store.append.assert_not_called()
        self.log.assert_not_called()
