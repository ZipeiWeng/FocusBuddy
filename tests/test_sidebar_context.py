"""Metadata-only helper contract and safe failure behavior; no live UI reads."""

import importlib.util
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


MODULE_PATH = Path(__file__).resolve().parents[1] / 'data_collection/PC/browser/sidebar_context.py'
SPEC = importlib.util.spec_from_file_location('focusbuddy_sidebar_context_test', MODULE_PATH)
context = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(context)


class SidebarContextTests(unittest.TestCase):
    def call_with_response(self, response, **kwargs):
        completed = subprocess.CompletedProcess([], 0, stdout=response, stderr='')
        with patch.object(context, 'IS_WINDOWS', True), patch.object(context, '_build_probe', return_value=Path('C:/temporary/probe.exe')), patch.object(context.subprocess, 'run', return_value=completed) as run:
            result = context.probe_firefox_sidebar(**kwargs)
        return result, run

    def test_whitelisted_sidebar_metadata_and_hidden_bounded_subprocess(self):
        expected = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'focused_sidebar_web_area', 'conversation_title':''}
        result, run = self.call_with_response(json.dumps(expected), timeout=50)
        self.assertEqual(result, expected)
        arguments, keywords = run.call_args
        command = arguments[0]
        self.assertEqual(command, [str(Path('C:/temporary/probe.exe'))])
        self.assertNotIn('powershell', ' '.join(command).lower())
        self.assertNotIn('-ExecutionPolicy', command)
        self.assertEqual(keywords['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertLessEqual(keywords['timeout'], 3)
        self.assertTrue(keywords['capture_output'])

    def test_rejects_arbitrary_text_extra_fields_and_invalid_combinations(self):
        cases = [
            {'surface':'sidebar', 'service':'private chat title', 'evidence':'focused_sidebar_web_area'},
            {'surface':'sidebar', 'service':'chatgpt', 'evidence':'focused_sidebar_web_area', 'text':'private'},
            {'surface':'sidebar', 'service':'chatgpt', 'evidence':'untrusted error message'},
            {'surface':'main_tab', 'service':'chatgpt', 'evidence':'focused_main_tab'},
            {'surface':'sidebar', 'service':'chatgpt', 'evidence':'structural_markers_unavailable'},
            ['chatgpt'],
            {'surface': {}, 'service':'unknown', 'evidence':'probe_unavailable'},
        ]
        for value in cases:
            with self.subTest(value=value):
                result, _ = self.call_with_response(json.dumps(value))
                self.assertEqual(result, {'surface':'unknown','service':'unknown','evidence':'invalid_probe_response','conversation_title':''})

    def test_missing_structure_is_conservative_and_does_not_guess_service(self):
        expected = {'surface':'unknown', 'service':'unknown', 'evidence':'structural_markers_unavailable', 'conversation_title':''}
        result, _ = self.call_with_response(json.dumps(expected))
        self.assertEqual(result, expected)

    def test_legacy_three_key_response_gets_an_empty_title(self):
        old = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'focused_sidebar_web_area'}
        result, _ = self.call_with_response(json.dumps(old))
        self.assertEqual(result, dict(old, conversation_title=''))

    def test_title_is_bounded_cleaned_and_only_kept_for_confirmed_sidebar(self):
        metadata = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'focused_sidebar_web_area'}
        title = 'Planning "Q4" \\draft\r\n\t中文😀\x00' + 'x' * 300
        result, _ = self.call_with_response(json.dumps(dict(metadata, conversation_title=title), ensure_ascii=False))
        self.assertEqual(len(result['conversation_title']), 250)
        self.assertTrue(result['conversation_title'].startswith('Planning "Q4" \\draft   中文😀 '))
        self.assertFalse(any(character in result['conversation_title'] for character in '\r\n\t\x00'))
        for observation in (
            {'surface':'main_tab','service':'unknown','evidence':'focused_main_tab'},
            {'surface':'unknown','service':'unknown','evidence':'focus_not_in_foreground'},
            {'surface':'sidebar','service':'unknown','evidence':'focused_sidebar_service_unknown'},
        ):
            result, _ = self.call_with_response(json.dumps(dict(observation, conversation_title='must not survive')))
            self.assertEqual(result['conversation_title'], '')
        result, _ = self.call_with_response(json.dumps(dict(metadata, conversation_title='https://chatgpt.com/c/private-id')))
        self.assertEqual(result['conversation_title'], '')

    def test_timeout_and_blocked_execution_do_not_leak_errors_or_bypass_policy(self):
        with patch.object(context, 'IS_WINDOWS', True), patch.object(context, '_build_probe', return_value=Path('C:/temporary/probe.exe')):
            with patch.object(context.subprocess, 'run', side_effect=subprocess.TimeoutExpired('probe', 2.5)):
                self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'probe_timeout')
            with patch.object(context.subprocess, 'run', side_effect=OSError('private diagnostic')):
                self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'probe_unavailable')
            completed = subprocess.CompletedProcess([], 1, stdout='', stderr='policy blocked; private text')
            with patch.object(context.subprocess, 'run', return_value=completed) as run:
                self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'probe_unavailable')
                self.assertEqual(run.call_count, 1)
                self.assertNotIn('-ExecutionPolicy', run.call_args.args[0])

    def test_non_windows_never_starts_a_process(self):
        with patch.object(context, 'IS_WINDOWS', False), patch.object(context.subprocess, 'run') as run:
            self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'unsupported_platform')
            run.assert_not_called()

    def test_pointer_events_keep_only_fresh_confirmed_service_title_metadata(self):
        now = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
        event = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'mouse_sidebar_web_area',
                 'conversation_title':'Meeting "notes" 中文', 'interaction_type':'mouse_wheel',
                 'interaction_at_utc':now.isoformat()}
        for kind in ('mouse_click', 'mouse_wheel', 'mouse_drag'):
            result = context._sanitize_interaction(dict(event, interaction_type=kind), now=now)
            self.assertEqual(result['interaction_type'], kind)
            self.assertEqual(result['conversation_title'], event['conversation_title'])
            self.assertEqual(set(result), set(event))
        self.assertEqual(context._sanitize(event)['evidence'], 'invalid_probe_response')
        self.assertIsNone(context._sanitize_interaction(dict(event, x=1, y=2), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, interaction_type='mouse_move'), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, evidence='focused_sidebar_web_area'), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, surface='main_tab'), now=now))

    def test_stale_future_or_unqualified_pointer_events_are_rejected(self):
        now = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
        event = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'mouse_sidebar_web_area',
                 'conversation_title':'Title', 'interaction_type':'mouse_click', 'interaction_at_utc':now.isoformat()}
        for stamp in ((now - timedelta(seconds=3)).isoformat(),
                      (now + timedelta(seconds=2)).isoformat(), '2026-11-09T12:00:00', 'not a time'):
            self.assertIsNone(context._sanitize_interaction(dict(event, interaction_at_utc=stamp), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, service='unknown'), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, conversation_url='https://private'), now=now))
        self.assertIsNone(context._sanitize_interaction(dict(event, interaction_type={}), now=now))

    def test_context_clear_frames_are_enum_only_and_never_sidebar_events(self):
        now = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
        for surface, evidence in context.CONTEXT_EVIDENCE.items():
            event = {'surface':surface, 'service':'unknown', 'evidence':evidence,
                     'conversation_title':'', 'interaction_type':'mouse_wheel', 'interaction_at_utc':now.isoformat()}
            cleared = context._sanitize_context(event, now=now)
            self.assertEqual(cleared['surface'], surface)
            self.assertEqual(cleared['conversation_title'], '')
            self.assertIsNone(context._sanitize_interaction(event, now=now))
            self.assertIsNone(context._sanitize_context(dict(event, conversation_title='main page title'), now=now))
            self.assertIsNone(context._sanitize_context(dict(event, service='chatgpt'), now=now))
            self.assertIsNone(context._sanitize_context(dict(event, url='https://example.com'), now=now))
            self.assertIsNone(context._sanitize_context(dict(event, interaction_at_utc=(now - timedelta(seconds=3)).isoformat()), now=now))

    def test_monitor_routes_clear_frames_only_to_optional_context_callback(self):
        now = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
        event = {'surface':'main_tab', 'service':'unknown', 'evidence':'mouse_main_tab_web_area',
                 'conversation_title':'', 'interaction_type':'mouse_click', 'interaction_at_utc':now.isoformat()}
        sidebar_events, context_events = [], []
        monitor = context.SidebarInteractionMonitor(sidebar_events.append, on_context=context_events.append)
        self.assertTrue(monitor._handle_line(json.dumps(event), now=now))
        self.assertEqual(len(context_events), 1)
        self.assertEqual(sidebar_events, [])
        legacy = context.SidebarInteractionMonitor(sidebar_events.append)
        self.assertFalse(legacy._handle_line(json.dumps(event), now=now))
        self.assertEqual(sidebar_events, [])

    def test_monitor_callback_is_gated_by_validation_and_stop(self):
        now = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
        event = {'surface':'sidebar', 'service':'chatgpt', 'evidence':'mouse_sidebar_web_area',
                 'conversation_title':'Title', 'interaction_type':'mouse_click', 'interaction_at_utc':now.isoformat()}
        received = []
        monitor = context.SidebarInteractionMonitor(received.append)
        self.assertFalse(monitor._handle_line('{"monitor":"ready"}', now=now))
        self.assertTrue(monitor._handle_line(json.dumps(event), now=now))
        self.assertEqual(len(received), 1)
        self.assertFalse(monitor._handle_line('private malformed diagnostic', now=now))
        self.assertFalse(monitor._handle_line(json.dumps(dict(event, selected_text='not allowed')), now=now))
        self.assertEqual(len(received), 1)
        monitor.stop()
        self.assertFalse(monitor._handle_line(json.dumps(event), now=now))
        self.assertEqual(len(received), 1)

    def test_monitor_hidden_process_is_idempotent_and_stops_on_closed_stdin(self):
        released = Event()
        class ReadyPipe:
            def __init__(self): self.ready_sent = False
            def readline(self, _):
                if not self.ready_sent:
                    self.ready_sent = True
                    return '{"monitor":"ready"}\n'
                released.wait(timeout=5)
                return ''
            def close(self): released.set()
        process = SimpleNamespace(returncode=None, stdout=ReadyPipe())
        def shutdown():
            process.returncode = 0
            released.set()
        process.stdin = SimpleNamespace(close=Mock(side_effect=shutdown))
        process.poll = Mock(side_effect=lambda: process.returncode)
        process.wait = Mock(side_effect=lambda timeout: process.returncode)
        process.terminate = Mock(side_effect=shutdown)
        process.kill = Mock(side_effect=shutdown)
        received = []
        monitor = context.SidebarInteractionMonitor(received.append)
        with patch.object(context, 'IS_WINDOWS', True), patch.object(context, '_build_probe', return_value=Path('C:/temporary/probe.exe')), patch.object(context.subprocess, 'Popen', return_value=process) as popen:
            try:
                self.assertTrue(monitor.start())
                self.assertTrue(monitor.running)
                self.assertTrue(monitor.start())
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(popen.call_args.args[0][-1], '--watch-mouse')
                self.assertEqual(popen.call_args.kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.assertEqual(popen.call_args.kwargs['stdin'], subprocess.PIPE)
                self.assertEqual(popen.call_args.kwargs['stderr'], subprocess.DEVNULL)
            finally:
                monitor.stop()
            self.assertFalse(monitor.running)
            process.stdin.close.assert_called_once()
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
            self.assertEqual(received, [])

    def test_monitor_shutdown_has_bounded_terminate_and_kill_fallback(self):
        process = Mock()
        process.wait.side_effect = [subprocess.TimeoutExpired('probe', 1),
                                    subprocess.TimeoutExpired('probe', 0.5), 0]
        monitor = context.SidebarInteractionMonitor(lambda _: None)
        monitor._process = process
        monitor.stop()
        process.stdin.close.assert_called_once()
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual([call.kwargs['timeout'] for call in process.wait.call_args_list], [1, 0.5, 0.5])
        self.assertFalse(monitor.running)

    def test_compilation_is_source_hashed_cached_and_hidden(self):
        with tempfile.TemporaryDirectory(prefix='focusbuddy_sidebar_build_test_') as temporary:
            base = Path(temporary)
            source = base / 'probe.cs'
            source.write_text('fixed local source', encoding='utf-8')
            compiler_files = tuple(base / name for name in ('csc.exe','UIAutomationClient.dll','UIAutomationTypes.dll','WindowsBase.dll'))
            def compile_once(command, **kwargs):
                output = next(value[len('/out:'):] for value in command if value.startswith('/out:'))
                Path(output).write_bytes(b'synthetic compiled executable')
                return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
            with patch.object(context, 'IS_WINDOWS', True), patch.object(context, 'PROBE_SOURCE', source), patch.object(context.tempfile, 'gettempdir', return_value=temporary), patch.object(context, '_compiler_files', return_value=compiler_files), patch.object(context.subprocess, 'run', side_effect=compile_once) as run:
                first = context._build_probe()
                self.assertTrue(first.is_file())
                self.assertEqual(context._build_probe(), first)
                self.assertTrue(context.prepare_sidebar_probe())
                self.assertEqual(run.call_count, 1)
                self.assertLessEqual(run.call_args.kwargs['timeout'], 15)
                self.assertEqual(run.call_args.kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.assertNotIn('powershell', ' '.join(run.call_args.args[0]).lower())
                source.write_text('new fixed local source', encoding='utf-8')
                second = context._build_probe()
                self.assertNotEqual(second.parent, first.parent)
                self.assertEqual(run.call_count, 2)

    def test_compiler_absence_and_failed_build_return_unknown(self):
        with tempfile.TemporaryDirectory(prefix='focusbuddy_sidebar_failed_build_test_') as temporary:
            source = Path(temporary) / 'probe.cs'
            source.write_text('source', encoding='utf-8')
            with patch.object(context, 'IS_WINDOWS', True), patch.object(context, 'PROBE_SOURCE', source), patch.object(context.tempfile, 'gettempdir', return_value=temporary), patch.object(context, '_compiler_files', return_value=None):
                self.assertFalse(context.prepare_sidebar_probe())
                self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'probe_unavailable')
            failed = subprocess.CompletedProcess([], 1, stdout='private build diagnostic', stderr='error')
            compiler_files = tuple(Path(temporary) / name for name in ('csc.exe','UIAutomationClient.dll','UIAutomationTypes.dll','WindowsBase.dll'))
            with patch.object(context, 'IS_WINDOWS', True), patch.object(context, 'PROBE_SOURCE', source), patch.object(context.tempfile, 'gettempdir', return_value=temporary), patch.object(context, '_compiler_files', return_value=compiler_files), patch.object(context.subprocess, 'run', return_value=failed):
                self.assertFalse(context.prepare_sidebar_probe())
                self.assertEqual(context.probe_firefox_sidebar()['evidence'], 'probe_unavailable')

    @unittest.skipUnless(context.IS_WINDOWS, 'The optional helper is Windows-only')
    def test_real_compiled_provider_allowlist_without_reading_any_ui(self):
        files = context._compiler_files()
        if files is None:
            self.skipTest('Windows .NET Framework compiler is unavailable')
        executable = context._build_probe()
        self.assertIsNotNone(executable, 'The real metadata helper must compile')
        # Reflection invokes only a pure label->enum mapping with fixture strings.
        # It does not call Main/Inspect, UIA, or read any live browser properties.
        fixture = r'''
using System;
using System.Reflection;
class Check {
    static int Main(string[] args) {
        Type type = Assembly.LoadFrom(args[0]).GetType("FocusBuddySidebarProbe", true);
        MethodInfo method = type.GetMethod("MapProviderService", BindingFlags.NonPublic | BindingFlags.Static);
        string[,] cases = {
            {"ChatGPT", "chatgpt"}, {"Claude", "claude"}, {"Google Gemini", "gemini"},
            {"Microsoft Copilot", "copilot"}, {"Mistral Vibe", "mistral"},
            {"https://chatgpt.com/", "chatgpt"}, {"https://claude.ai/", "claude"},
            {"A private ChatGPT conversation", "unknown"},
            {"https://chatgpt.com/c/private-id", "unknown"},
            {"ChatGPT - secret document", "unknown"}, {"custom provider", "unknown"},
            {null, "unknown"}
        };
        for (int index = 0; index < cases.GetLength(0); index++) {
            object result = method.Invoke(null, new object[]{cases[index,0]});
            if (!Object.Equals(result, cases[index,1])) return 2;
        }
        MethodInfo normalize = type.GetMethod("NormalizeTitle", BindingFlags.NonPublic | BindingFlags.Static);
        MethodInfo serialize = type.GetMethod("SerializeObservation", BindingFlags.NonPublic | BindingFlags.Static);
        string title = (string)normalize.Invoke(null, new object[]{"Planning \"Q4\" \\draft\n\t\u4e2d\u6587\ud83d\ude00"});
        if (((string)normalize.Invoke(null, new object[]{new string('x', 300)})).Length != 250) return 3;
        if (!Object.Equals(normalize.Invoke(null, new object[]{"https://chatgpt.com/c/private-id"}), "")) return 4;
        MethodInfo mouseKind = type.GetMethod("MouseInteractionKind", BindingFlags.NonPublic | BindingFlags.Static);
        if (!Object.Equals(mouseKind.Invoke(null, new object[]{0x0202, (uint)0}), "mouse_click")) return 5;
        if (!Object.Equals(mouseKind.Invoke(null, new object[]{0x020A, (uint)0}), "mouse_wheel")) return 6;
        if (mouseKind.Invoke(null, new object[]{0x0200, (uint)0}) != null) return 7;
        if (mouseKind.Invoke(null, new object[]{0x0201, (uint)0}) != null) return 8;
        if (mouseKind.Invoke(null, new object[]{0x0202, (uint)1}) != null) return 9;
        if (mouseKind.Invoke(null, new object[]{0x0100, (uint)0}) != null) return 10;
        MethodInfo queue = type.GetMethod("ShouldQueueInteraction", BindingFlags.NonPublic | BindingFlags.Static);
        if (!(bool)queue.Invoke(null, new object[]{"mouse_wheel", (long)100, 10, 20, (long)1000})) return 11;
        if ((bool)queue.Invoke(null, new object[]{"mouse_wheel", (long)100, 10, 20, (long)1100})) return 12;
        if (!(bool)queue.Invoke(null, new object[]{"mouse_wheel", (long)100, 500, 20, (long)1200})) return 13;
        if (!(bool)queue.Invoke(null, new object[]{"mouse_wheel", (long)101, 500, 20, (long)1300})) return 14;
        if (!(bool)queue.Invoke(null, new object[]{"mouse_click", (long)101, 10, 20, (long)1400})) return 15;
        if (!(bool)queue.Invoke(null, new object[]{"mouse_wheel", (long)101, 500, 20, (long)1450})) return 16;
        MethodInfo emit = type.GetMethod("ShouldOutputInteraction", BindingFlags.NonPublic | BindingFlags.Static);
        DateTime at = new DateTime(2026, 11, 9, 12, 0, 0, DateTimeKind.Utc);
        if (!(bool)emit.Invoke(null, new object[]{"mouse_wheel", "sidebar:chatgpt", at})) return 17;
        if (!(bool)emit.Invoke(null, new object[]{"mouse_wheel", "main_tab:unknown", at.AddMilliseconds(100)})) return 18;
        if ((bool)emit.Invoke(null, new object[]{"mouse_wheel", "main_tab:unknown", at.AddMilliseconds(150)})) return 19;
        if (!(bool)emit.Invoke(null, new object[]{"mouse_click", "sidebar:chatgpt", at.AddMilliseconds(180)})) return 20;
        if (!(bool)emit.Invoke(null, new object[]{"mouse_wheel", "main_tab:unknown", at.AddMilliseconds(200)})) return 21;
        MethodInfo clear = type.GetMethod("SerializeContext", BindingFlags.NonPublic | BindingFlags.Static);
        if (clear.Invoke(null, new object[]{"unknown", "mouse_click", at}) != null) return 22;
        Console.WriteLine("PASS: exact provider label/base-URL mapping; non-provider text rejected");
        Console.WriteLine(clear.Invoke(null, new object[]{"main_tab", "mouse_wheel", at}));
        Console.WriteLine(serialize.Invoke(null, new object[]{"sidebar", "chatgpt", "focused_sidebar_web_area", title}));
        return 0;
    }
}
'''
        with tempfile.TemporaryDirectory(prefix='focusbuddy_sidebar_allowlist_test_') as temporary:
            source = Path(temporary) / 'allowlist_check.cs'
            runner = Path(temporary) / 'allowlist_check.exe'
            source.write_text(fixture, encoding='utf-8')
            flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            built = subprocess.run([str(files[0]), '/nologo', '/out:' + str(runner), str(source)],
                                   capture_output=True, text=True, timeout=15, creationflags=flags)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            checked = subprocess.run([str(runner), str(executable)], capture_output=True,
                                     text=True, timeout=3, creationflags=flags)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            encoded_title = json.loads(checked.stdout.splitlines()[-1])
            self.assertEqual(encoded_title['conversation_title'], 'Planning "Q4" \\draft  中文😀')
            clear_frame = json.loads(checked.stdout.splitlines()[-2])
            self.assertEqual(clear_frame, {'surface':'main_tab','service':'unknown',
                'evidence':'mouse_main_tab_web_area','conversation_title':'',
                'interaction_type':'mouse_wheel','interaction_at_utc':'2026-11-09T12:00:00.000Z'})


if __name__ == '__main__':
    unittest.main()
