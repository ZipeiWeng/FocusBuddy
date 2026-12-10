"""Fresh foreground evidence across a small PC sampling gap, without camera input."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import TestCase

from data_fusion.focus_content import TaskRelevance
from data_fusion.focus_decision import FusionConfig, TaskProfile, UNKNOWN, UNRELATED, WORK, infer_focus
from data_fusion.focus_evidence import Evidence
from data_fusion.focus_live import LiveFocus
from data_fusion.loopy_bridge import InteractionEvidence


START = datetime(2026, 12, 12, 23, 59, 56, tzinfo=timezone.utc)
CONFIG = FusionConfig(window_seconds=2, recent_input_seconds=15, confirmed_desktop_idle_seconds=25,
                      hold_phone_while_corroborated=True, allow_device_activity_without_camera=True)
TASK = TaskProfile.from_dict({
    "task_id": "coding",
    "work_pc": [{"process": "editor.exe", "title_contains": "lab   report"}],
    "work_browser": [{"domain": "video.example", "title_contains": "lab report"}],
    "unrelated_browser": [{"domain": "video.example"}, {"domain": "other.example"}],
    "unrelated_phone": [{"app": "Games"}],
})


def at(t):
    return START + timedelta(seconds=t)


def evidence(source, t, **values):
    return Evidence(f"{source}-{t}", source, at(t), at(t), source, {"status": "ok", **values})


def pc(t, idle=0):
    return evidence("pc", t, process="chrome.exe", surface="browser_window", idle_seconds=idle)


def tab(t, **changes):
    values = dict(process="chrome.exe", domain="video.example", surface="main_tab",
                  title="Episode One", event="heartbeat")
    return evidence("browser", t, **{**values, **changes})


def replay(*items, end=6, config=CONFIG):
    return infer_focus(items, start_utc=START.isoformat(), end_utc=at(end).isoformat(),
                       config=config, profile=TASK)


def handoff(*, camera=True, hand=False, opened="opened", basis="receipt_only", page_time=1, config=CONFIG):
    # Last PC input at t=0, then a work page check, then a phone notification.
    items = [pc(t, idle=t) for t in (1, 3, 5, 7)]
    if camera:
        items.extend(evidence("camera", t, present=True, interaction="phone_near_hand" if hand else "unknown",
                              interaction_source="local" if hand else None) for t in (1, 3, 5, 7))
    items.append(evidence("phone", 1.5, status="active", event=opened, app="Games", receipt_basis=basis))
    return replay(tab(page_time, title="Lab report"), *items, end=8, config=config)


class FocusContinuityTests(TestCase):
    def test_iyifan_to_netflix_keeps_timer_but_not_site_specific_corrections(self):
        profile = TaskProfile('custom', goal='Organise invoices',
                              content_resolver=TaskRelevance('Organise invoices', None))
        config = replace(CONFIG, adaptive_devices=True)
        items = [pc(1), tab(1, domain='www.kubb.tv', title='iYifan'),
                 tab(3, domain='www.netflix.com', title='Netflix', event='activated'),
                 pc(5), tab(5, domain='www.netflix.com', title='Netflix'),
                 pc(7), tab(7, domain='work.example', title='Invoices', event='activated')]
        items.extend(evidence('camera', t, present=True) for t in (1, 3, 5, 7))
        live = LiveFocus(profile, start_utc=START, config=config, incremental=True)
        work = InteractionEvidence(focus_demo=True)
        rows, outputs = [], []
        for t in (1, 3, 5, 7):
            batch = [e for e in items if e.available_at == at(t)]
            work.ingest(batch, at(t))
            live.ingest(batch, received_utc=at(t))
            row, = live.advance(at(t + 1))
            rows.append(row)
            outputs.append(work.classify(row, now=at(t + 1), memory=None, task=profile.task_id,
                                         firmware_warns=True, presence='present'))
        self.assertEqual([r['unrelated_streak_windows'] for r in rows], [1, 2, 3, 0])
        self.assertEqual([o[0] for o in outputs], ['unrelated', 'unrelated', 'unrelated', 'related'])
        self.assertNotEqual(outputs[0][1], outputs[1][1])
        self.assertTrue(rows[2]['alert'])

    def test_cross_site_gap_requires_active_switch_and_current_presence(self):
        switched = tab(3, event='activated', domain='other.example')
        present = evidence('camera', 3, present=True)
        for extra in [[switched], [present, tab(3, domain='other.example')],
                      [switched, evidence('camera', 3, present=False)],
                      [switched, evidence('camera', 3, present=True, camera_motion_status='ERROR')],
                      [switched, present, tab(2.5, title='Lab report')],
                      [switched, present, evidence('phone', 2.5, status='active', app='Chat')]]:
            with self.subTest(extra=extra):
                rows = replay(pc(1), tab(1), evidence('camera', 1, present=True), *extra, end=4)
                self.assertEqual([r['unrelated_streak_windows'] for r in rows], [1, 0])
        rows = replay(pc(1), tab(1), evidence('camera', 1, present=True), present, switched, tab(5, event='activated'),
                      evidence('camera', 5, present=True))
        self.assertEqual([r['unrelated_streak_windows'] for r in rows], [1, 2, 0])

    def test_receipt_only_open_cannot_overrule_recent_specific_work_page(self):
        for camera in (True, False):
            with self.subTest(camera=camera):
                rows = handoff(camera=camera)
                for row in rows[1:]:
                    self.assertEqual((row["activity"], row["relation"]), ("mixed_device_activity", UNKNOWN))
                    self.assertEqual(row["unrelated_streak_windows"], 0)
                    self.assertFalse(row["alert"])
                    sources = {item["source"] for item in row["evidence"]}
                    self.assertEqual(sources, {"pc", "browser", "phone"} | ({"camera"} if camera else set()))

    def test_direct_phone_evidence_and_expired_desktop_context_still_allow_handoff(self):
        for options in (dict(hand=True), dict(opened="foreground_observed"), dict(basis="device_event_time"),
                        dict(camera=False, opened="foreground_observed"), dict(page_time=-.5),
                        dict(config=replace(CONFIG, recent_input_seconds=3)),
                        dict(config=replace(CONFIG, browser_max_age=2))):
            with self.subTest(options=options):
                rows = handoff(**options)
                self.assertEqual([r["unrelated_streak_windows"] for r in rows[1:]], [1, 2, 3])
                self.assertTrue(rows[-1]["alert"])

    def test_whitespace_is_normalized_on_both_sides_without_joining_words(self):
        for source, key in (("pc", "editor.exe"), ("browser", "video.example")):
            self.assertEqual(TASK.match(source, key, "ＬＡＢ　 \tReport"), WORK)
        self.assertEqual(TASK.match("pc", "editor.exe", "labreport"), UNKNOWN)
        self.assertEqual(TASK.match("browser", "video.example", "labreport"), UNRELATED)
        self.assertEqual(TASK.match("browser", "fakevideo.example", "lab report"), UNKNOWN)

    def test_current_tab_bridges_one_pc_gap_in_batch_and_incremental_across_midnight(self):
        for kind in ("heartbeat", "page_interaction"):
            with self.subTest(kind=kind):
                items = [pc(1), tab(1), pc(3), tab(5, title="Episode   ONE", event=kind), pc(7)]
                expected = replay(*items, end=8)
                self.assertEqual([r["unrelated_streak_windows"] for r in expected], [1, 2, 3, 4])
                self.assertEqual([r["alert"] for r in expected], [False, False, True, False])
                self.assertIn(("browser-5", "continued_foreground_browser"), {
                    (r["evidence_id"], r["reason"]) for r in expected[2]["evidence"]})
                live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
                actual = []
                for t in (1, 3, 5, 7):
                    live.ingest([e for e in items if e.available_at <= at(t)], received_utc=at(t))
                    actual.extend(live.advance(at(t + 1)))
                self.assertEqual(actual, expected)

    def test_repeated_events_cannot_extend_the_same_pc_vote_twice(self):
        rows = replay(pc(1), tab(1), tab(2.5), tab(3), tab(5))
        self.assertEqual([r["unrelated_streak_windows"] for r in rows], [1, 2, 0])
        self.assertFalse(any(r["alert"] for r in rows))
        late = replace(tab(3.5), available_at=at(5))
        for events in ([], [late], [tab(3), tab(3)]):
            self.assertEqual(replay(pc(1), tab(1), pc(3), *events)[-1]["unrelated_streak_windows"], 0)

    def test_opt_in_recent_input_and_pc_freshness_required(self):
        for cfg in (replace(CONFIG, confirmed_desktop_idle_seconds=None),
                    replace(CONFIG, allow_device_activity_without_camera=False),
                    replace(CONFIG, pc_max_age=2), replace(CONFIG, recent_input_seconds=2)):
            with self.subTest(config=cfg):
                row = replay(pc(1), tab(1), pc(3), tab(5), config=cfg)[-1]
                self.assertEqual(row["unrelated_streak_windows"], 0)

    def test_not_a_new_episode_and_no_title_guess(self):
        rows = replay(pc(1), tab(1, title=""), pc(3), tab(5, title=""))
        self.assertEqual(rows[-1]["unrelated_streak_windows"], 0)
        rows = replay(pc(1), tab(1, title="lab report"), pc(3), tab(5))
        self.assertEqual(rows[-1]["unrelated_streak_windows"], 0)

    def test_intervening_or_conflicting_signals_block_the_bridge(self):
        scenarios = [
            [tab(5, title="Different")], [tab(5, domain="other.example")],
            [tab(5, process="other.exe")], [tab(5, surface="sidebar")],
            [tab(5, event="activated")], [tab(4.5, title="Episode Two"), tab(5)],
            [tab(4.5, status="unknown", event="page_unfocused"), tab(5)],
            [tab(5), replace(tab(5, title="other"), evidence_id="other-browser")],
            [tab(5), evidence("phone", 5, status="active", event="opened", app="Chat")],
            [tab(5), evidence("camera", 5, present=False)],
        ]
        for events in scenarios:
            with self.subTest(events=events):
                row = replay(pc(1), tab(1), pc(3), *events)[-1]
                self.assertEqual(row["unrelated_streak_windows"], 0)
                self.assertFalse(row["alert"])
