"""Live phone continuity with partial person detections. No device access."""
from dataclasses import replace
from unittest import TestCase

from data_fusion.focus_decision import UNRELATED, WORK
from data_fusion.focus_live import LiveFocus
from data_fusion.loopy_bridge import InteractionEvidence
from tests.test_focus_device_policy import START, TASK, at, pc, phone
from tests.test_focus_phone_lift import FLAT, PERSON, sample
from tests.test_focus_phone_resume import CONFIG


HEAD = (213, 58, 279, 142)
TORSO = (120, 105, 318, 238)
UPRIGHT = (120, 130, 145, 161)


def live_visit(*, pick_up_again=True):
    """One app opening. No typing, wrist landmarks, or second iOS event."""
    live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
    report = phone(0, "抖音")
    live.ingest([replace(report, values={**report.values, "unlocked_at_report": True})],
                received_utc=START)
    for i in range(56):
        t = i / 2
        lifted = t < 10 or (t >= 16 and pick_up_again)
        # A few complete silhouettes, then only a head or overlapping parts.
        people = ((PERSON,) if i % 16 in (3, 4) else
                  (HEAD, TORSO) if i % 3 == 0 else (HEAD,))
        batch = [sample(t, UPRIGHT if lifted else FLAT, people=people)]
        if i % 4 == 0:
            batch.append(pc(t))
        if t == 26:
            batch.append(phone(t, None, "locked", "device_locked"))
        live.ingest(batch, received_utc=at(t))
        live.advance(at(t))
        yield t, live.preview(at(t + .1))["relation"]


class PhoneVisionContinuityTests(TestCase):
    def test_only_one_missing_silhouette_with_phone_can_hold_a_live_warning(self):
        for missing, expected in (({12}, "present"), ({11, 12}, "absent")):
            bridge = InteractionEvidence(focus_demo=True)
            live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
            report = phone(0, "TikTok")
            for i in range(13):
                t = i / 2
                batch = [sample(t, UPRIGHT, people=() if i in missing else (PERSON,))]
                if i % 4 == 0:
                    batch.append(pc(t))
                if i == 0:
                    batch.append(replace(report, values={**report.values, "unlocked_at_report": True}))
                bridge.ingest(batch, at(t), include_camera=True)
                presence, basis = bridge.focus_presence(at(t), CONFIG)
                live.ingest(batch, received_utc=at(t))
                live.advance(at(t))
            self.assertEqual(presence, expected)
            row = live.preview(at(t + .1))
            if len(missing) == 1:
                self.assertEqual(basis, "phone_occlusion")
                self.assertEqual(row["relation"], UNRELATED)
                self.assertIsNone(bridge.focus_change(row, set(), presence, row["phone_context"]))
            else:
                self.assertNotEqual(row["relation"], UNRELATED)

    def test_reacquire_only_after_new_matching_exposures_across_bin_boundaries(self):
        for offset in range(4):
            for second, recover in ((UPRIGHT, True), (FLAT, False), ((238, 108, 263, 139), False)):
                with self.subTest(offset=offset, second=second):
                    live = LiveFocus(TASK, start_utc=at(-offset / 2), config=CONFIG, incremental=True)
                    report = phone(0, "TikTok")
                    for i in range(48):
                        t = i / 2
                        box = UPRIGHT if t < 8 else None if t < 15 else second
                        batch = [sample(t, box)]
                        if i % 4 == 0:
                            batch.append(pc(t))
                        if i == 0:
                            batch.append(replace(report, values={**report.values, "unlocked_at_report": True}))
                        live.ingest(batch, received_utc=at(t))
                        live.advance(at(t))
                        relation = live.preview(at(t + .1))["relation"]
                        if 11 <= t < 16:
                            self.assertNotEqual(relation, UNRELATED)
                        if t >= 17:
                            self.assertEqual(relation == UNRELATED, recover)

    def test_partial_person_boxes_do_not_cancel_a_confirmed_phone_visit(self):
        for t, relation in live_visit():
            if 2.5 <= t < 10 or 18.5 <= t < 26:
                self.assertEqual(relation, UNRELATED, t)
            if 10.5 <= t < 16 or t >= 26:
                self.assertEqual(relation, WORK, t)

    def test_changing_person_boxes_do_not_reactivate_a_flat_phone(self):
        for t, relation in live_visit(pick_up_again=False):
            if t >= 10.5:
                self.assertEqual(relation, WORK, t)
