"""Application grouping is versioned and does not rewrite raw observations."""
from copy import deepcopy
import unittest

from data_collection.Camera.camera_object_taxonomy import (
    TAXONOMY_VERSION, annotate_result, canonical_class, label_zh, normalize_evidence, taxonomy_definition, taxonomy_prompt,
)


class CameraObjectTaxonomyTests(unittest.TestCase):
    def test_computer_and_tv_labels_share_monitor_application_category(self):
        for value in ("laptop", "desktop", "monitor", "TV", "computer_display", "computer-screen", "笔记本电脑", "电视机"):
            with self.subTest(value=value):
                self.assertEqual(canonical_class(value), "monitor")
                self.assertEqual(label_zh(value), "显示器")

    def test_mobile_devices_keyboard_and_mouse_are_not_display_group(self):
        for value in ("phone", "mobile phone display", "iPhone 16 Pro Max", "手机屏幕"):
            self.assertEqual(canonical_class(value), "cell phone")
        for value in ("tablet", "tablet pc", "iPad Pro", "平板屏幕"):
            self.assertEqual(canonical_class(value), "tablet")
        self.assertEqual(canonical_class("keyboard"), "keyboard")
        self.assertEqual(canonical_class("computer mouse"), "mouse")

    def test_supported_camera_family_names_do_not_include_gimbals_or_arbitrary_pocket_objects(self):
        for value in ("camera", "DJI camera", "DJI Osmo Pocket 4p", "OSMO ACTION 5 PRO", "大疆相机"):
            self.assertEqual(canonical_class(value), "camera")
            self.assertEqual(label_zh(value), "相机")
        for value in ("DJI Osmo Mobile 7", "DJI Ronin", "pocket knife", "action figure"):
            self.assertNotEqual(canonical_class(value), "camera")
            self.assertFalse(normalize_evidence(value)["known_taxonomy_class"])

    def test_unfamiliar_named_objects_are_preserved_and_not_coarsely_scored_other(self):
        evidence = normalize_evidence("Wireless Router")
        self.assertEqual(evidence["raw_class"], "Wireless Router")
        self.assertEqual(evidence["canonical_class"], "wireless router")
        self.assertFalse(evidence["known_taxonomy_class"])
        self.assertEqual(evidence["taxonomy_version"], TAXONOMY_VERSION)
        self.assertEqual(canonical_class("unknown"), "uncertain")
        self.assertEqual(canonical_class("no_object"), "no_object")
        self.assertIsNone(canonical_class(None))

    def test_box_synonyms_group_container_without_absorbing_material(self):
        from data_collection.Camera.verification_scene_review import normalize_class

        for label in ("box", "boxes", "Cardboard Box", "cardboard-boxes", "纸箱", "纸盒"):
            with self.subTest(label=label):
                evidence = normalize_evidence(label)
                self.assertEqual(evidence["raw_class"], label)
                self.assertEqual(evidence["canonical_class"], "box")
                self.assertEqual(evidence["parent_class"], "container")
        self.assertEqual(canonical_class("cardboard"), "cardboard")
        self.assertEqual(canonical_class("cardboard sheet"), "cardboard sheet")
        self.assertEqual(normalize_class("cardboard box"), "box")
        self.assertEqual(normalize_class("纸箱"), "box")
        self.assertEqual(normalize_class("cardboard"), "cardboard")

    def test_projection_keeps_raw_labels_boxes_and_uncertainty_and_does_not_mutate_input(self):
        raw = {"status": "unknown", "object_class": None, "candidate_class": "laptop", "uncertainty": .8,
            "observed_objects": [{"object_class": "DJI Osmo Pocket 4p", "candidate_class": "camera", "uncertainty": .1,
                                  "bbox_xyxy": [2, 3, 12, 14], "visibility": "visible"}]}
        before = deepcopy(raw)
        result = annotate_result(raw)
        self.assertEqual(raw, before)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["candidate_class"], "laptop")
        self.assertEqual(result["canonical_candidate_class"], "monitor")
        self.assertEqual(result["observed_objects"][0]["object_class"], "DJI Osmo Pocket 4p")
        self.assertEqual(result["observed_objects"][0]["canonical_object_class"], "camera")
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"], [2, 3, 12, 14])
        self.assertEqual(result["observed_objects"][0]["uncertainty"], .1)

    def test_unknown_versions_and_invalid_names_fail_without_silent_migration(self):
        for value in ("", "\nmonitor", 12, "x"*101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_class(value)
        with self.assertRaises(ValueError):
            canonical_class("laptop", version="old_or_new_version")
        definition = taxonomy_definition()
        definition["classes"][0]["aliases"].append("not-a-real-alias")
        self.assertFalse(normalize_evidence("not-a-real-alias")["known_taxonomy_class"])

    def test_generic_prompt_contains_policy_not_individual_human_labels(self):
        prompt = taxonomy_prompt()
        self.assertIn(TAXONOMY_VERSION, prompt)
        self.assertIn("Mobile phones and tablets", prompt)
        self.assertIn("Keyboard and mouse remain separate", prompt)
        self.assertNotIn("4p", prompt)
        self.assertNotIn("source_id", prompt)

    def test_reported_model_names_use_exact_aliases_without_screen_substring_matching(self):
        for value in ("display screen", "screen", "display", "lcd screen", "television set", "computer display screen"):
            self.assertEqual(canonical_class(value), "monitor")
        for value, expected in (("plastic water bottle", "bottle"), ("chair back", "chair"),
                                ("cable bundle", "wire"), ("paper sheet", "paper")):
            self.assertEqual(canonical_class(value), expected)
        for value in ("phone screen", "mobile phone display", "tablet screen", "camera screen", "camera display",
                      "dji osmo pocket screen", "screen protector", "display case", "keyboard display"):
            self.assertNotEqual(canonical_class(value), "monitor")


if __name__ == "__main__":
    unittest.main()
