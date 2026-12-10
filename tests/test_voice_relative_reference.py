"""Two-frame local relative references; no image/model/audio/API access."""
from copy import deepcopy
import unittest

from data_collection.Camera.voice_relative_reference import relative_reference


def anchor(name="laptop",confidence=.9,box=None):
    return {"class_name":name,"confidence":confidence,"bbox_xyxy":box or [100,40,220,180]}


class VoiceRelativeReferenceTests(unittest.TestCase):
    def test_actual_yolo_list_and_split_bbox_schemas_ground_same_side(self):
        source=[anchor()]
        current=[{"class_name":"computer","confidence":.8,
            "bbox_x1":105,"bbox_y1":40,"bbox_x2":225,"bbox_y2":180}]
        before=deepcopy((source,current))
        result=relative_reference([30,80,70,130],source,[35,80,75,130],current)
        self.assertEqual(result,{"trusted":True,"relation":"left_of","reference":"computer",
            "basis":"source_and_current_detection_geometry"})
        self.assertEqual((source,current),before)

    def test_project_canonical_monitor_and_box_alias_allow_screen_reference(self):
        source=[{"class_name":"tv","score":.7,"box":{"x1":100,"y1":40,"x2":220,"y2":180}}]
        current=[{"class_name":"monitor","confidence":.9,"bbox":[110,40,230,180]}]
        result=relative_reference([222,80,250,120],source,[232,80,260,120],current)
        self.assertEqual(result["relation"],"right_of")
        self.assertEqual(result["reference"],"screen")
        unified=[anchor("\u663e\u793a\u5668")]
        self.assertEqual(relative_reference([20,70,50,110],unified,[20,70,50,110],unified)["reference"],"screen")
        self.assertNotIn("held",result)
        self.assertNotIn("in_use",result)

    def test_two_pixel_margin_is_required_at_both_times(self):
        detections=[anchor()]
        self.assertIsNotNone(relative_reference([10,60,98,100],detections,[10,60,98,100],detections))
        for target in ([10,60,98.001,100],[10,60,100,100],[150,60,240,100]):
            with self.subTest(target=target):
                self.assertIsNone(relative_reference(target,detections,[10,60,98,100],detections))
                self.assertIsNone(relative_reference([10,60,98,100],detections,target,detections))

    def test_low_score_multiple_anchor_and_different_sides_fail_closed(self):
        target=[20,70,50,110]
        for candidates in ([],[anchor(confidence=.699)],[anchor(),anchor("tv")],
                           [anchor(confidence=float("nan"))],[anchor(confidence=True)]):
            with self.subTest(candidates=candidates):
                self.assertIsNone(relative_reference(target,candidates,target,[anchor()]))
                self.assertIsNone(relative_reference(target,[anchor()],target,candidates))
        self.assertIsNone(relative_reference(target,[anchor()],[230,70,270,110],[anchor()]))

    def test_invalid_target_or_high_confidence_anchor_coordinates_are_not_used(self):
        for box in (None,[-1,1,4,5],[1,1,1,5],[1,float("inf"),4,5],[False,1,4,5],"1,2,3,4"):
            with self.subTest(box=box):
                self.assertIsNone(relative_reference(box,[anchor()],[20,70,50,110],[anchor()]))
        invalid={"class_name":"monitor","confidence":.95,"bbox_xyxy":[100,40,90,180]}
        self.assertIsNone(relative_reference([20,70,50,110],[anchor(),invalid],[20,70,50,110],[anchor()]))
        cyclic={}
        cyclic["box"]=cyclic
        self.assertIsNone(relative_reference(cyclic,[anchor()],[20,70,50,110],[anchor()]))

    def test_mobile_devices_and_unrelated_objects_never_supply_screen_anchor(self):
        target=[20,70,50,110]
        for name in ("cell phone","tablet","person","speaker"):
            with self.subTest(name=name):
                self.assertIsNone(relative_reference(target,[anchor(name)],target,[anchor(name)]))
        mixed=[anchor(),anchor("person",box=[1,1,300,230])]
        self.assertEqual(relative_reference(target,mixed,target,mixed)["reference"],"computer")


if __name__=="__main__":unittest.main()
