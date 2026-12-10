"""Synthetic safe-crop fallbacks; no camera, cloud, pixels saved or thresholds changed."""
from copy import deepcopy
import unittest

import numpy as np

from data_collection.Camera import pose_input as INPUT


def yolo(*boxes):
    return {"inference_status":"OK", "raw_detections":[
        {"class_id":0,"class_name":"person","confidence":.95,"bbox_xyxy":list(box)} for box in boxes]}


def raw_pose():
    return {"status":"OK","pose_count":1,"config":{},"landmarks":[
        {"landmark_id":identifier,"pose_index":0,"x":x,"y":y,"z":-.1,
         "score_qualified":True,"reliable":True,"visibility":.95,"presence":.95}
        for identifier,x,y in ((11,.4,.3),(12,.6,.3),(13,.35,.45),(14,.65,.45),
                               (15,.3,.6),(16,.7,.6))]}


class SafeCropTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.arange(240*320*3,dtype=np.uint32).reshape(240,320,3).astype(np.uint8)

    def crop(self):
        pixels,meta=INPUT.prepare_safe_pose_input(self.frame,yolo((100,80,220,180)),padding=.25)
        return pixels,meta,INPUT.map_pose_to_frame(raw_pose(),meta)

    def test_safe_interior_crop_reuses_original_transform_and_source_pixels(self):
        output=yolo((100,80,220,180))
        old_pixels,old=INPUT.prepare_pose_input(self.frame,output,mode="person_crop",padding=.25)
        pixels,meta=INPUT.prepare_safe_pose_input(self.frame,output,padding=.25)
        np.testing.assert_array_equal(pixels,old_pixels)
        self.assertEqual(meta['roi_xyxy'],old['roi_xyxy'])
        self.assertEqual(meta['roi_xyxy'],[70,55,250,205])
        self.assertEqual(meta['candidate_actual_mode'],'person_crop')
        self.assertEqual(meta['safe_crop_policy'],INPUT.SAFE_CROP_VERSION)
        self.assertFalse(meta['extremities_containment_guaranteed'])
        self.assertFalse(meta['input_was_resized'])
        self.assertFalse(np.shares_memory(pixels,self.frame))

    def test_clipped_margin_uses_full_source_without_changing_legacy_crop(self):
        output=yolo((1,20,160,220))
        _,old=INPUT.prepare_pose_input(self.frame,output,mode='person_crop')
        pixels,meta=INPUT.prepare_safe_pose_input(self.frame,output)
        self.assertEqual(old['actual_mode'],'person_crop')
        self.assertEqual(meta['actual_mode'],'full_frame')
        self.assertEqual(meta['fallback_reason'],INPUT.PADDING_FALLBACK_REASON)
        self.assertEqual(meta['clipped_sides'],['left','top','bottom'])
        self.assertEqual(meta['candidate_roi_xyxy'],old['roi_xyxy'])
        self.assertEqual(meta['roi_xyxy'],[0,0,320,240])
        self.assertTrue(meta['no_extra_crop_truncation'])
        self.assertFalse(meta['extremities_containment_guaranteed'])
        np.testing.assert_array_equal(pixels,self.frame)
        mapped=INPUT.map_pose_to_frame(raw_pose(),meta)
        self.assertAlmostEqual(mapped['landmarks'][0]['x'],.4)
        self.assertEqual(mapped['landmarks'][0]['model_x'],.4)

    def test_person_boundary_without_clipped_padding_still_uses_full_frame(self):
        pixels,meta=INPUT.prepare_safe_pose_input(self.frame,yolo((0,40,180,220)),padding=0)
        self.assertEqual(meta['clipped_sides'],[])
        self.assertEqual(meta['fallback_reason'],INPUT.SOURCE_BOUNDARY_FALLBACK_REASON)
        self.assertEqual(meta['actual_mode'],'full_frame')
        np.testing.assert_array_equal(pixels,self.frame)

    def test_existing_full_frame_fallbacks_remain_explicit_and_ambiguous(self):
        for output,reason in ((yolo((20,10,300,230)),'expanded_box_covers_full_frame'),
                              (yolo((100,80,220,180),(30,30,90,150)),'multiple_people'),
                              (yolo(),'no_person'),(None,'current_yolo_unavailable')):
            with self.subTest(reason=reason):
                pixels,meta=INPUT.prepare_safe_pose_input(self.frame,output)
                self.assertEqual(meta['fallback_reason'],reason)
                self.assertEqual(meta['actual_mode'],'full_frame')
                self.assertEqual(INPUT.pose_needs_full_frame_retry(raw_pose(),meta),None)
                np.testing.assert_array_equal(pixels,self.frame)

    def test_explicit_full_frame_is_identity_and_never_retries(self):
        pixels,meta=INPUT.prepare_safe_pose_input(self.frame,None,mode='full_frame')
        self.assertEqual(meta['fallback_reason'],'')
        self.assertIsNone(INPUT.pose_needs_full_frame_retry({'status':'ERROR'},meta))
        np.testing.assert_array_equal(pixels,self.frame)

    def test_reliable_interior_wrists_need_no_retry_and_mapping_is_not_reapplied(self):
        _,meta,mapped=self.crop()
        before=deepcopy((meta,mapped))
        self.assertIsNone(INPUT.pose_needs_full_frame_retry(mapped,meta))
        self.assertEqual((meta,mapped),before)
        self.assertAlmostEqual(mapped['landmarks'][-1]['x'],(70+.7*180)/320)
        self.assertEqual(mapped['landmarks'][-1]['model_x'],.7)

    def test_missing_or_low_score_one_wrist_requests_uncertainty_fallback(self):
        for alteration in ('missing','unqualified','nonfinite'):
            with self.subTest(alteration=alteration):
                _,meta,mapped=self.crop()
                if alteration=='missing': mapped['landmarks']=[p for p in mapped['landmarks'] if p['landmark_id']!=16]
                if alteration=='unqualified': mapped['landmarks'][-1]['score_qualified']=False
                if alteration=='nonfinite': mapped['landmarks'][-1]['x']=None
                before=deepcopy((mapped,meta))
                self.assertEqual(INPUT.pose_needs_full_frame_retry(mapped,meta),INPUT.RETRY_MISSING_WRIST_REASON)
                self.assertEqual((mapped,meta),before)

    def test_unavailable_pose_needs_single_full_frame_attempt_not_recursion(self):
        _,meta,_=self.crop()
        for status in ('NO_POSE','ERROR','UNAVAILABLE','NOT_RUN'):
            self.assertEqual(INPUT.pose_needs_full_frame_retry({'status':status,'landmarks':[]},meta),INPUT.RETRY_NO_POSE_REASON)
        _,full=INPUT.prepare_safe_pose_input(self.frame,None,mode='full_frame')
        self.assertIsNone(INPUT.pose_needs_full_frame_retry({'status':'ERROR'},full))

    def test_upper_limb_boundary_and_outside_crop_not_fake_clamped(self):
        for model_x in (0.,1.,-.1):
            with self.subTest(model_x=model_x):
                _,meta,_=self.crop()
                raw=raw_pose(); raw['landmarks'][2]['x']=model_x
                mapped=INPUT.map_pose_to_frame(raw,meta)
                self.assertEqual(INPUT.pose_needs_full_frame_retry(mapped,meta),INPUT.RETRY_UPPER_LIMB_BOUNDARY_REASON)
                self.assertEqual(mapped['landmarks'][2]['model_x'],model_x)
                self.assertEqual(raw['landmarks'][2]['x'],model_x)

    def test_unverified_mapping_or_corrupt_transform_requests_safe_retry(self):
        _,meta,mapped=self.crop()
        self.assertEqual(INPUT.pose_needs_full_frame_retry(raw_pose(),meta),INPUT.RETRY_MAPPING_REASON)
        invalid=deepcopy(meta); invalid['roi_xyxy']=[-1,0,300,200]
        self.assertEqual(INPUT.pose_needs_full_frame_retry(mapped,invalid),INPUT.RETRY_TRANSFORM_REASON)

    def test_wrist_inside_but_qualified_hand_tip_outside_crop_requests_retry(self):
        _,meta,_=self.crop()
        # All wrists remain inside the crop, while an existing coarse Pose
        # fingertip lies beyond it but still maps inside the source image.
        for identifier in range(17,23):
            with self.subTest(landmark_id=identifier):
                raw=raw_pose()
                tip={"landmark_id":identifier,"pose_index":0,"x":1.05,"y":.6,"z":-.1,
                     "score_qualified":True,"reliable":True,"visibility":.95,"presence":.95}
                raw['landmarks'].append(tip)
                mapped=INPUT.map_pose_to_frame(raw,meta)
                self.assertLess(mapped['landmarks'][-1]['x'],1.)
                self.assertEqual(INPUT.pose_needs_full_frame_retry(mapped,meta),INPUT.RETRY_UPPER_LIMB_BOUNDARY_REASON)
                self.assertEqual(mapped['landmarks'][-1]['model_x'],1.05)
                tip['score_qualified']=False
                unqualified=INPUT.map_pose_to_frame(raw,meta)
                self.assertIsNone(INPUT.pose_needs_full_frame_retry(unqualified,meta))
        # No fingertip coordinates are added when the model did not return any.
        mapped=INPUT.map_pose_to_frame(raw_pose(),meta)
        self.assertEqual(len(mapped['landmarks']),6)
        self.assertIsNone(INPUT.pose_needs_full_frame_retry(mapped,meta))

    def test_duplicate_wrist_or_multiple_pose_does_not_pick_a_favorable_identity(self):
        _,meta,mapped=self.crop()
        duplicate=deepcopy(mapped); duplicate['landmarks'].append(deepcopy(duplicate['landmarks'][-1]))
        self.assertEqual(INPUT.pose_needs_full_frame_retry(duplicate,meta),INPUT.RETRY_AMBIGUITY_REASON)
        extra=deepcopy(mapped); extra['landmarks'][-1]['pose_index']=1
        self.assertEqual(INPUT.pose_needs_full_frame_retry(extra,meta),INPUT.RETRY_AMBIGUITY_REASON)

    def test_person_roi_moves_with_detection_and_thresholds_are_not_relaxed(self):
        _,first=INPUT.prepare_safe_pose_input(self.frame,yolo((100,80,220,180)),padding=.1)
        _,second=INPUT.prepare_safe_pose_input(self.frame,yolo((120,70,240,170)),padding=.1)
        self.assertNotEqual(first['roi_xyxy'],second['roi_xyxy'])
        self.assertEqual(first['min_person_confidence'],.5)
        self.assertEqual(second['min_person_confidence'],.5)


if __name__=='__main__': unittest.main()
