"""Synthetic same-frame Hand ROI tests; no camera, model files or cloud calls."""
from copy import deepcopy
import hashlib
import json
import unittest

import numpy as np

from data_collection.Camera.hand_roi import HandROIProcessor


def fixture():
    frame=np.arange(240*320*3,dtype=np.uint8).reshape(240,320,3)
    digest=hashlib.sha256(frame.tobytes()).hexdigest()
    positions={11:(.4,.25),12:(.6,.25),13:(.4,.45),14:(.6,.45),15:(.4,.6),16:(.6,.6)}
    points=[{'landmark_id':identifier,'pose_index':0,'x':x,'y':y,'z':0.,
             'visibility':.99,'presence':.99,'reliable':True,'reliability_status':'RELIABLE',
             'analysis_x':x,'analysis_y':y,'reliability_reasons':[]} for identifier,(x,y) in positions.items()]
    pose={'status':'OK','pose_count':1,'landmarks':points,'config':{'reliability_enabled':True,
          'source_frame_id':42,'source_session_id':'synthetic-session','source_frame_sha256':digest}}
    full={'model_name':'yolo26m.pt','inference_status':'OK','inference_ms':5.,'raw_detections':[], 'config':{},'error':''}
    meta={'frame_id':42,'session_id':'synthetic-session','sample_id':'synthetic-sample',
          'timestamp_utc':'2099-01-01T00:00:00Z','camera_status':'CONNECTED','source_frame_sha256':digest}
    return frame,pose,full,meta


def point(pose,identifier):
    return next(p for p in pose['landmarks'] if p['landmark_id']==identifier)


def box(name='cell phone',coords=(3.,4.,15.,20.),confidence=.9):
    return {'class_id':67 if name=='cell phone' else 39,'class_name':name,
            'confidence':confidence,'bbox_xyxy':list(coords),'bbox_x1':coords[0],
            'bbox_y1':coords[1],'bbox_x2':coords[2],'bbox_y2':coords[3]}


class Detector:
    def __init__(self,results=None):
        self.calls=[]
        self.results=results

    def __call__(self,pixels):
        self.calls.append(pixels.copy())
        value=self.results[len(self.calls)-1] if self.results is not None else []
        if isinstance(value,Exception): raise value
        if isinstance(value,dict) and 'inference_status' in value: return deepcopy(value)
        return {'model_name':'yolo26m.pt','raw_detections':deepcopy(value),'inference_status':'OK',
                'inference_ms':2.,'config':{'conf':.25,'iou':.5,'imgsz':320},'error':''}


class HandROITests(unittest.TestCase):
    def run_frame(self,pose_change=None,full_change=None,meta_change=None,results=None,**settings):
        frame,pose,full,meta=fixture()
        if pose_change: pose_change(pose)
        if full_change: full_change(full)
        if meta_change: meta_change(meta)
        infer=Detector(results)
        output=HandROIProcessor(infer,'yolo26m.pt',**settings).process(frame,pose=pose,full_frame=full,meta=meta)
        return output,infer,(frame,pose,full,meta)

    def test_two_reliable_wrists_get_independent_same_frame_regions_and_timings(self):
        output,infer,(frame,_,_,meta)=self.run_frame(results=[[box()],[box('bottle')]])
        self.assertEqual(output['status'],'ROI_OK')
        self.assertEqual([r['hand'] for r in output['rois']],['left','right'])
        self.assertEqual(output['roi_count'],2)
        self.assertEqual(output['additional_inference_ms'],4.)
        self.assertEqual(output['detection_count'],2)
        self.assertGreaterEqual(output['total_ms'],0)
        self.assertTrue(output['full_frame_reused'])
        for roi,pixels in zip(output['rois'],infer.calls):
            x1,y1,x2,y2=roi['roi_xyxy']
            np.testing.assert_array_equal(pixels,frame[y1:y2,x1:x2])
            self.assertEqual(roi['frame_id'],meta['frame_id'])
            self.assertEqual(roi['sample_id'],meta['sample_id'])
        self.assertNotEqual(output['rois'][0]['roi_id'],output['rois'][1]['roi_id'])
        json.dumps(output,allow_nan=False)

    def test_only_reliable_side_runs_without_fabricating_opposite_coordinates(self):
        for missing,kept in ((15,'right'),(16,'left')):
            with self.subTest(missing=missing):
                output,infer,_=self.run_frame(lambda p:point(p,missing).update(
                    reliable=False,reliability_status='OCCLUDED',analysis_x=None,analysis_y=None))
                self.assertEqual([r['hand'] for r in output['rois']],[kept])
                self.assertEqual(len(infer.calls),1)

    def test_no_reliable_wrists_reuses_full_frame_without_extra_inference(self):
        def invalidate(pose):
            for identifier in (15,16): point(pose,identifier).update(reliable=False,reliability_status='UNKNOWN')
        output,infer,_=self.run_frame(invalidate)
        self.assertEqual(output['status'],'FULL_FRAME_FALLBACK')
        self.assertEqual(output['fallback_reason'],'no_current_reliable_wrists')
        self.assertEqual(infer.calls,[])
        self.assertIsNone(output['detection_count'])
        self.assertIsNone(output['comparison']['roi_phone_count'])
        self.assertEqual(output['additional_inference_ms'],0.)

    def test_no_pose_skipped_failed_disabled_are_not_reused_as_current_wrists(self):
        for status in ('NO_POSE','SKIPPED','ERROR','DISABLED','NOT_RUN','UNAVAILABLE'):
            with self.subTest(status=status):
                output,infer,_=self.run_frame(lambda p:p.update(status=status))
                self.assertEqual(output['status'],'FULL_FRAME_FALLBACK')
                self.assertEqual(output['fallback_reason'],'pose_'+status.lower())
                self.assertEqual(infer.calls,[])

    def test_source_identity_pixels_and_filter_enablement_must_match(self):
        changes=[({'source_frame_id':41},'pose_source_identity_mismatch'),
                 ({'source_session_id':'old'},'pose_source_identity_mismatch'),
                 ({'source_frame_sha256':'old'},'pose_source_pixels_mismatch'),
                 ({'reliability_enabled':False},'reliability_filter_not_enabled')]
        for changes,reason in changes:
            with self.subTest(changes=changes):
                output,infer,_=self.run_frame(lambda p:p['config'].update(changes))
                self.assertEqual(output['fallback_reason'],reason)
                self.assertEqual(infer.calls,[])
        output,infer,_=self.run_frame(meta_change=lambda m:m.update(source_frame_sha256='old'))
        self.assertEqual(output['fallback_reason'],'pose_source_pixels_mismatch')
        self.assertEqual(infer.calls,[])

    def test_ambiguous_scene_camera_motion_and_multiple_poses_fail_closed(self):
        for change in (lambda p:p['config'].update(scene_ambiguity='multiple_people'),
                       lambda p:p.update(pose_count=2),
                       lambda p:p['landmarks'].append({**deepcopy(p['landmarks'][0]),'pose_index':1}),
                       lambda p:p.update(reliability_status='UNKNOWN')):
            output,infer,_=self.run_frame(change)
            self.assertEqual(output['status'],'FULL_FRAME_FALLBACK')
            self.assertEqual(infer.calls,[])
        output,infer,_=self.run_frame(meta_change=lambda m:m.update(camera_motion_status='CAMERA_MOTION_SUSPECTED'))
        self.assertEqual(output['fallback_reason'],'camera_motion_suspected')
        self.assertEqual(infer.calls,[])
        output,_,_=self.run_frame(meta_change=lambda m:m.update(camera_motion_status='UNDETERMINED'))
        self.assertEqual(output['status'],'ROI_OK')

    def test_declared_source_dimensions_cannot_silently_change_coordinate_space(self):
        output,infer,_=self.run_frame(meta_change=lambda m:m.update(frame_width=640))
        self.assertEqual(output['fallback_reason'],'pose_source_dimensions_mismatch')
        self.assertEqual(infer.calls,[])
        output,infer,_=self.run_frame(lambda p:p['config'].update(pose_input={'source_size':[640,480]}))
        self.assertEqual(output['fallback_reason'],'pose_source_dimensions_mismatch')
        self.assertEqual(infer.calls,[])

    def test_nan_missing_analysis_outside_and_conflicting_reliability_never_create_roi(self):
        cases=({'analysis_x':float('nan')},{'analysis_y':None},{'analysis_x':1.},
               {'x':None},{'score_qualified':False},{'reliability_status':'OCCLUDED'},
               {'reliability_reasons':['possible_left_right_identity_swap']})
        for change in cases:
            with self.subTest(change=change):
                output,infer,_=self.run_frame(lambda p:point(p,15).update(change))
                self.assertEqual([r['hand'] for r in output['rois']],['right'])
                self.assertEqual(len(infer.calls),1)

    def test_duplicate_wrist_is_ambiguous_without_suppressing_valid_other_side(self):
        output,infer,_=self.run_frame(lambda p:p['landmarks'].append(deepcopy(point(p,15))))
        self.assertEqual([r['hand'] for r in output['rois']],['right'])
        self.assertIn('duplicate_landmark_id',output['hand_status']['left']['reasons'])
        self.assertEqual(output['hand_status']['left']['status'],'UNKNOWN')
        self.assertEqual(len(infer.calls),1)

    def test_raw_classes_and_native_coordinates_preserved_with_explicit_source_mapping(self):
        detections=[box('bottle'),box('cell phone',(7.,8.,20.,25.),.4),box('chair',(1.,1.,10.,12.),.3)]
        output,_,_=self.run_frame(results=[detections,[]])
        roi=output['rois'][0]; left,top,_,_=roi['roi_xyxy']
        self.assertEqual(roi['raw_detections'],detections)
        self.assertEqual([r['class_name'] for r in roi['mapped_detections']],['bottle','cell phone','chair'])
        for native,mapped in zip(detections,roi['mapped_detections']):
            x1,y1,x2,y2=native['bbox_xyxy']
            self.assertEqual(mapped['bbox_xyxy'],[x1+left,y1+top,x2+left,y2+top])
            self.assertEqual(mapped['bbox_roi_xyxy'],native['bbox_xyxy'])
            self.assertEqual(mapped['confidence'],native['confidence'])
            self.assertEqual(mapped['detection_source'],'left_hand_roi')
            self.assertEqual(mapped['model_name'],'yolo26m.pt')

    def test_overlapping_hand_crops_do_not_count_raw_phone_boxes_as_two_independent_candidates(self):
        def align(pose):
            for identifier,xy in ((14,(.4,.45)),(16,(.4,.6))):
                point(pose,identifier).update(x=xy[0],y=xy[1],analysis_x=xy[0],analysis_y=xy[1])
        output,_,_=self.run_frame(align,results=[[box()],[box()]])
        comparison=output['comparison']
        self.assertEqual(comparison['roi_phone_detection_count'],2)
        self.assertEqual(comparison['roi_phone_count'],1)
        self.assertEqual(comparison['roi_only_phone_candidate_count'],1)
        self.assertEqual(len(comparison['roi_phone_candidates'][0]['supporting_detections']),2)
        self.assertEqual(len(output['rois'][0]['raw_detections']),1)
        self.assertEqual(len(output['rois'][1]['raw_detections']),1)

    def test_phone_at_different_locations_is_not_silently_merged(self):
        output,_,_=self.run_frame(results=[[box()],[box()]])
        self.assertEqual(output['comparison']['roi_phone_count'],2)
        self.assertEqual(output['comparison']['roi_only_phone_candidate_count'],2)

    def test_full_frame_phone_and_roi_phone_spatial_match_is_not_a_new_phone(self):
        output,_,inputs=self.run_frame(results=[[box()],[]])
        detected=output['rois'][0]['mapped_detections'][0]
        frame,pose,full,meta=inputs
        full['raw_detections']=[deepcopy(detected)]
        result=HandROIProcessor(Detector([[box()],[]]),'yolo26m.pt').process(frame,pose=pose,full_frame=full,meta=meta)
        self.assertEqual(result['comparison']['full_frame_phone_count'],1)
        self.assertEqual(result['comparison']['roi_only_phone_candidate_count'],0)

    def test_roi_exception_and_error_results_are_isolated_without_losing_baseline(self):
        for bad in (RuntimeError('synthetic failure'),{'inference_status':'ERROR','raw_detections':None,'error':'failure'}):
            output,infer,(_,_,full,_)=self.run_frame(results=[bad,[box('bottle')]])
            self.assertEqual(output['status'],'ROI_PARTIAL')
            self.assertEqual(len(infer.calls),2)
            self.assertIsNone(output['rois'][0]['raw_detections'])
            self.assertEqual(output['rois'][1]['raw_detections'][0]['class_name'],'bottle')
            self.assertEqual(full['raw_detections'],[])
            self.assertEqual(output['comparison']['status'],'PARTIAL_ROI')

    def test_zero_detections_and_all_failed_regions_have_different_status_and_counts(self):
        normal,_,_=self.run_frame()
        self.assertEqual(normal['status'],'ROI_OK')
        self.assertEqual(normal['detection_count'],0)
        self.assertEqual(normal['comparison']['roi_phone_count'],0)
        failed,_,_=self.run_frame(results=[RuntimeError('one'),RuntimeError('two')])
        self.assertEqual(failed['status'],'ROI_ERROR')
        self.assertIsNone(failed['detection_count'])
        self.assertIsNone(failed['comparison']['roi_phone_count'])
        self.assertGreaterEqual(failed['additional_inference_ms'],0.)
        self.assertTrue(all(roi['inference_timing_source']=='processor_callback_wall_fallback' for roi in failed['rois']))
        self.assertTrue(all(roi['inference_ms'] is not None for roi in failed['rois']))

    def test_invalid_mapping_keeps_raw_evidence_and_does_not_clamp_fake_source_boxes(self):
        native=box(coords=(-5.,0.,15.,20.))
        output,_,_=self.run_frame(results=[[native],[]])
        roi=output['rois'][0]
        self.assertEqual(roi['inference_status'],'OK')
        self.assertEqual(roi['mapping_status'],'ERROR')
        self.assertEqual(roi['raw_detections'],[native])
        self.assertIsNone(roi['mapped_detections'])
        self.assertIn('outside crop bounds',roi['error'])

    def test_baseline_failure_does_not_turn_roi_candidate_into_verified_improvement(self):
        output,_,_=self.run_frame(full_change=lambda f:f.update(inference_status='ERROR',raw_detections=None),
                                 results=[[box()],[]])
        self.assertEqual(output['comparison']['status'],'UNAVAILABLE_FULL_FRAME')
        self.assertIsNone(output['comparison']['full_frame_phone_count'])
        self.assertIsNone(output['comparison']['roi_only_phone_candidates'])
        self.assertEqual(output['comparison']['roi_phone_count'],1)

    def test_no_elbow_does_not_fabricate_one_and_uses_dynamic_body_or_image_scale(self):
        def hide(pose):
            pose['landmarks']=[p for p in pose['landmarks'] if p['landmark_id'] in (15,16)]
        output,_,_=self.run_frame(hide)
        self.assertTrue(all(r['scale_source']=='image_fraction' for r in output['rois']))
        self.assertTrue(all(r['reliable_elbow_xy'] is None for r in output['rois']))
        output,_,_=self.run_frame(lambda p:point(p,13).update(reliable=False))
        self.assertEqual(output['rois'][0]['scale_source'],'reliable_upper_body')

    def test_border_wrist_crops_are_clipped_but_remain_current_and_valid(self):
        def border(pose):
            for identifier in (13,15): point(pose,identifier).update(x=.001,y=.001,analysis_x=.001,analysis_y=.001)
        output,_,_=self.run_frame(border)
        roi=output['rois'][0]
        self.assertIn('left',roi['clipped_sides'])
        self.assertIn('top',roi['clipped_sides'])
        self.assertEqual(roi['roi_xyxy'][:2],[0,0])
        self.assertEqual(output['status'],'ROI_OK')

    def test_inputs_and_original_pixels_are_not_mutated_even_by_callback(self):
        frame,pose,full,meta=fixture()
        original=frame.copy(); snapshot=deepcopy((pose,full,meta))
        def mutating(pixels):
            pixels[:]=0
            return {'model_name':'yolo26m.pt','inference_status':'OK','raw_detections':[], 'inference_ms':1.}
        HandROIProcessor(mutating,'yolo26m.pt').process(frame,pose=pose,full_frame=full,meta=meta)
        np.testing.assert_array_equal(frame,original)
        self.assertEqual((pose,full,meta),snapshot)

    def test_frame_resize_scales_crops_with_scene_without_fixed_desk_coordinates(self):
        frame,pose,full,meta=fixture()
        first=HandROIProcessor(Detector(),'yolo26m.pt').process(frame,pose=pose,full_frame=full,meta=meta)
        large=np.repeat(np.repeat(frame,2,axis=0),2,axis=1)
        digest=hashlib.sha256(large.tobytes()).hexdigest()
        pose['config']['source_frame_sha256']=digest; meta['source_frame_sha256']=digest
        second=HandROIProcessor(Detector(),'yolo26m.pt').process(large,pose=pose,full_frame=full,meta=meta)
        for small,big in zip(first['rois'],second['rois']):
            self.assertTrue(all(abs(b-2*s)<=1 for s,b in zip(small['roi_xyxy'],big['roi_xyxy'])))

    def test_settings_and_empty_frames_rejected_without_inference(self):
        for settings in ({'size_multiplier':0},{'min_fraction':.8,'max_fraction':.2},
                         {'max_fraction':float('nan')},{'hand_offset':-1}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                HandROIProcessor(Detector(),'yolo26m.pt',**settings)
        with self.assertRaises(ValueError): HandROIProcessor(None,'yolo26m.pt')
        frame,pose,full,meta=fixture()
        with self.assertRaises(ValueError):
            HandROIProcessor(Detector(),'yolo26m.pt').process(np.zeros((0,0,3),np.uint8),pose=pose,full_frame=full,meta=meta)


if __name__=='__main__': unittest.main()
