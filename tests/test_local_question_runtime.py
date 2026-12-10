"""Production runtime wiring with synthetic detections and no external I/O."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime
from tests.test_ai_discovery_runtime import SceneEngine
from tests.test_local_question_fallback import fixture as local_fixture,descriptor
from tests.test_voice_interaction_gate import fixture as hand_fixture


class LocalQuestionRuntimeTests(unittest.TestCase):
    def exercise(self, *, fallback=True, interaction=True):
        with TemporaryDirectory() as temporary:
            args=get_args(['--ai-verification','mock','--ai-scene-discovery','--local-voice-feedback','--verification-comparison',
                '--verification-operational-policy','local_then_ai',
                '--verification-dir',str(Path(temporary)/'verification'),
                *([] if fallback else ['--no-voice-local-fallback'])])
            voice=SimpleNamespace(close=lambda:None)
            engine=SceneEngine()
            # Constructor is substituted so this wiring test cannot instantiate
            # an audio engine. The separate end-to-end test uses a real worker.
            with patch('data_collection.Camera.recognition_voice_preview.LocalVoicePreviewFeedback',return_value=voice):
                runtime=VerificationRuntime(args,temporary,engine=engine)
            try:
                for number in range(1,8):
                    meta,verification,raw=local_fixture(number)
                    obj=verification['objects'][0]
                    obj.update({key:meta[key] for key in ('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')})
                    obj['local_track_features']=descriptor()
                    engine.result=verification
                    _,pose,roi,_=hand_fixture(number)
                    identity={key:meta[key] for key in ('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')}
                    pose['config'].update(source_frame_id=number,source_frame_sha256=meta['source_frame_sha256'])
                    roi.update(identity)
                    for region in roi['rois']:
                        region.update(identity)
                        if not interaction:region['wrist_xy']=[250.,200.]
                    if not interaction:
                        for point in pose['landmarks']:
                            if point['landmark_id'] in (15,16):point.update(x=250/320,y=200/240,analysis_x=250/320,analysis_y=200/240)
                    result=runtime.process(np.zeros((240,320,3),np.uint8),meta,
                        {'inference_status':'OK','model_name':'yolo26m.pt','raw_detections':raw},pose,{},roi)
                    self.assertNotEqual(result['ai_scene_discovery']['status'],'ERROR',result['ai_scene_discovery'])
                    if number<6:self.assertEqual(result['question_targets'],[])
                if fallback:
                    self.assertEqual(len(result['question_targets']),1)
                    self.assertEqual(result['question_targets'][0]['source_kind'],'local_detection')
                    self.assertEqual(result['question_interaction']['decisions'][0]['eligible'],interaction)
                    self.assertTrue(runtime.local_question_memory.flush(2.))
                    refs=runtime.local_question_memory.stats()['recent_record_refs']
                    self.assertEqual(len(refs),1)
                    record=runtime.discovery_memory_store.get(refs[0]['record_id'])
                    self.assertEqual(record['verification_status'],'LOCAL_CANDIDATE')
                    self.assertIsNone(record['ai_result']);self.assertIsNone(record['object_class'])
                    self.assertEqual(record['source']['frame_id'],6)
                    self.assertEqual(record['local_result']['model_name'],'yolo26m.pt')
                else:
                    self.assertIsNone(runtime.local_question_memory)
                    self.assertEqual(result['question_targets'],[])
                self.assertFalse(list(Path(temporary).rglob('*.png')))
                self.assertFalse(list(Path(temporary).rglob('*.wav')))
            finally:runtime.close()

    def test_pending_cloud_runtime_emits_local_targets_and_current_interaction(self):self.exercise()
    def test_background_target_is_not_eligible_to_speak(self):self.exercise(interaction=False)
    def test_fallback_can_be_disabled_without_disabling_local_or_ai(self):self.exercise(fallback=False)


if __name__=='__main__':unittest.main()
