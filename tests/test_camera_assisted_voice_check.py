"""Context-only local speech helper, with only the SAPI process substituted."""
from copy import deepcopy
from datetime import datetime,timezone
import json
import subprocess
import threading
import time
from types import SimpleNamespace
import unittest
from uuid import uuid4

from data_collection.Camera.camera_assisted_voice_check import AssistedVoiceCheck,QUESTION
from data_collection.Camera.recognition_voice_feedback import SapiLocalVoice


def source():return {"session_id":"run_"+uuid4().hex[:12],"frame_id":180,"sample_id":uuid4().hex,
    "timestamp_utc":datetime.now(timezone.utc).isoformat(),"source_frame_sha256":"a"*64,
    "received_monotonic":time.monotonic()}


def completed(text="It is a camera.",confidence=.99,status="recognized"):
    return SimpleNamespace(returncode=0,stdout=json.dumps({"status":status,"text":text,
        "confidence":confidence,"diagnostics":{"recognized_grammar":"commands","private":"DO NOT STORE"}}))


class AssistedVoiceCheckTests(unittest.TestCase):
    def test_live_video_canvas_keeps_its_dimensions_when_voice_prompt_wraps(self):
        import cv2
        import numpy as np
        from data_collection.Camera.camera_ai_value_live import ARMS, _view

        frame = np.full((240, 320, 3), 73, dtype=np.uint8)
        meta = source()
        outputs = {arm: {"status": "OK", "predictions": []} for arm in ARMS}
        state = {"participant_start": {"trial_started": True}}
        normal = _view(frame, outputs, meta, state, 1, 30, cv2, np)
        speaking = _view(frame, outputs, meta, {
            **state, "assisted_voice_prompt": "请说一个词 camera、phone、bottle 或 speaker。" * 8,
        }, 1, 30, cv2, np)
        ready = _view(frame, outputs, meta, {
            "participant_start": {"trial_started": False},
            "ready_wrist_status": {"left": "RELIABLE", "right": "OCCLUDED"},
        }, 0, 30, cv2, np)
        self.assertEqual(normal.shape, speaking.shape)
        self.assertEqual(normal.shape, ready.shape)
        np.testing.assert_array_equal(normal[:308], speaking[:308])
        self.assertFalse(np.array_equal(normal[308:], speaking[308:]))

    def voice(self,runner):return SapiLocalVoice(enable_local_voice=True,runner=runner,language="en-US")
    def wait(self,helper):
        deadline=time.monotonic()+1.
        while helper.busy and time.monotonic()<deadline:threading.Event().wait(.002)
        self.assertFalse(helper.busy)

    def test_nonblocking_one_actual_local_ask_keeps_source_and_only_literal_class_metadata(self):
        began=threading.Event();release=threading.Event();calls=[]
        def runner(*args,**kwargs):
            calls.append(json.loads(kwargs['input']));began.set();release.wait(.3);return completed()
        helper=AssistedVoiceCheck(self.voice(runner));meta=source();original=deepcopy(meta)
        self.addCleanup(helper.close)
        self.assertTrue(helper.start(meta));self.assertTrue(began.wait(.5));self.assertTrue(helper.busy)
        self.assertFalse(helper.start(source()));meta['frame_id']=999
        events=helper.poll();self.assertEqual(events[0]['event'],'ask_started')
        self.assertFalse(events[0]['automatic_question']);self.assertFalse(events[0]['participant_hearing_verified'])
        release.set();self.wait(helper);events+=helper.poll()
        answer=events[-1];self.assertEqual(answer['status'],'recognized');self.assertEqual(answer['object_class'],'camera')
        self.assertEqual(answer['source_identity']['frame_id'],original['frame_id'])
        self.assertFalse(answer['label_eligible']);self.assertFalse(answer['bbox_verified']);self.assertFalse(answer['memory_written'])
        self.assertEqual(calls[0]['question'],QUESTION);self.assertEqual(len(calls),1)
        self.assertNotIn('text',answer);self.assertNotIn('DO NOT STORE',json.dumps(events))
        self.assertEqual(answer['diagnostics']['recognized_grammar'],'commands')
        self.assertTrue(calls[0]['disable_dictation']);self.assertIn('it is a camera',calls[0]['command_phrases'])
        self.assertTrue(answer['dictation_disabled']);self.assertIn('camera',answer['answer_choices'])
        self.assertFalse(helper.start(original));self.assertEqual(helper.close()['status'],'CLOSED')
        self.assertFalse(helper.start(source()));self.assertEqual(helper.poll(),[])

    def test_unclear_low_confidence_or_nonliteral_answer_never_becomes_a_class_or_retry(self):
        for text,confidence,status in(('yes',.99,'recognized'),('Maybe it is a camera',.99,'recognized'),
                ('It is a camera',.2,'recognized'),('',0.,'unheard')):
            with self.subTest(text=text,confidence=confidence):
                calls=[]
                def runner(*a,**kw):calls.append(kw);return completed(text,confidence,status)
                helper=AssistedVoiceCheck(self.voice(runner));self.assertTrue(helper.start(source()));self.wait(helper)
                answer=helper.poll()[-1];self.assertIsNone(answer['object_class']);self.assertEqual(len(calls),1)
                self.assertFalse(helper.close()['worker_alive'])

    def test_stale_missing_or_invalid_source_and_nonlocal_recognizers_are_rejected(self):
        for recognizer in(object(),SimpleNamespace(enabled=True,ask=lambda *a:None),SapiLocalVoice()):
            with self.subTest(recognizer=type(recognizer).__name__),self.assertRaises(ValueError):AssistedVoiceCheck(recognizer)
        helper=AssistedVoiceCheck(self.voice(lambda *a,**kw:completed()))
        for change in({'received_monotonic':time.monotonic()-3},{'frame_id':True},{'source_frame_sha256':'bad'},
                {'timestamp_utc':'2026-12-09T19:00:00'},{'received_monotonic':float('nan')}):
            self.assertFalse(helper.start({**source(),**change}))
        self.assertEqual(helper.poll(),[]);self.assertFalse(helper.close()['worker_alive'])

    def test_close_joins_inflight_local_process_and_does_not_accept_late_class(self):
        began=threading.Event()
        def runner(*args,**kwargs):began.set();threading.Event().wait(.03);return completed()
        helper=AssistedVoiceCheck(self.voice(runner));self.assertTrue(helper.start(source()));self.assertTrue(began.wait(.5))
        result=helper.close();self.assertEqual(result['status'],'CLOSED');self.assertFalse(result['worker_alive'])
        events=helper.poll();self.assertEqual(events[-1]['status'],'cancelled');self.assertIsNone(events[-1]['object_class'])

    def test_local_process_timeout_has_one_traceable_result_without_transcript_or_retry(self):
        def runner(*a,**kw):raise subprocess.TimeoutExpired('synthetic-local-process',kw['timeout'])
        helper=AssistedVoiceCheck(self.voice(runner),timeout_seconds=.1)
        self.assertTrue(helper.start(source()));self.wait(helper);events=helper.poll()
        self.assertEqual([e['event']for e in events],['ask_started','answer_result'])
        self.assertEqual(events[-1]['status'],'timeout');self.assertIsNone(events[-1]['object_class'])
        self.assertFalse(helper.close()['worker_alive'])


if __name__=='__main__':unittest.main()
