"""Actual runtime and render notifications with synthetic data; no paid calls."""
from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime
from data_collection.Camera import camera_closed_loop_benchmark as trial
from data_collection.Camera.verification_comparison import compose_verification_comparison
from tests.test_verification_comparison import data,TextSpy


class BudgetNoticeRuntimeTests(unittest.TestCase):
    def test_actual_runtime_notifies_once_at_cap_without_needing_another_failed_request(self):
        class Engine:
            provider=SimpleNamespace(required_reservation_usd=.2)
            cost=1.
            def process(self,*args):
                return {'status':'enabled','objects':[],'events':[],
                    'stats':{'budget':{'status':'available','is_mock':False,
                        'hour_calls':1,'day_calls':1,'hour_cost_usd':self.cost,'day_cost_usd':self.cost,
                        'costs_include_unknown_usage_reservations':True}}}
            def close(self):return []
        with TemporaryDirectory() as directory,patch('urllib.request.urlopen',side_effect=AssertionError('No request')):
            args=get_args(['--ai-verification','openai','--allow-cloud-vision','--verification-hourly-usd','1',
                '--verification-daily-usd','1','--verification-dir',str(Path(directory)/'evidence')])
            engine=Engine();runtime=VerificationRuntime(args,directory,engine=engine)
            frame=np.zeros((60,80,3),np.uint8)
            meta={'session_id':'synthetic-budget','frame_id':1,'sample_id':'sample1',
                'timestamp_utc':'2026-12-09T12:00:00Z','source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()}
            output={'inference_status':'OK','raw_detections':[]}
            try:
                with redirect_stdout(io.StringIO()) as terminal:
                    first=runtime.process(frame,meta,output,None,None,None)
                    second=runtime.process(frame,{**meta,'frame_id':2,'sample_id':'sample2'},output,None,None,None)
                self.assertEqual(first['budget_notice']['kind'],'cost_limit')
                self.assertTrue(first['budget_notice']['notify'])
                self.assertFalse(second['budget_notice']['notify'])
                self.assertEqual(terminal.getvalue().count('[AI budget]'),1)
                self.assertEqual(sum(e['event_type']=='budget_notification' for e in first['events']),1)
                self.assertFalse(any(e['event_type']=='budget_notification' for e in second['events']))
                self.assertEqual(first['objects'],[])
                engine.cost=.2
                with redirect_stdout(io.StringIO()) as terminal:
                    recovered=runtime.process(frame,{**meta,'frame_id':3,'sample_id':'sample3'},output,None,None,None)
                self.assertEqual(recovered['budget_notice']['state'],'recovered')
                self.assertEqual(terminal.getvalue().count('[AI budget]'),1)
                self.assertEqual(len(list(Path(directory).rglob('*.csv'))),1)
            finally:runtime.close()

    def test_comparison_warning_does_not_change_recording_size_or_raw_pixels(self):
        frame,output,meta,state=data();before=frame.copy();spy=TextSpy()
        normal=compose_verification_comparison(frame,output,meta,state,spy,np)
        meta['visual_observation']['verification']['budget_notice']={'state':'blocked','kind':'reservation_insufficient'}
        warning=compose_verification_comparison(frame,output,meta,state,spy,np)
        self.assertEqual(normal.shape,warning.shape)
        self.assertTrue(any('AI BUDGET LOW' in text for text in spy.texts))
        self.assertFalse(any('AI COST LIMIT' in text for text in spy.texts))
        np.testing.assert_array_equal(frame,before)

    def test_formal_three_round_view_shows_count_limit_separately(self):
        frame=np.zeros((240,320,3),np.uint8);texts=[];original=cv2.putText
        def draw(image,text,*args,**kwargs):
            texts.append(text);return original(image,text,*args,**kwargs)
        options={'round_number':1,'round_count':3,'remaining':30,'elapsed':90}
        with patch.object(cv2,'imshow',side_effect=AssertionError('No window')),patch.object(cv2,'putText',side_effect=draw):
            normal=trial._view(frame,[],[],**options)
            warning=trial._view(frame,[],[],**options,verification={'budget_notice':{'state':'blocked','kind':'call_limit'}})
        self.assertEqual(normal.shape,warning.shape)
        self.assertTrue(any('AI CALL LIMIT' in text for text in texts))
        self.assertFalse(any('AI COST LIMIT' in text for text in texts))


if __name__=='__main__':unittest.main()
