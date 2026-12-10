"""Synthetic BGR rendering only; no camera, model, cloud call or playback."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.live_yolo import compose_display
from data_collection.Camera.verification_comparison import (
    _chinese_action_prompt_block, _chinese_prompt_font, _place_chinese_action_prompt,
    _wrap_action_prompt, compose_verification_comparison, HEADER_HEIGHT, FOOTER_HEIGHT)
from tests.test_verification_comparison import data, TextSpy


PROMPT = "第2组：单手拿着手机，把手机缓慢移动到胸前，再放回桌面。\n现在保持动作，让摄像头看清手机和手腕；还剩18秒。"


class ChineseActionPromptTests(unittest.TestCase):
    def test_cjk_text_is_measured_wrapped_and_newlines_preserved(self):
        lines=_wrap_action_prompt("第一行动作要完整显示\n第二行还剩18秒",lambda text:len(text)*20,80)
        self.assertEqual(''.join(lines),'第一行动作要完整显示第二行还剩18秒')
        self.assertTrue(all(len(line)*20<=80 for line in lines))
        self.assertGreater(len(lines),2)

    def test_existing_windows_font_renders_real_chinese_in_uint8_bgr(self):
        font=_chinese_prompt_font(28)
        if font is None:self.skipTest('No existing local Windows CJK font; ASCII fallback is tested separately')
        from PIL import ImageDraw
        actual_text=[];original_text=ImageDraw.ImageDraw.text
        def observe(instance,position,text,*args,**kwargs):
            actual_text.append(text)
            return original_text(instance,position,text,*args,**kwargs)
        with patch.object(ImageDraw.ImageDraw,'text',new=observe):
            block,layout=_chinese_action_prompt_block(PROMPT,320,cv2,np)
        self.assertEqual(layout['renderer'],'pillow')
        self.assertEqual(''.join(layout['lines']),PROMPT.replace('\n',''))
        self.assertEqual(actual_text,layout['lines'])
        self.assertEqual(block.dtype,np.uint8);self.assertEqual(block.shape[1:],(320,3))
        self.assertGreater(block.shape[0],64)
        self.assertTrue(np.any(block[:,:,2]>0));self.assertTrue(np.all(block[:,:,0]==0))
        self.assertTrue(all(font.getlength(line)<=300 for line in layout['lines']))

    def test_font_missing_is_explicit_ascii_fallback_without_question_mark_garbage(self):
        spy=TextSpy()
        with patch('data_collection.Camera.verification_comparison._chinese_prompt_font',return_value=None):
            block,layout=_chinese_action_prompt_block(PROMPT,320,spy,np)
        self.assertEqual(layout['renderer'],'ascii_fallback')
        text=' '.join(spy.texts)
        self.assertIn('Chinese font unavailable',text)
        self.assertIn('18',text)
        self.assertNotIn('?',text)
        self.assertTrue(all(ord(character)<128 for character in text))
        self.assertGreater(block.shape[0],32)

    def test_placing_prompt_returns_larger_canvas_without_mutating_input(self):
        image=np.full((45,320,3),17,np.uint8);before=image.copy()
        rendered=_place_chinese_action_prompt(image,PROMPT,30,cv2,np)
        np.testing.assert_array_equal(image,before)
        np.testing.assert_array_equal(rendered[:30],before[:30])
        self.assertGreater(rendered.shape[0],image.shape[0])
        self.assertFalse(np.shares_memory(image,rendered))

    def test_comparison_allocates_height_for_multiline_chinese_and_preserves_raw_inputs(self):
        pixels,output,meta,state=data();state['test_action_prompt']=PROMPT
        original_pixels=pixels.copy();before=deepcopy((output,meta,state))
        rendered=compose_verification_comparison(pixels,output,meta,state,cv2,np)
        self.assertGreater(rendered.shape[0],HEADER_HEIGHT+360+FOOTER_HEIGHT)
        self.assertEqual(rendered.shape[1],968)
        np.testing.assert_array_equal(pixels,original_pixels)
        self.assertEqual((output,meta,state),before)

    def test_single_footer_expands_for_chinese_without_changing_camera_pixels(self):
        pixels,output,meta,_=data();meta.pop('visual_observation')
        state={'auto':False,'auto_count':0,'max_auto':100,'paused':False,'scale':1.,
            'snapshot_status':'No screenshots','test_action_prompt':PROMPT}
        before=pixels.copy()
        rendered=compose_display(pixels,{'single':output},meta,state,cv2,np)
        self.assertEqual(rendered.dtype,np.uint8)
        self.assertEqual(rendered.shape[1],pixels.shape[1])
        self.assertGreater(rendered.shape[0],pixels.shape[0]+62+136)
        np.testing.assert_array_equal(pixels,before)

    def test_ascii_comparison_and_single_use_unchanged_legacy_renderers(self):
        pixels,output,meta,state=data();state['test_action_prompt']='STAGE 2/4 | HOLD PHONE | 18s'
        with patch('data_collection.Camera.verification_comparison._place_chinese_action_prompt',
                   side_effect=AssertionError('ASCII path must not use the new renderer')):
            comparison=compose_verification_comparison(pixels,output,meta,state,cv2,np)
            self.assertEqual(comparison.shape,(HEADER_HEIGHT+360+FOOTER_HEIGHT,968,3))
            meta.pop('visual_observation')
            single_state={'auto':False,'auto_count':0,'max_auto':100,'paused':False,'scale':1.,
                'snapshot_status':'No screenshots','test_action_prompt':state['test_action_prompt']}
            single=compose_display(pixels,{'single':output},meta,single_state,cv2,np)
            self.assertEqual(single.shape,(240+62+112+24,320,3))

    def test_actual_four_chinese_stages_phases_countdowns_and_drain_keep_video_dimensions(self):
        from data_collection.Camera.verification_trial_live import CHINESE_PROMPTS, format_action_prompt
        pixels,output,meta,state=data()
        pixels=cv2.resize(pixels,(640,480))
        meta['source_frame_sha256']=__import__('hashlib').sha256(pixels.tobytes()).hexdigest()
        prompts=[]
        for index,action in enumerate(CHINESE_PROMPTS,1):
            for phase in ('PREP','HOLD','SELECTED/WAIT'):
                for remaining in (19,9,1):
                    prompts.append(format_action_prompt({'test_action_stage':index,'test_action_prompt':action,
                        'controlled_phase':phase,'phase_remaining_seconds':remaining,'stage_remaining_seconds':remaining},
                        selection='best',language='zh'))
        prompts.append(format_action_prompt({'test_action_stage':None,'stage_remaining_seconds':0},language='zh'))
        comparison_sizes=set();single_sizes=set()
        for prompt in prompts:
            state.update(test_action_prompt=prompt,scale=.75)
            comparison_sizes.add(compose_verification_comparison(pixels,output,meta,state,cv2,np).shape)
            raw_meta={key:value for key,value in meta.items() if key!='visual_observation'}
            single_state={'auto':False,'auto_count':0,'max_auto':100,'paused':False,'scale':.75,
                'snapshot_status':'No screenshots','test_action_prompt':prompt}
            single_sizes.add(compose_display(pixels,{'single':output},raw_meta,single_state,cv2,np).shape)
        self.assertEqual(len(comparison_sizes),1)
        self.assertEqual(len(single_sizes),1)


if __name__=='__main__':unittest.main()
