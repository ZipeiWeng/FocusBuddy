"""Fake PortAudio inventory/PCM callbacks only; never opens real audio."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.Camera.voice_audio_capture import _input_backend, _SoundDeviceFrames, capture_bounded


PREFIX='Microphone Array (Intel Smart Sou'


class FakeSoundDevice:
    def __init__(self, *, duplicate=False, prefix=PREFIX):
        self.default=SimpleNamespace(device=[1,-1]);self.hosts=[{'name':'MME'},{'name':'Windows WASAPI'}]
        self.devices=[{'name':'Speakers','hostapi':0,'max_input_channels':0},
            {'name':prefix,'hostapi':0,'max_input_channels':2},
            {'name':'Unrelated USB Microphone','hostapi':1,'max_input_channels':1},
            {'name':PREFIX+'nd Technology)','hostapi':1,'max_input_channels':2}]
        if duplicate:self.devices.append(dict(self.devices[3]))
        self.WasapiSettings=Mock(side_effect=lambda **kwargs:SimpleNamespace(**kwargs))
        self.stream_options=None;owner=self
        class Stream:
            time=10.
            def __init__(self,**kwargs):owner.stream_options=kwargs
            def start(self):pass
            def abort(self,**unused):pass
            def close(self,**unused):pass
        self.InputStream=Stream

    def query_devices(self,device=None,kind=None):
        if device is None:return self.devices[1] if kind=='input' else self.devices
        return self.devices[device]

    def query_hostapis(self,index):return self.hosts[index]


class VoiceBackendTests(unittest.TestCase):
    def test_default_mme_selects_only_unique_long_prefix_wasapi_counterpart(self):
        fake=FakeSoundDevice()
        selected,settings,meta=_input_backend(fake,None)
        self.assertEqual(selected,3)
        fake.WasapiSettings.assert_called_once_with(auto_convert=True)
        self.assertTrue(settings['extra_settings'].auto_convert)
        self.assertEqual(meta['input_backend_selection'],'unique_default_mme_name_prefix_wasapi')
        self.assertEqual(meta['input_hostapi'],'Windows WASAPI')
        self.assertEqual(meta['input_device_index'],3)

    def test_ambiguous_counterpart_keeps_existing_default_without_conversion(self):
        fake=FakeSoundDevice(duplicate=True)
        selected,settings,meta=_input_backend(fake,None)
        self.assertEqual((selected,settings),(1,{}));fake.WasapiSettings.assert_not_called()
        self.assertEqual(meta['input_backend_selection'],'ambiguous_default_mme_wasapi_match')
        self.assertFalse(meta['input_wasapi_auto_convert'])

    def test_short_default_name_cannot_select_another_physical_input(self):
        fake=FakeSoundDevice(prefix='Microphone')
        selected,settings,meta=_input_backend(fake,None)
        self.assertEqual((selected,settings),(1,{}));fake.WasapiSettings.assert_not_called()
        self.assertEqual(meta['input_backend_selection'],'no_unique_default_mme_wasapi_match')

    def test_explicit_wasapi_is_retained_and_gets_auto_conversion(self):
        fake=FakeSoundDevice();selected,settings,meta=_input_backend(fake,3)
        self.assertEqual(selected,3);self.assertTrue(settings['extra_settings'].auto_convert)
        self.assertEqual(meta['input_backend_selection'],'explicit_device')

    def test_explicit_mme_is_not_replaced_or_given_wasapi_settings(self):
        fake=FakeSoundDevice()
        with patch.dict('sys.modules',{'sounddevice':fake}):
            with _SoundDeviceFrames(sample_rate=16000,block_frames=320,device=1) as source:
                self.assertEqual(fake.stream_options['device'],1)
                self.assertNotIn('extra_settings',fake.stream_options)
                self.assertEqual(source.diagnostics()['input_hostapi'],'MME')
        fake.WasapiSettings.assert_not_called()

    def test_metadata_unavailable_never_selects_a_different_device(self):
        selected,settings,meta=_input_backend(SimpleNamespace(),None)
        self.assertEqual((selected,settings),(None,{}))
        self.assertEqual(meta['input_backend_selection'],'backend_metadata_unavailable')

    def test_wasapi_keeps_invalid_adc_gate_and_exact_pre_start_trim(self):
        fake=FakeSoundDevice()
        with patch.dict('sys.modules',{'sounddevice':fake}):
            with _SoundDeviceFrames(sample_rate=16000,block_frames=320,device=None) as source:
                self.assertEqual(fake.stream_options['device'],3)
                self.assertTrue(fake.stream_options['extra_settings'].auto_convert)
                source.pause_capture();source.resume_capture();callback=fake.stream_options['callback']
                values=np.arange(320,dtype=np.int16).reshape(-1,1)
                callback(values,320,SimpleNamespace(inputBufferAdcTime=0.,currentTime=10.02),False)
                self.assertIsNone(source.read(0));self.assertEqual(source.adc_gate_missing_blocks,1)
                callback(values,320,SimpleNamespace(inputBufferAdcTime=9.99,currentTime=10.03),False)
                np.testing.assert_array_equal(source.read(0),values[160:])
                quality=source.diagnostics()
                self.assertEqual((quality['post_start_callback_blocks'],quality['post_start_valid_adc_blocks'],
                                  quality['post_start_invalid_adc_blocks']),(2,1,1))
                self.assertTrue(quality['resume_stream_clock_valid'])
                self.assertAlmostEqual(quality['last_callback_adc_lag_ms'],40.)
                self.assertNotIn('pcm',quality)

    def test_child_protocol_preserves_only_bounded_backend_clock_metadata(self):
        raw={'status':'no_speech','quality':{'input_device_index':12,'input_hostapi':'Windows WASAPI',
            'input_device_name':'Microphone Array','input_backend_selection':'explicit_device',
            'input_wasapi_auto_convert':True,'resume_stream_clock_valid':True,'callback_blocks':77,
            'post_start_valid_adc_blocks':77,'post_start_invalid_adc_blocks':0,'last_callback_adc_lag_ms':20.,
            'private_pcm':'never retain','raw_audio':b'not serialized'.hex()}}
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps(raw)))
        result=capture_bounded(enable=True,process_runner=runner)
        self.assertEqual(result['status'],'no_speech');self.assertFalse(result['upload_eligible'])
        self.assertEqual(result['quality']['post_start_valid_adc_blocks'],77)
        self.assertEqual(result['quality']['input_device_index'],12)
        self.assertNotIn('private_pcm',result['quality']);self.assertNotIn('raw_audio',result['quality'])
        self.assertIsNone(result['wav_bytes'])


if __name__=='__main__':unittest.main()
