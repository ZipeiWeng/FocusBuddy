"""Explicit constrained local grammar; no microphone or speech process opens."""
import json
from types import SimpleNamespace
import unittest

from data_collection.Camera.recognition_voice_feedback import SapiLocalVoice,LOCAL_COMMAND_PHRASES_BY_LANGUAGE,SAPI_SCRIPT


class SapiAnswerChoiceTests(unittest.TestCase):
    def ask(self,*,choices=None,text='It is a camera',grammar='commands',language='en-US'):
        requests=[]
        def runner(*a,**kw):
            requests.append(json.loads(kw['input']))
            return SimpleNamespace(returncode=0,stdout=json.dumps({'status':'recognized','text':text,'confidence':.99,
                'diagnostics':{'recognized_grammar':grammar}}))
        result=SapiLocalVoice(enable_local_voice=True,runner=runner,language=language).ask('What is that?',answer_choices=choices)
        return result,requests[0]

    def test_default_grammar_recognizes_common_short_replies_and_keeps_dictation(self):
        result,request=self.ask(grammar='dictation')
        self.assertEqual(request['command_phrases'],list(LOCAL_COMMAND_PHRASES_BY_LANGUAGE['en-US']))
        self.assertIn('camera',request['command_phrases'])
        self.assertIn("it's a camera",request['command_phrases'])
        self.assertNotIn('disable_dictation',request);self.assertEqual(result['status'],'recognized')
        self.assertNotIn('constrained_answer_choices',result)

    def test_explicit_choices_disable_dictation_and_include_literal_camera_phone_aliases(self):
        result,request=self.ask(choices=('camera','cell phone','bottle','speaker','skip'))
        self.assertTrue(request['disable_dictation']);self.assertIn('it is a camera',request['command_phrases'])
        self.assertIn('it is a phone',request['command_phrases']);self.assertIn('skip',request['command_phrases'])
        self.assertNotIn('yes',request['command_phrases']);self.assertNotIn('is that a camera',request['command_phrases'])
        self.assertEqual(result['status'],'recognized');self.assertTrue(result['diagnostics']['dictation_disabled'])
        self.assertIn('if ($request.disable_dictation -ne $true)',SAPI_SCRIPT)

    def test_out_of_vocabulary_or_dictation_result_is_not_accepted_as_constrained(self):
        for text,grammar in(('It is a laptop','commands'),('It is a camera','dictation'),('yes','commands')):
            with self.subTest(text=text,grammar=grammar):
                result,_=self.ask(choices=('camera','skip'),text=text,grammar=grammar)
                self.assertEqual(result['status'],'unheard');self.assertEqual(result['confidence'],0.)

    def test_grammar_choices_are_bounded_predefined_and_never_shell_text(self):
        for value in((),['camera']*13,['camera','camera'],['unlisted alien item'],['camera;Remove-Item'],
                ['Camera'],['uncertain'],['no_object']):
            with self.subTest(value=value),self.assertRaises(ValueError):self.ask(choices=value)
        with self.assertRaises(ValueError):self.ask(choices=('camera',),language='zh-CN')


if __name__=='__main__':unittest.main()
