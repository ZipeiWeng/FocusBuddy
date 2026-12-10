"""Selected vision defaults and bounded costs, no credentials or network."""
import contextlib
import io
import unittest
from unittest.mock import patch

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import _provider


class DefaultSolRuntimeTests(unittest.TestCase):
    def test_direct_default_is_sol_medium_but_real_api_remains_off(self):
        args=get_args([])
        self.assertEqual((args.ai_model,args.ai_reasoning_effort),('gpt-6.1-sol','medium'))
        self.assertEqual((args.ai_input_usd_per_million,args.ai_output_usd_per_million),(2.,10.))
        self.assertEqual((args.ai_max_output_tokens,args.ai_timeout_seconds),(8192,60.))
        self.assertEqual(args.ai_verification,'off');self.assertFalse(args.allow_cloud_vision)

    def test_explicit_cloud_single_view_defaults_cover_conservative_reservation(self):
        with patch('urllib.request.urlopen',side_effect=AssertionError('No real request')):
            args=get_args(['--ai-verification','openai','--allow-cloud-vision'])
            provider=_provider(args)
        self.assertEqual(provider.reasoning_effort,'medium')
        self.assertAlmostEqual(provider.required_reservation_usd,.147456)
        self.assertGreaterEqual(args.verification_max_request_usd,provider.required_reservation_usd)
        self.assertGreaterEqual(args.verification_hourly_usd,args.verification_max_request_usd)

    def test_other_model_does_not_silently_inherit_selected_model_prices(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            get_args(['--ai-verification','openai','--allow-cloud-vision','--ai-model','another-vision-model'])
        args=get_args(['--ai-verification','openai','--allow-cloud-vision','--ai-model','gpt-6.2-sol',
            '--ai-input-usd-per-million','2','--ai-output-usd-per-million','10'])
        self.assertEqual((_provider(args).input_price,_provider(args).output_price),(2.,10.))


if __name__=='__main__':unittest.main()
