"""Lifecycle observability without audio, pixels, model, store or network."""
from types import SimpleNamespace
import unittest

from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackWorker
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback


class VoiceWorkerDiagnosticsTests(unittest.TestCase):
    def worker(self,enabled=True):
        value=VoiceFeedbackWorker(SimpleNamespace(voice_language='en-US'),
            enable_local_voice=enabled,recognizer=object(),context_validator=lambda _:True)
        self.addCleanup(value.close)
        return value

    def test_rejected_oversized_offer_has_bounded_diagnostic_without_private_values(self):
        worker=self.worker()
        self.assertFalse(worker.offer_record('record',live_context_verified=True,
            interaction_context={'private_text':'sensitive simulated response '*150}))
        diagnostic=worker.pending_status()
        self.assertEqual(diagnostic['last_offer']['reason'],'metadata_size_limit')
        self.assertGreater(diagnostic['last_offer']['encoded_chars'],2048)
        self.assertNotIn('sensitive',str(diagnostic))
        self.assertEqual(diagnostic['pending_questions'],0)
        self.assertFalse(diagnostic['worker_running'])

    def test_disabled_or_unbound_offer_reports_cause_without_starting_worker(self):
        disabled=self.worker(False)
        self.assertFalse(disabled.offer_record('record',live_context_verified=True,interaction_context={}))
        self.assertEqual(disabled.pending_status()['last_offer']['reason'],'disabled')
        self.assertFalse(disabled.offer_record('record'))
        self.assertEqual(disabled.pending_status()['last_offer']['reason'],'missing_source_or_context_contract')
        self.assertFalse(disabled.pending_status()['worker_running'])

    def test_preview_diagnostics_are_ram_only_and_do_not_infer_speech(self):
        preview=LocalVoicePreviewFeedback(object(),enabled=True,recognizer=object())
        self.addCleanup(preview.close)
        value=preview.diagnostics()
        self.assertEqual(value['binding_count'],0)
        self.assertEqual(value['last_offer']['status'],'NOT_ATTEMPTED')
        self.assertIsNone(value['last_worker_result_status'])
        self.assertNotIn('question_text',value)


if __name__=='__main__':unittest.main()
