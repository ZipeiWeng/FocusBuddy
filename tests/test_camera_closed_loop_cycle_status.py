"""Pure reporting tests: no camera, speech, cloud requests or model training."""
from copy import deepcopy
import unittest

from data_collection.Camera.camera_closed_loop_benchmark import _learning_cycle_summary, get_args


class LearningCycleStatusTests(unittest.TestCase):
    def complete(self):
        context={"round_id":"synthetic_round"}
        ai=[{"event_type":"verification_result","result":{"status":"ambiguous"}}]
        feedback=[{"event_type":"training_review_source_presented"},
            {"event_type":"training_frame_human_confirmed"},
            {"event_type":"training_review_memory_import_imported","memory_persisted":True}]
        reviews=["synthetic_review_only"]
        outcome={"status":"REJECTED","training_completed":True,"accepted":False,
            "validation":{"accepted":False,"reason":"no improvement"}}
        return context,ai,feedback,reviews,outcome

    def test_default_voice_is_english_without_enabling_cloud_or_microphone(self):
        args=get_args(["--baseline-manifest","unused.json"])
        self.assertEqual(args.voice_language,"en-US")
        self.assertFalse(args.local_voice_feedback)
        self.assertFalse(args.allow_cloud_audio)
        self.assertFalse(args.allow_cloud_vision)

    def test_actual_complete_steps_remain_complete_when_validation_rejects_deployment(self):
        result=_learning_cycle_summary(*self.complete(),simulation=True)
        self.assertEqual(result["status"],"COMPLETED")
        self.assertEqual(result["missing_steps"],[])
        self.assertFalse(result["candidate_adopted_for_next_round"])
        self.assertTrue(result["simulation"])
        self.assertIsNone(result["accuracy"])

    def test_every_required_step_must_actually_exist(self):
        for missing in ("ai","presentation","confirmation","memory","review","training","validation"):
            with self.subTest(missing=missing):
                context,ai,feedback,reviews,outcome=deepcopy(self.complete())
                if missing=="ai":ai=[]
                if missing=="presentation":feedback=[e for e in feedback if e["event_type"]!="training_review_source_presented"]
                if missing=="confirmation":feedback=[e for e in feedback if e["event_type"]!="training_frame_human_confirmed"]
                if missing=="memory":feedback[-1]["memory_persisted"]=False
                if missing=="review":reviews=[]
                if missing=="training":outcome["training_completed"]=False
                if missing=="validation":outcome.pop("validation")
                result=_learning_cycle_summary(context,ai,feedback,reviews,outcome)
                self.assertEqual(result["status"],"INCOMPLETE")
                self.assertTrue(result["missing_steps"])

    def test_class_only_yes_queued_memory_and_api_error_do_not_complete_the_cycle(self):
        result=_learning_cycle_summary({"round_id":"synthetic"},
            [{"event_type":"verification_result","result":{"status":"error"}}],
            [{"event_type":"user_class_memory_feedback"},
             {"event_type":"training_review_memory_import_queued","memory_persisted":False}],[],
            {"status":"SKIPPED","reason":"no qualified human frames","training_completed":False})
        self.assertEqual(result["status"],"INCOMPLETE")
        self.assertFalse(any(result["observed_stages"].values()))
        self.assertIsNone(result["accuracy"])


if __name__=="__main__":unittest.main()
