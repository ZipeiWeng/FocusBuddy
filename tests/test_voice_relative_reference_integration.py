"""Actual interaction gate/source-card joins, local SQLite and mock speech only."""
from copy import deepcopy
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from data_collection.Camera.verification_runtime import VerificationRuntime
from tests import test_voice_interaction_feedback as fixtures
from tests.test_voice_clarification_feedback import heard


def laptop():
    # Target in the real gate fixture is [125,140,145,166], near its left wrist.
    return {"class_name":"laptop","confidence":.91,"bbox_xyxy":[175,40,310,205]}


class VoiceRelativeReferenceIntegrationTests(unittest.TestCase):
    setUp=fixtures.VoiceInteractionFeedbackTests.setUp
    bundle=fixtures.VoiceInteractionFeedbackTests.bundle
    present=fixtures.VoiceInteractionFeedbackTests.present
    wait=fixtures.VoiceInteractionFeedbackTests.wait

    def bindings(self,bundle,**changes):
        options={"source_meta":bundle["source_meta"],"source_detections":[laptop()],
                 "current_detections":[laptop()]}
        options.update(changes)
        return LocalVoicePreviewFeedback.interaction_bindings(bundle["refs"],bundle["targets"],
            bundle["assessment"],bundle["current_meta"],**options)

    def prepare(self,bundle,context):
        controller=VoiceFeedbackController(self.memory,voice_language="zh-CN")
        question=controller.prepare_question(bundle["record_id"],review_context_verified=True,
            reviewed_source_identity=bundle["source_meta"],interaction_context=context)
        return controller,question

    def test_exact_source_and_current_anchor_ground_only_the_requested_followup(self):
        bundle=self.bundle()
        context=self.bindings(bundle)[bundle["record_id"]]
        self.assertTrue(context["eligible"])
        self.assertEqual(context["relation"],"near_hand")
        self.assertEqual(context["relative_reference"],{"trusted":True,"relation":"left_of",
            "reference":"computer","basis":"source_and_current_detection_geometry"})
        controller,question=self.prepare(bundle,context)
        self.assertEqual(question["question_text"],"那是扬声器吗？")
        before=self.memory.get(bundle["record_id"])
        outcome=controller.apply_response(question["question_id"],heard("Which one?"))
        self.assertEqual(outcome["status"],"needs_clarification")
        self.assertEqual(outcome["followup_question_text"],"我指电脑左边的那个，是扬声器吗？")
        self.assertEqual(controller.get_question(question["question_id"])["question_id"],question["question_id"])
        self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_wrong_source_frame_or_hash_cannot_add_relative_phrase_but_retains_hand_context(self):
        bundle=self.bundle()
        for field,value in (("frame_id",99),("source_frame_sha256","f"*64)):
            with self.subTest(field=field):
                wrong={**bundle["source_meta"],field:value}
                context=self.bindings(bundle,source_meta=wrong)[bundle["record_id"]]
                self.assertTrue(context["eligible"])
                self.assertEqual(context["relation"],"near_hand")
                self.assertNotIn("relative_reference",context)
                controller,question=self.prepare(bundle,context)
                result=controller.apply_response(question["question_id"],heard("哪个？"))
                self.assertIn("手边",result["followup_question_text"])
                self.assertNotIn("电脑",result["followup_question_text"])

    def test_missing_invalid_or_multiple_current_anchors_never_invent_a_position(self):
        bundle=self.bundle()
        bad={**laptop(),"bbox_xyxy":[200,40,180,205]}
        for detections in (None,[],[bad],[laptop(),{**laptop(),"class_name":"tv"}],
                           [{**laptop(),"confidence":.69}]):
            with self.subTest(detections=detections):
                context=self.bindings(bundle,current_detections=detections)[bundle["record_id"]]
                self.assertTrue(context["eligible"])
                self.assertNotIn("relative_reference",context)

    def test_background_worker_keeps_one_source_question_for_both_relative_turns(self):
        bundle=self.bundle()
        calls=[]
        recognizer=Mock()
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer,voice_language="zh-CN",presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        def answer(text,**kwargs):
            self.assertTrue(self.display.shown,"The real source-card acknowledgement must precede speech")
            active=preview.worker.active_question()
            calls.append((text,active["question_id"],deepcopy(active["source_identity"])))
            return heard("哪个？" if len(calls)==1 else "是的")
        recognizer.ask.side_effect=answer
        self.wait(lambda:self.memory.get(bundle["record_id"])["verification_status"]=="USER_CONFIRMED",
            lambda:self.present(preview,bundle,source_detections=[laptop()],current_detections=[laptop()]))
        self.assertEqual([call[0] for call in calls],["那是扬声器吗？","我指电脑左边的那个，是扬声器吗？"])
        self.assertEqual(calls[0][1:],calls[1][1:])
        saved=self.memory.get(bundle["record_id"])
        self.assertEqual(saved["object_class"],"speaker")
        self.assertEqual(len(saved["corrections"]),1)
        self.assertFalse(saved["bbox_verified"])
        self.assertEqual(self.memory.list_training_samples(),[])
        self.assertFalse(any(path.suffix in (".wav",".png",".jpg",".avi") for path in self.root.rglob("*")))

    def test_runtime_hook_only_forwards_same_packet_successful_model_detections(self):
        runtime=object.__new__(VerificationRuntime)
        runtime.voice_feedback=Mock()
        runtime.voice_feedback.poll.return_value=[]
        runtime.discovery_memory=Mock()
        runtime.discovery_memory.stats.return_value={"recent_record_ids":[],"recent_record_refs":[]}
        runtime.logger=Mock()
        runtime.last_meta={}
        for source_status,current_status in (("OK","OK"),("ERROR","OK"),("OK","ERROR"),("NOT_RUN","SKIPPED")):
            with self.subTest(source_status=source_status,current_status=current_status):
                source={"meta":{"frame_id":1},"outputs":{"single":{"inference_status":source_status,"raw_detections":[laptop()]}}}
                current={"meta":{"frame_id":2},"outputs":{"single":{"inference_status":current_status,"raw_detections":[laptop()]}}}
                runtime.present_feedback(source,self.display,current_packet=current)
                kwargs=runtime.voice_feedback.present.call_args.kwargs
                self.assertEqual(kwargs["source_detections"],[laptop()] if source_status=="OK" else None)
                self.assertEqual(kwargs["current_detections"],[laptop()] if current_status=="OK" else None)


if __name__=="__main__":unittest.main()
