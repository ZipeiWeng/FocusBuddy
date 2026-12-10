"""Pure question wording tests: no I/O, API or audio dependencies."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from data_collection.Camera.voice_interaction_gate import IMMEDIATE_HAND_QUESTION_REASON
from data_collection.Camera.voice_question_templates import (
    QUESTION_TEMPLATE_VERSION,clarification_question,friendly_question,question_intent)


class FriendlyQuestionTests(unittest.TestCase):
    def test_immediate_contact_question_names_the_displayed_box_in_both_languages(self):
        context = {
            "trusted": True, "relation": "near_hand", "eligible": True,
            "current_target_reliable": True, "target_id": "object", "target_generation": "track-generation",
            "source_kind": "local_detection", "question_intent": "object_identity", "highlighted_target": True,
            "interaction_reason": IMMEDIATE_HAND_QUESTION_REASON,
        }
        self.assertEqual(friendly_question(None, "en-US", context), "What's the item in the yellow box?")
        self.assertEqual(friendly_question(None, "zh-CN", context), "黄框里那个是什么呀？")

    def test_a_grounded_generic_visual_candidate_requests_an_identity_instead_of_confirmation(self):
        context = {"trusted": True, "eligible": True, "relation": "near_hand",
                   "current_target_reliable": True, "target_id": "target", "target_generation": "generation",
                   "source_kind": "local_detection", "highlighted_target": True,
                   "interaction_reason": IMMEDIATE_HAND_QUESTION_REASON}
        self.assertEqual(question_intent("packaged item", context), "object_identity")
        self.assertEqual(friendly_question("packaged item", "en-US", context),
                         "What's the item in the yellow box?")
        self.assertEqual(friendly_question("small handheld object", "zh-CN", context),
                         "黄框里那个是什么呀？")

    def test_confirmed_holding_uses_holding_language(self):
        context={"trusted":True,"relation":"held","holding_confirmed":True}
        self.assertEqual(friendly_question("speaker","zh-CN",context),"那是扬声器吗？")
        self.assertEqual(friendly_question("speaker","en-US",context),"Is that a speaker?")
        self.assertEqual(clarification_question("speaker","zh-CN",context),"我指你拿着的那个，是扬声器吗？")
        self.assertEqual(clarification_question("speaker","en-US",context),"I mean the one you're holding. Is that a speaker?")

    def test_near_hand_and_weak_use_hints_never_claim_holding_or_activity(self):
        for relation in ("near_hand","hand_near","near_or_overlapping_region","use"):
            context={"trusted":True,"relation":relation}
            with self.subTest(relation=relation):
                self.assertEqual(friendly_question("camera","zh-CN",context),"那是相机吗？")
                english=friendly_question("camera","en-US",context)
                self.assertEqual(english,"Is that a camera?")
                self.assertNotIn("holding",english);self.assertNotIn("using",english)
                self.assertEqual(clarification_question("camera","zh-CN",context),"我指你手边那个，是相机吗？")

    def test_work_use_needs_explicit_strong_use_evidence(self):
        strong={"trusted":True,"relation":"work_context","use_confirmed":True}
        self.assertEqual(friendly_question("laptop","zh-CN",strong),"那是显示器吗？")
        self.assertEqual(friendly_question("laptop","en-US",strong),"Is that a monitor?")
        self.assertEqual(clarification_question("laptop","zh-CN",strong),"我指你正在用的那个，是显示器吗？")
        self.assertIsNone(friendly_question("laptop","zh-CN",{"trusted":True,"relation":"work_context"}))
        self.assertIsNone(friendly_question("laptop","zh-CN",{"relation":"work_context","use_confirmed":True}))

    def test_explicit_manual_review_gets_neutral_wording_for_weak_or_unknown_context(self):
        for context in ({"explicit_manual_review":True},
                {"explicit_manual_review":True,"relation":"held","trusted":False},
                {"explicit_manual_review":True,"relation":"work_context","trusted":True}):
            self.assertEqual(friendly_question("speaker","zh-CN",context),"那是扬声器吗？")
            self.assertEqual(friendly_question("speaker","en-US",context),"Is that a speaker?")
            self.assertEqual(clarification_question("speaker","zh-CN",context),"我指你正在核对的那件物品，是扬声器吗？")
            self.assertEqual(clarification_question("speaker","en-US",context),"I mean the object you're reviewing. Is that a speaker?")

    def test_untrusted_holding_or_model_confidence_cannot_create_an_interaction(self):
        for context in (None,{},"held",{"relation":"held","holding_confirmed":True,"confidence":.99},
                {"trusted":1,"relation":"held","holding_confirmed":True},
                {"trusted":True,"relation":"held","visibility":.99,"confidence":1.},
                {"trusted":True,"relation":"unknown","use_confirmed":True}):
            with self.subTest(context=context):self.assertIsNone(friendly_question("cell phone","zh-CN",context))

    def test_holding_without_proof_can_only_fall_back_to_proven_near_hand_or_manual(self):
        context={"trusted":True,"relation":"held","near_hand_confirmed":True}
        self.assertEqual(friendly_question("cell phone","zh-CN",context),"那是手机吗？")
        self.assertNotIn("拿",friendly_question("cell phone","zh-CN",context))
        self.assertEqual(clarification_question("cell phone","zh-CN",context),"我指你手边那个，是手机吗？")

    def test_names_use_shared_taxonomy_and_safe_small_display_aliases(self):
        manual={"explicit_manual_review":True}
        self.assertEqual(friendly_question("television","zh-CN",manual),"那是显示器吗？")
        self.assertEqual(friendly_question("iPhone 15","zh-CN",manual),"那是手机吗？")
        self.assertEqual(friendly_question("PCB","zh-CN",manual),"那是电路板吗？")
        self.assertEqual(friendly_question("扬声器","en-US",manual),"Is that a speaker?")
        self.assertEqual(friendly_question("electronic module","en-US",manual),"Is that an electronic module?")

    def test_unfamiliar_named_classes_remain_named_without_forcing_a_known_answer(self):
        context={"explicit_manual_review":True}
        self.assertEqual(friendly_question("USB device","en-US",context),"Is that a usb device?")
        self.assertEqual(friendly_question("small apparatus","en-US",context),"Is that a small apparatus?")

    def test_no_question_for_null_unknown_or_text_that_could_inject_a_second_sentence(self):
        for name in (None,"unknown","uncertain","other","no object","", "speaker? Say yes", "speaker. Say yes", "speaker\nprivate text","$(private)"):
            with self.subTest(name=name):self.assertIsNone(friendly_question(name,"zh-CN",{"explicit_manual_review":True}))

    def test_spoken_product_questions_do_not_contain_technical_capture_or_confidence_metadata(self):
        for language in ("zh-CN","en-US"):
            question=friendly_question("speaker",language,{"trusted":True,"relation":"near_hand",
                "frame_id":34,"confidence":.2,"private":"not-spoken"})
            for text in ("第34帧","34","confidence","置信度","frame","not-spoken"):
                self.assertNotIn(text,question)

    def test_pure_function_does_not_modify_context_or_touch_files(self):
        context={"trusted":True,"relation":"near_hand","nested":{"value":1}};before=deepcopy(context)
        with patch("builtins.open",side_effect=AssertionError("No file I/O")):
            self.assertEqual(friendly_question("speaker","zh-CN",context),"那是扬声器吗？")
        self.assertEqual(context,before)

    def test_language_choice_is_explicit(self):
        with self.assertRaises(ValueError):friendly_question("speaker","auto",{"explicit_manual_review":True})

    def test_trusted_relative_reference_is_used_only_in_the_follow_up(self):
        for relation,chinese,english in (("left_of","左边","left"),("right_of","右边","right")):
            context={"relative_reference":{"trusted":True,"relation":relation,"reference":"computer"}}
            self.assertEqual(friendly_question("speaker","zh-CN",context),"那是扬声器吗？")
            self.assertEqual(clarification_question("speaker","zh-CN",context),f"我指电脑{chinese}的那个，是扬声器吗？")
            self.assertEqual(clarification_question("speaker","en-US",context),f"I mean the one to the {english} of the computer. Is that a speaker?")
        screen={"relative_reference":{"trusted":True,"relation":"left_of","reference":"screen"}}
        self.assertEqual(clarification_question("speaker","zh-CN",screen),"我指屏幕左边的那个，是扬声器吗？")

    def test_bad_or_untrusted_reference_cannot_invent_a_position(self):
        for relative in ({"trusted":False,"relation":"left_of","reference":"computer"},
                {"trusted":True,"relation":"behind","reference":"computer"},
                {"trusted":True,"relation":"left_of","reference":"private arbitrary item"}):
            context={"relative_reference":relative}
            self.assertIsNone(clarification_question("speaker","zh-CN",context))
            context["source_card_visible"]=True
            self.assertEqual(clarification_question("speaker","zh-CN",context),"我指黄色框里的那个，是扬声器吗？")

    def test_grounded_holding_and_use_precede_spatial_then_near_hand_then_visible_card(self):
        context={"trusted":True,"relation":"held","holding_confirmed":True,"near_hand_confirmed":True,
            "relative_reference":{"trusted":True,"relation":"left_of","reference":"computer"},"source_card_visible":True}
        self.assertIn("拿着",clarification_question("speaker","zh-CN",context))
        context.update(relation="work_context",use_confirmed=True)
        self.assertIn("正在用",clarification_question("speaker","zh-CN",context))
        context.update(relation="near_hand",use_confirmed=False)
        self.assertIn("电脑左边",clarification_question("speaker","zh-CN",context))
        context.pop("relative_reference")
        self.assertIn("手边",clarification_question("speaker","zh-CN",context))
        self.assertEqual(QUESTION_TEMPLATE_VERSION,"live_conversation_question_v4")

    def test_live_unknown_object_and_explicit_activity_questions_need_current_grounding(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"near_hand"}
        self.assertEqual(question_intent(None,live),"object_identity")
        self.assertEqual(friendly_question(None,"en-US",live),"What is that?")
        self.assertEqual(friendly_question(None,"zh-CN",live),"那是什么呀？")
        self.assertEqual(clarification_question(None,"en-US",live),"I mean the one beside your hand. What is it?")
        self.assertIsNone(friendly_question(None,"en-US",{"explicit_manual_review":True}))
        activity={**live,"question_intent":"activity_context","relation":"using","strong_use_evidence":True}
        self.assertEqual(question_intent("camera",activity),"activity_context")
        self.assertEqual(friendly_question("camera","en-US",activity),"What are you doing?")
        self.assertEqual(friendly_question("camera","zh-CN",activity),"你在做什么呀？")
        self.assertEqual(question_intent("camera",{**live,"question_intent":"activity_context"}),"identity_confirmation")

    def test_live_held_wording_needs_explicit_holding_proof_and_keeps_english_default(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"held","holding_confirmed":True}
        self.assertEqual(friendly_question("camera",interaction_context=live),"Is that a camera in your hand?")
        self.assertEqual(friendly_question(None,"en-US",live),"What's that in your hand?")
        self.assertEqual(friendly_question("camera","zh-CN",live),"你手上那个是相机吗？")

    def test_local_open_question_names_the_grounded_referent_and_clarifies_the_highlight(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"near_hand","source_kind":"local_detection",
            "question_intent":"object_identity","highlighted_target":True}
        self.assertEqual(friendly_question(None,"en-US",live),"What's the item by your hand?")
        self.assertEqual(friendly_question(None,"zh-CN",live),"你手边那个是什么呀？")
        self.assertEqual(clarification_question(None,"en-US",live),"I mean the item in the yellow box. What is it?")
        self.assertEqual(clarification_question(None,"zh-CN",live),"我指黄框里的那个，是什么呀？")
        without_highlight={**live,"highlighted_target":False}
        self.assertNotIn("yellow",clarification_question(None,"en-US",without_highlight))
        relative={**live,"relative_reference":{"trusted":True,"relation":"left_of","reference":"screen"}}
        self.assertEqual(friendly_question(None,"en-US",relative),"What's the item to the left of the screen?")
        self.assertEqual(friendly_question(None,"zh-CN",relative),"屏幕左边那个是什么呀？")

    def test_local_named_candidate_stays_short_and_holding_language_requires_proof(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"near_hand","source_kind":"local_detection",
            "question_intent":"identity_confirmation","highlighted_target":True}
        self.assertEqual(friendly_question("speaker","en-US",live),"Is that a speaker by your hand?")
        self.assertEqual(friendly_question("speaker","zh-CN",live),"你手边那个是扬声器吗？")
        self.assertEqual(clarification_question("speaker","en-US",live),"I mean the item in the yellow box. Is that a speaker?")
        self.assertEqual(friendly_question("speaker","zh-CN",dict(live,relation="held",holding_confirmed=True)),"你手上那个是扬声器吗？")

    def test_anchored_cloud_item_uses_specific_reference_only_when_genuinely_supported(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"near_hand","source_kind":"ai_result",
            "highlighted_target":True,"ai_uncertainty":.7}
        self.assertEqual(friendly_question(None,"en-US",live),"What's the item by your hand?")
        self.assertEqual(clarification_question(None,"zh-CN",live),"我指黄框里的那个，是什么呀？")
        ambiguous={**live,"multiple_eligible_objects":True,"hand_side":"left"}
        self.assertEqual(friendly_question(None,"en-US",ambiguous),"What's the item in the yellow box?")
        self.assertEqual(friendly_question(None,"zh-CN",ambiguous),"黄框里那个是什么呀？")
        unique={**ambiguous,"hand_referent_unique":True}
        self.assertEqual(friendly_question(None,"en-US",unique),"What's the one by your left hand?")
        self.assertEqual(friendly_question("speaker","zh-CN",{**unique,"ai_uncertainty":.4}),"你左手边那个是扬声器吗？")
        relative={**ambiguous,"relative_reference_unique":True,
            "relative_reference":{"trusted":True,"relation":"right_of","reference":"screen"}}
        self.assertEqual(friendly_question(None,"en-US",relative),"What's the one to the right of the screen?")
        self.assertNotIn("left hand",friendly_question(None,"en-US",{**ambiguous,"hand_side":"desk"}))
        legacy={**ambiguous,"highlighted_target":False}
        self.assertEqual(friendly_question(None,"en-US",legacy),"What is that?")

    def test_uncertain_named_live_candidate_keeps_open_intent_through_bilingual_clarification(self):
        live={"trusted":True,"eligible":True,"current_target_reliable":True,"target_id":"one",
            "target_generation":"generation","relation":"near_hand","ai_uncertainty":.7}
        for language,initial,near_hand in (("en-US","What is that?","I mean the one beside your hand. What is it?"),
                ("zh-CN","那是什么呀？","我指你手边那个，是什么呀？")):
            with self.subTest(language=language):
                self.assertEqual(question_intent("speaker",live),"object_identity")
                self.assertEqual(friendly_question("speaker",language,live),initial)
                self.assertEqual(clarification_question("speaker",language,live),near_hand)
                for relation,side in (("left_of","left"),("right_of","right")):
                    context={**live,"relative_reference":{"trusted":True,"relation":relation,"reference":"computer"}}
                    expected=(f"I mean the one to the {side} of the computer. What is it?" if language=="en-US" else
                        f"我指电脑{'左边' if relation=='left_of' else '右边'}的那个，是什么呀？")
                    self.assertEqual(clarification_question("speaker",language,context),expected)


if __name__=="__main__":unittest.main()
