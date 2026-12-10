"""Real registry/memory/gate/worker with deterministic pixels and mock speech."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock,patch

from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
from data_collection.Camera.ai_discovery_memory import AiDiscoveryMemoryAdapter
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback,WINDOW
from data_collection.Camera.voice_interaction_gate import InteractionQuestionGate
from tests.test_ai_scene_discovery import Frames,ManualExecutor,scene
from tests.test_voice_interaction_gate import fixture
from tests.test_recognition_voice_preview import Display


class LiveMidconfidenceQuestionTests(unittest.TestCase):
    def exercise(self,*,interaction=True,displayed=True):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        memory=RecognitionMemory(Path(temp.name)/"memory")
        adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True,
            question_min_uncertainty=1-.9);self.addCleanup(adapter.close)
        frames=Frames();executor=ManualExecutor()
        registry=AiSceneDiscoveryRegistry(executor=executor,max_sync_ms=100,
            track_question_candidates=True,question_min_uncertainty=1-.9);self.addCleanup(registry.close)
        clock_base=time.monotonic()
        source_image,source=frames.get(1);source["received_monotonic"]=clock_base-1.2
        registry.observe(source_image,source,{},[])
        image,meta=frames.get(2);meta["received_monotonic"]=clock_base-.8
        pending=registry.observe(image,meta,scene(source,uncertainty=.18),[])
        adapter.observe(pending);self.assertTrue(adapter.flush(2.))
        refs=adapter.stats()["recent_record_refs"];self.assertEqual(len(refs),1)
        while executor.jobs:executor.complete()
        gate=InteractionQuestionGate(min_ai_uncertainty=1-.9)
        for number in (3,4):
            image,meta=frames.get(number);meta.update(frame_width=320,frame_height=240,
                received_monotonic=clock_base-(.4 if number==3 else 0.))
            current=registry.observe(image,meta,{},[])
            self.assertEqual(len(current["question_targets"]),1,current)
            target=current["question_targets"][0]
            _,pose,roi,_=fixture(number)
            identity={key:meta[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
            pose["config"].update(source_session_id=meta["session_id"],source_frame_id=number,
                source_frame_sha256=meta["source_frame_sha256"])
            box=target["bbox_xyxy"]
            wrist=[(box[0]+box[2])/2,(box[1]+box[3])/2] if interaction else [250.,200.]
            elbow=[wrist[0],wrist[1]-35.]
            for point in pose["landmarks"]:
                position=wrist if point["landmark_id"]==15 else elbow if point["landmark_id"]==13 else None
                if position:
                    point.update(x=position[0]/320,y=position[1]/240,analysis_x=position[0]/320,analysis_y=position[1]/240)
            roi.update(identity)
            for region in roi["rois"]:
                region.update(identity)
                if region["hand"]=="left":region.update(wrist_xy=wrist,reliable_elbow_xy=elbow,
                    roi_xyxy=[wrist[0]-40,wrist[1]-30,wrist[0]+40,wrist[1]+50])
            assessment=gate.observe(meta,pose,roi,current["question_targets"])
        self.assertEqual(assessment["decisions"][0]["eligible"],interaction)
        recognizer=Mock();display=Display();seen=[]
        preview=LocalVoicePreviewFeedback(memory,enabled=True,recognizer=recognizer,min_ai_uncertainty=1-.9)
        self.addCleanup(preview.close,display)
        def answer(text,**options):
            question=preview.controller.get_question(preview.controller._active);seen.append(deepcopy(question))
            self.assertTrue(text.startswith("Is that a speaker"),text)
            self.assertEqual(question["source_identity"]["frame_id"],source["frame_id"])
            receipt=question["current_target_presentation"]
            self.assertEqual(receipt["presentation_kind"],"live_current_target")
            self.assertEqual(receipt["current_identity"]["frame_id"],meta["frame_id"])
            self.assertEqual(receipt["target_id"],target["track_id"])
            self.assertEqual(receipt["target_generation"],target["generation"])
            return {"status":"recognized","text":"yes","confidence":.99}
        recognizer.ask.side_effect=answer
        if displayed:display.imshow("MAIN LIVE",image)
        def pump():
            preview.present(source_image,source,adapter.stats()["recent_record_ids"],display,record_refs=refs,
                question_targets=current["question_targets"],interaction_assessment=assessment,current_meta=meta,
                current_image=image,current_frame_displayed=displayed,source_detections=[],current_detections=[])
        with patch.object(preview.worker,"offer_record",wraps=preview.worker.offer_record) as offer,\
                patch.object(preview.worker,"acknowledge_current_target",wraps=preview.worker.acknowledge_current_target) as ack:
            if interaction and displayed:
                deadline=time.monotonic()+2.;tick=threading.Event()
                while time.monotonic()<deadline and memory.get(refs[0]["record_id"])["verification_status"]!="USER_CONFIRMED":
                    pump();tick.wait(.003)
                self.assertEqual(memory.get(refs[0]["record_id"])["verification_status"],"USER_CONFIRMED")
                self.assertEqual(offer.call_count,1);self.assertEqual(ack.call_count,1)
                self.assertEqual(recognizer.ask.call_count,1);self.assertEqual(len(seen),1)
                result=memory.get(refs[0]["record_id"])
                self.assertFalse(result["bbox_verified"]);self.assertEqual(memory.list_training_samples(),[])
            else:
                for _ in range(3):pump()
                offer.assert_not_called();ack.assert_not_called();recognizer.ask.assert_not_called()
                self.assertEqual(memory.get(refs[0]["record_id"])["verification_status"],"PSEUDO_LABEL")
        self.assertFalse(any(name==WINDOW for name,_ in display.shown))
        self.assertFalse(list(Path(temp.name).rglob("*.wav")));self.assertFalse(list(Path(temp.name).rglob("*.png")))

    def test_mid_confidence_new_ai_class_reaches_real_worker_and_same_target_live_ack(self):
        self.exercise()

    def test_same_mid_confidence_track_without_current_hand_interaction_stays_silent(self):
        self.exercise(interaction=False)

    def test_same_eligible_track_without_actual_main_display_ack_stays_silent(self):
        self.exercise(displayed=False)


if __name__=="__main__":unittest.main()
