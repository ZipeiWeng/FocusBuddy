"""Metadata-only recognition imports using synthetic proposals and local SQLite."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest

import numpy as np

from data_collection.Camera.ai_discovery_memory import AiDiscoveryMemoryAdapter
from data_collection.Camera.recognition_memory import RecognitionMemory


def proposal(**changes):
    value = {"origin_source":{"session_id":"session","frame_id":5,"sample_id":"sample-5",
        "timestamp_utc":"2026-12-08T15:00:05Z","source_frame_sha256":"1"*64,
        "request_id":"request-5","model":"mock-vision","uncertainty":.1,"object_class":"speaker"},
        "source_bbox_xyxy":[10,20,50,70],"object_class":"speaker","candidate_class":"speaker",
        "visibility":"visible","uncertainty":.1,"label_source":"AI","label_verification":"PSEUDO_LABEL",
        "is_ground_truth":False,"live_eligible":True,"eligibility_reason":"eligible_source_object",
        "source_locally_represented":False}
    value.update(changes)
    return value


class BlockingMemory:
    enabled = True
    def __init__(self):
        self.started=threading.Event();self.release=threading.Event();self.calls=[]
    def add_candidate(self, value, **kwargs):
        self.started.set();self.release.wait(2.)
        self.calls.append((value,kwargs));return "synthetic-record"


class AiDiscoveryMemoryTests(unittest.TestCase):
    def test_actual_sqlite_metadata_only_and_immutable_source(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            raw=proposal();before=deepcopy(raw)
            self.assertTrue(adapter.submit(raw))
            self.assertTrue(adapter.flush(2.))
            stats=adapter.close()
            records=memory.list_records()
            self.assertEqual(len(records),1)
            saved=records[0]
            self.assertEqual(saved["verification_status"],"PSEUDO_LABEL")
            self.assertEqual(saved["object_class"],"speaker")
            self.assertFalse(saved["bbox_verified"])
            self.assertFalse(saved["training_sample_saved"])
            self.assertEqual(saved["source"]["source_frame_sha256"],"1"*64)
            self.assertEqual(saved["source"]["timestamp_utc"],"2026-12-08T15:00:05+00:00")
            self.assertEqual(saved["ai_model_name"],"mock-vision")
            self.assertIsNone(saved["original_yolo"]["class_name"])
            self.assertFalse(saved["original_yolo"]["detection_present"])
            self.assertEqual(raw,before)
            self.assertEqual(stats["images_saved"],0)
            self.assertEqual(stats["baseline_memory_reads"],0)
            self.assertTrue(stats["close_complete"])
            self.assertEqual(list(Path(temp).rglob("*.png")),[])
            self.assertEqual(list(Path(temp).rglob("*.pt")),[])

    def test_exact_duplicate_and_restart_do_not_overwrite_user_correction(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            first=AiDiscoveryMemoryAdapter(memory,enabled=True)
            self.assertTrue(first.submit(proposal()))
            self.assertFalse(first.submit(proposal()))
            self.assertTrue(first.flush(2.));first.close()
            saved=memory.list_records()[0]
            corrected=memory.correct(saved["record_id"],"camera",reviewer="person",bbox_verified=True)
            self.assertEqual(corrected["verification_status"],"USER_CONFIRMED")
            second=AiDiscoveryMemoryAdapter(memory,enabled=True)
            self.assertTrue(second.submit(proposal()))
            self.assertTrue(second.flush(2.));second.close()
            self.assertEqual(len(memory.list_records()),1)
            latest=memory.get(saved["record_id"])
            self.assertEqual(latest["object_class"],"camera")
            self.assertEqual(latest["verification_status"],"USER_CONFIRMED")
            self.assertEqual(latest["revision"],2)

    def test_uncertain_candidate_is_pseudo_and_cannot_save_or_export_pixels(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            self.assertTrue(adapter.submit(proposal(uncertainty=.85,live_eligible=False,eligibility_reason="uncertain")))
            self.assertTrue(adapter.flush(2.));adapter.close()
            saved=memory.list_records()[0]
            self.assertEqual(saved["verification_status"],"PSEUDO_LABEL")
            self.assertIsNone(saved["object_class"])
            self.assertEqual(saved["ai_result"]["candidate_class"],"speaker")
            image=np.zeros((100,100,3),np.uint8)
            with self.assertRaises(PermissionError):
                memory.save_training_sample(saved["record_id"],image,[10,20,50,70],consent=False)
            with self.assertRaises(ValueError):
                memory.save_training_sample(saved["record_id"],image,[10,20,50,70],consent=True,bbox_verified=True,annotation_complete=True)
            exported=memory.export_training(Path(temp)/"export",class_map={"speaker":0})
            self.assertEqual(exported["samples"],[])
            self.assertFalse(exported["training_started"])
            self.assertFalse(exported["model_weights_modified"])
            self.assertEqual(list(Path(temp).rglob("*.png")),[])

    def test_disabled_ephemeral_and_disabled_store_create_nothing(self):
        with TemporaryDirectory() as temp:
            for mode,enabled,store_enabled in (("development",False,True),("ephemeral",True,True),("minimal",True,False)):
                root=Path(temp)/(mode+str(enabled)+str(store_enabled))
                memory=RecognitionMemory(root,enabled=store_enabled)
                adapter=AiDiscoveryMemoryAdapter(memory,enabled=enabled,logging_mode=mode)
                self.assertFalse(adapter.submit(proposal()))
                self.assertFalse(adapter.observe({"source_proposals":[proposal()]})["enabled"])
                self.assertTrue(adapter.close()["close_complete"])
                self.assertFalse(root.exists())

    def test_pixels_credentials_and_unbounded_metadata_rejected_before_disk(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)/"not-created";memory=RecognitionMemory(root)
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,max_record_bytes=8000)
            invalid=[{"extra":np.zeros((3,3,3),np.uint8)}, {"extra":b"pixels"},
                {"extra":{"api_key":"private-value"}}, {"extra":"data:image/png;base64,abc"},
                {"extra":"sk-"+"z"*30}, {"extra":float("nan")}, {"extra":"x"*5000},
                {"source_bbox_xyxy":[10,20,10,70]}]
            for changes in invalid:
                with self.subTest(changes=list(changes)):
                    self.assertFalse(adapter.submit(proposal(**changes)))
            self.assertFalse(root.exists())
            self.assertEqual(adapter.stats()["rejected_metadata"],len(invalid))
            adapter.close()

    def test_observe_only_source_proposals_and_no_pixels_saved(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            adapter.observe({"objects":[proposal()],"events":[proposal()]})
            self.assertFalse(memory.database_path.exists())
            adapter.observe({"source_proposals":[proposal(),proposal()]})
            self.assertTrue(adapter.flush(2.));stats=adapter.close()
            self.assertEqual(stats["admitted"],1)
            self.assertEqual(stats["duplicates_coalesced"],1)
            self.assertEqual(len(memory.list_records()),1)

    def test_locally_represented_objects_are_not_imported_as_new_discoveries(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            self.assertFalse(adapter.submit(proposal(source_locally_represented=True)))
            self.assertFalse(memory.database_path.exists())
            self.assertEqual(adapter.close()["already_locally_represented_skipped"],1)

    def test_opt_in_retains_local_uncertain_candidates_without_inventing_yolo_label(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True)
            raw=proposal(source_locally_represented=True,uncertainty=.7,object_class=None,
                candidate_class="electronic component",live_eligible=False)
            before=deepcopy(raw)
            self.assertTrue(adapter.submit(raw))
            self.assertTrue(adapter.flush(2.));stats=adapter.close()
            saved=memory.list_records()[0]
            self.assertEqual(raw,before)
            self.assertEqual(saved["verification_status"],"PSEUDO_LABEL")
            self.assertIsNone(saved["object_class"])
            self.assertEqual(saved["ai_result"]["candidate_class"],"electronic component")
            self.assertEqual(saved["ai_result"]["status"],"ambiguous")
            self.assertEqual(saved["local_detection_status"],"MATCHING_LOCAL_DETECTION_CLASS_UNAVAILABLE")
            self.assertTrue(saved["original_yolo"]["detection_present"])
            for key in ("class_name","confidence","bbox_xyxy"):
                self.assertIsNone(saved["original_yolo"][key])
            self.assertFalse(saved["live_eligible"])
            self.assertFalse(saved["training_eligible"])
            self.assertTrue(stats["include_locally_represented_uncertain"])
            self.assertEqual(stats["images_saved"],0)

    def test_opt_in_local_candidates_require_uncertainty_threshold_and_valid_name(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True)
            self.assertFalse(adapter.submit(proposal(source_locally_represented=True,uncertainty=.29)))
            self.assertFalse(memory.database_path.exists())
            self.assertTrue(adapter.submit(proposal(local_detection_present=True,source_locally_represented=None,
                uncertainty=.30)))
            self.assertTrue(adapter.flush(2.));adapter.close()
            records=memory.list_records()
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]["ai_result"]["status"],"ambiguous")
            self.assertIsNone(records[0]["object_class"])
            self.assertTrue(records[0]["original_yolo"]["detection_present"])
            self.assertFalse(records[0]["live_eligible"])

    def test_unknown_candidate_metadata_never_becomes_a_verified_or_training_label(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True)
            self.assertTrue(adapter.submit(proposal(source_locally_represented=True,uncertainty=.8,
                object_class=None,candidate_class="unknown")))
            self.assertTrue(adapter.flush(2.));adapter.close()
            saved=memory.list_records()[0]
            self.assertEqual(saved["verification_status"],"PSEUDO_LABEL")
            self.assertIsNone(saved["object_class"])
            self.assertEqual(saved["ai_result"]["status"],"ambiguous")
            self.assertIsNone(saved["ai_result"]["object_class"])
            self.assertFalse(saved["live_eligible"])
            for field in ("training_eligible","bbox_verified","training_image_consent","training_sample_saved","training_started"):
                self.assertFalse(saved[field])

    def test_opt_in_does_not_bypass_ephemeral_or_persist_unlocalized_box(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            disabled=AiDiscoveryMemoryAdapter(memory,enabled=True,logging_mode="ephemeral",
                include_locally_represented_uncertain=True)
            self.assertFalse(disabled.submit(proposal(source_locally_represented=True,uncertainty=.8)))
            disabled.close()
            self.assertFalse(memory.database_path.exists())
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True)
            self.assertTrue(adapter.submit(proposal(source_locally_represented=True,uncertainty=.9,
                source_bbox_xyxy=None,object_class=None,candidate_class="speaker",live_eligible=False)))
            self.assertTrue(adapter.flush(2.));adapter.close()
            saved=memory.list_records()[0]
            self.assertEqual(saved["localization_status"],"UNLOCALIZED")
            self.assertIsNone(saved["target_bbox_xyxy"])
            self.assertTrue(saved["original_yolo"]["detection_present"])
            self.assertFalse(saved["training_eligible"])

    def test_unlocalized_and_unknown_local_match_retained_without_invented_box(self):
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            raw=proposal(source_bbox_xyxy=None,object_class=None,candidate_class="circuit board",uncertainty=.8,
                live_eligible=False,source_locally_represented=None)
            self.assertTrue(adapter.submit(raw));self.assertTrue(adapter.flush(2.));adapter.close()
            saved=memory.list_records()[0]
            self.assertIsNone(saved["object_class"])
            self.assertIsNone(saved["target_bbox_xyxy"])
            self.assertIsNone(saved["source_bbox_xyxy"])
            self.assertEqual(saved["localization_status"],"UNLOCALIZED")
            self.assertEqual(saved["ai_result"]["status"],"ambiguous")
            self.assertEqual(saved["ai_result"]["candidate_class"],"circuit board")
            self.assertEqual(saved["local_detection_status"],"UNKNOWN_LOCAL_MATCH_STATUS")
            self.assertIsNone(saved["original_yolo"]["detection_present"])
            self.assertFalse(saved["live_eligible"])
            self.assertFalse(saved["training_eligible"])

    def test_registry_actual_metadata_output_imports_source_not_current_frame(self):
        from tests.test_ai_scene_discovery import Frames, ManualExecutor, scene
        from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True)
            registry=AiSceneDiscoveryRegistry(executor=ManualExecutor(),max_sync_ms=100)
            try:
                frames=Frames();image,source=frames.get(1)
                registry.observe(image,source,{},[])
                image,current=frames.get(2)
                result=registry.observe(image,current,scene(source),[])
                self.assertTrue(result["source_proposals"])
                adapter.observe(result)
                self.assertTrue(adapter.flush(2.))
                records=memory.list_records()
                self.assertEqual(len(records),1)
                self.assertEqual(records[0]["frame_id"],1)
                self.assertEqual(records[0]["sample_id"],source["sample_id"])
                self.assertEqual(records[0]["source_frame_sha256"],source["source_frame_sha256"])
                self.assertEqual(records[0]["ai_model_name"],"mock-vision")
                self.assertEqual(records[0]["verification_status"],"PSEUDO_LABEL")
            finally:registry.close();adapter.close()

    def test_queue_full_never_waits_for_database_and_close_deadline_explicit(self):
        memory=BlockingMemory();adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,queue_capacity=1)
        try:
            self.assertTrue(adapter.submit(proposal()))
            self.assertTrue(memory.started.wait(.5))
            next_value=proposal();next_value["origin_source"]["request_id"]="request-6"
            started=time.monotonic();self.assertTrue(adapter.submit(next_value))
            next_value=deepcopy(next_value);next_value["origin_source"]["request_id"]="request-7"
            self.assertFalse(adapter.submit(next_value))
            self.assertLess(time.monotonic()-started,.1)
            started=time.monotonic();stats=adapter.close(.02)
            self.assertLess(time.monotonic()-started,.15)
            self.assertFalse(stats["flushed"])
            self.assertFalse(stats["close_complete"])
            self.assertEqual(stats["queue_full_dropped"],1)
            self.assertGreaterEqual(stats["close_discarded_queued"],1)
        finally:
            memory.release.set();adapter.close(1.)

    def test_write_budget_and_disk_error_are_safe_without_retries(self):
        class FailedMemory:
            enabled=True
            def add_candidate(self,*args,**kwargs):raise OSError("Disk quota exceeded; secret-body-not-logged")
        adapter=AiDiscoveryMemoryAdapter(FailedMemory(),enabled=True,max_records=1)
        self.assertTrue(adapter.submit(proposal()))
        self.assertTrue(adapter.flush(1.))
        second=proposal();second["origin_source"]["request_id"]="request-6"
        self.assertFalse(adapter.submit(second))
        stats=adapter.close()
        self.assertEqual(stats["storage_errors"],1)
        self.assertEqual(stats["write_budget_blocked"],1)
        self.assertEqual(stats["last_error_type"],"OSError")
        self.assertNotIn("secret-body",str(stats))

    def test_candidate_import_key_is_atomic_in_existing_sqlite_transaction(self):
        with TemporaryDirectory() as temp:
            first=RecognitionMemory(Path(temp)/"memory",write_timeout_seconds=2.)
            second=RecognitionMemory(Path(temp)/"memory",write_timeout_seconds=2.)
            raw={"ai_result":{"status":"confirmed_candidate","object_class":"speaker"}}
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(lambda i:(first if i%2 else second).add_candidate(raw,import_key="test-same-import"),range(8)))
            self.assertEqual(len(set(results)),1)
            self.assertEqual(len(first.list_records()),1)


if __name__ == "__main__":
    unittest.main()
