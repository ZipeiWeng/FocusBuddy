"""Phase 3 persistence tests: synthetic observations, never camera or cloud."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from data_collection.Camera import hand_roi_logging as LOG


def meta(index=1, timestamp="2099-01-01T23:59:59.123Z"):
    return {"session_id":"synthetic", "sample_id":f"sample-{index}", "frame_id":index,
            "timestamp_utc":timestamp, "camera_status":"CONNECTED", "frame_width":320,
            "frame_height":240, "actual_fps":4., "sample_dt_seconds":.25,
            "capture_config":{"policy":"latest", "private_nested":{"raw_point":[.25,.5]}}}


def detection(name="cell phone", index=67):
    return {"class_name":name, "class_id":index, "confidence":.873456789,
            "bbox_xyxy":[2.25,3.5,12.75,18.25], "detection_stage":"full_frame"}


def yolo(status="OK", boxes=None):
    return {"model_name":"yolo26m.pt", "inference_status":status,
            "raw_detections":([detection("bottle",39)] if boxes is None else boxes) if status=="OK" else None,
            "inference_ms":12. if status=="OK" else None,
            "config":{"conf":.25,"iou":.5,"imgsz":320}, "error":""}


def pose(status="OK"):
    return {"status":status, "model_name":"pose_landmarker_heavy.task", "timestamp_ms":1000,
            "inference_ms":40. if status=="OK" else None,
            "landmarks":[{"pose_index":0,"landmark_id":15,"landmark_name":"left_wrist",
                "x":.4,"y":.5,"z":-.1,"model_x":.2,"model_y":.25,"model_z":-.1,
                "analysis_x":None,"analysis_y":None,"visibility":.9,"presence":.8,
                "reliable":False,"reliability_status":"UNKNOWN",
                "reliability_reasons":["arm_chain_incomplete"]}] if status=="OK" else None,
            "config":{"pose_input_attempts":[{"landmarks":[{"x":.123,"y":.456}]}]}, "error":""}


def hand_roi(status="OK", hands=("left","right"), *, inference_status="OK", boxes=None):
    rois=[]
    for side in hands:
        raw=[detection()] if boxes is None else deepcopy(boxes)
        mapped=deepcopy(raw)
        for item in mapped:
            item["bbox_xyxy"]=[22.25,33.5,32.75,48.25]
        rois.append({"hand":side,"roi_id":side+"-frame-1","roi_xyxy":[20,30,100,110],
            "model_name":"yolo26m.pt", "inference_status":inference_status,
            "inference_ms":5. if inference_status=="OK" else None,
            "raw_detections":raw if inference_status=="OK" else None,
            "mapped_detections":mapped if inference_status=="OK" else None,
            "config":{"conf":.25,"iou":.5,"imgsz":320},"error":""})
    return {"schema_version":"hand_roi_v1","status":status,"fallback_reason":"" if hands else "no_current_reliable_wrists",
        "hand_status":{"left":{"status":"RELIABLE"},"right":{"status":"UNKNOWN"}},
        "rois":rois,"additional_inference_ms":5.*len(rois),"total_ms":11.,
        "comparison":{"full_frame_phone_count":0,"roi_phone_count":len(rois),
            "roi_only_phone_candidates":[{"bbox_xyxy":[22,33,32,48]}]},"config":{"scale":2.4}}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


class HandROILoggingTests(unittest.TestCase):
    def test_development_three_sources_keep_native_and_mapped_boxes_without_mutating_input(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs=(meta(),yolo(),pose(),{},hand_roi())
            before=deepcopy(inputs)
            logger=LOG.HandROIObservationLogger(directory)
            path=logger.write_sample(*inputs)["observations"]
            self.assertEqual(inputs,before)
            self.assertEqual(path.name,"camera_observations_v4_2099-01-01.csv")
            row=read(path)[0]
            self.assertEqual(list(row),LOG.FIELDS)
            self.assertEqual(row["schema_version"],LOG.SCHEMA_VERSION)
            self.assertEqual(row["hand_roi_count"],"2")
            self.assertEqual(row["hand_roi_detection_count"],"2")
            self.assertEqual(row["inference_ms"],"62.0")
            full=json.loads(row["yolo_detections_json"])[0]
            self.assertEqual(full["class_name"],"bottle")
            self.assertEqual(full["bbox_xyxy"],detection()["bbox_xyxy"])
            self.assertEqual(full["source"],"full_frame")
            roi=json.loads(row["hand_roi_json"])
            self.assertEqual(roi["processing_schema_version"],"hand_roi_v1")
            for entry in roi["rois"]:
                source=entry["hand"]+"_hand_roi"
                raw,mapped=entry["raw_detections"][0],entry["mapped_detections"][0]
                self.assertEqual(raw["bbox_xyxy"],[2.25,3.5,12.75,18.25])
                self.assertEqual(mapped["bbox_xyxy"],[22.25,33.5,32.75,48.25])
                self.assertEqual(raw["class_name"],"cell phone")
                self.assertEqual(raw["confidence"],.873456789)
                self.assertEqual(raw["coordinate_space"],"roi_pixels")
                self.assertEqual(mapped["coordinate_space"],"source_pixels")
                self.assertEqual(raw["raw_detection_stage"],"full_frame")
                for record in (entry,raw,mapped,full):
                    self.assertEqual(record["session_id"],"synthetic")
                    self.assertEqual(record["sample_id"],"sample-1")
                    self.assertEqual(record["frame_id"],1)
                    self.assertEqual(record["timestamp_utc"],"2099-01-01T23:59:59.123Z")
                self.assertEqual(raw["source"],source)
                self.assertEqual(mapped["source"],source)
            saved_pose=json.loads(row["pose_landmarks_json"])[0]
            self.assertEqual(saved_pose["model_x"],.2)
            self.assertEqual(saved_pose["x"],.4)
            self.assertFalse(saved_pose["reliable"])
            self.assertEqual(saved_pose["reliability_reasons"],["arm_chain_incomplete"])
            self.assertIsNone(saved_pose["analysis_x"])
            self.assertEqual(json.loads(row["pose_config_json"]),pose()["config"])

    def test_zero_roi_result_failure_and_no_roi_fallback_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            logger=LOG.HandROIObservationLogger(directory)
            path=logger.write_sample(meta(),yolo(boxes=[]),pose(),{},hand_roi(hands=("left",),boxes=[]))["observations"]
            logger.write_sample(meta(2),yolo(),pose(),{},hand_roi("ERROR",("left",),inference_status="ERROR"))
            logger.write_sample(meta(3),yolo(),pose("SKIPPED"),{},hand_roi("FULL_FRAME_FALLBACK",()))
            rows=read(path)
            self.assertEqual(rows[0]["yolo_detection_count"],"0")
            self.assertEqual(rows[0]["hand_roi_detection_count"],"0")
            self.assertEqual(json.loads(rows[0]["hand_roi_json"])["rois"][0]["raw_detections"],[])
            self.assertEqual(rows[1]["hand_roi_detection_count"],"")
            self.assertIsNone(json.loads(rows[1]["hand_roi_json"])["rois"][0]["raw_detections"])
            self.assertEqual(rows[2]["hand_roi_count"],"0")
            self.assertEqual(rows[2]["hand_roi_detection_count"],"")
            self.assertEqual(rows[2]["pose_landmarks_json"],"")

    def test_disconnected_state_has_unknown_counts_and_no_phantom_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata=meta(); metadata["camera_status"]="DISCONNECTED"
            roi={"status":"NOT_RUN","rois":[],"fallback_reason":"camera_disconnected",
                 "additional_inference_ms":None,"total_ms":None,
                 "comparison":{"full_frame_phone_count":None,"roi_phone_count":None}}
            path=LOG.HandROIObservationLogger(directory).write_sample(metadata,yolo("NOT_RUN"),pose("NOT_RUN"),{},roi)["observations"]
            row=read(path)[0]
            self.assertEqual(row["inference_ms"],"")
            self.assertEqual(row["hand_roi_detection_count"],"")
            self.assertEqual(row["hand_roi_status"],"NOT_RUN")
            self.assertEqual(json.loads(row["hand_roi_comparison_json"])["roi_phone_count"],None)

    def test_failed_mapping_retains_successful_model_output_and_other_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            value=hand_roi("ROI_ERROR",("left",))
            value["rois"][0].update(mapping_status="ERROR",mapped_detections=None,error="invalid_native_box")
            value["rois"][0]["raw_detections"][0]["bbox_xyxy"]=[1.,2.,3.]
            before=deepcopy(value)
            path=LOG.HandROIObservationLogger(directory).write_sample(meta(),yolo(),pose(),{},value)["observations"]
            row=read(path)[0]
            self.assertEqual(value,before)
            saved=json.loads(row["hand_roi_json"])["rois"][0]
            self.assertEqual(saved["inference_status"],"OK")
            self.assertEqual(saved["mapping_status"],"ERROR")
            self.assertEqual(saved["raw_detections"][0]["bbox_xyxy"],[1.,2.,3.])
            self.assertIsNone(saved["mapped_detections"])
            self.assertEqual(json.loads(row["yolo_detections_json"])[0]["class_name"],"bottle")
            self.assertEqual(json.loads(row["pose_landmarks_json"])[0]["model_x"],.2)

    def test_mapping_error_tags_nonfinite_native_coordinates_instead_of_fabricating_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            value=hand_roi("ROI_ERROR",("left",))
            value["rois"][0].update(mapping_status="ERROR",mapped_detections=None,error="nonfinite_box")
            value["rois"][0]["raw_detections"][0]["bbox_xyxy"][0]=float("nan")
            path=LOG.HandROIObservationLogger(directory).write_sample(meta(),yolo(),pose(),{},value)["observations"]
            row=read(path)[0]
            saved=json.loads(row["hand_roi_json"])["rois"][0]
            self.assertEqual(saved["raw_detections"][0]["bbox_xyxy"][0],{"raw_nonfinite_number":"nan"})
            self.assertIsNone(saved["mapped_detections"])
            self.assertIn("explicit_raw_nonfinite_number_tags",saved["raw_evidence_encoding"])
            self.assertTrue(value["rois"][0]["raw_detections"][0]["bbox_xyxy"][0]!=value["rois"][0]["raw_detections"][0]["bbox_xyxy"][0])

    def test_minimal_drops_all_coordinates_nested_config_and_error_details(self):
        with tempfile.TemporaryDirectory() as directory:
            output=yolo(); output["error"]="private error detail"
            logger=LOG.HandROIObservationLogger(directory,"minimal")
            path=logger.write_sample(meta(),output,pose(),{"config":{"secret":"private"}},hand_roi())["observations"]
            row=read(path)[0]
            for name in LOG._DETAIL_FIELDS:
                self.assertEqual(row[name],"")
            text=path.read_text(encoding="utf-8")
            for private in ("private error detail","raw_point","pose_input_attempts","bbox_xyxy","private_nested"):
                self.assertNotIn(private,text)
            comparison=json.loads(row["hand_roi_comparison_json"])
            self.assertEqual(comparison,{"full_frame_phone_count":0,"roi_phone_count":2,"roi_only_phone_candidate_count":1})
            self.assertEqual(row["pose_model_name"],"pose_landmarker_heavy.task")
            self.assertEqual(row["hand_roi_status"],"OK")
            self.assertTrue(logger.latest_sample["hand_roi"]["rois"])

    def test_ephemeral_creates_no_directory_or_media_but_keeps_latest_ram_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/"not-created"
            logger=LOG.HandROIObservationLogger(root,"ephemeral")
            self.assertFalse(root.exists())
            self.assertEqual(logger.write_sample(meta(),yolo(),pose(),{},hand_roi()),{})
            self.assertFalse(root.exists())
            self.assertEqual(logger.latest_sample["hand_roi"]["rois"][0]["mapped_detections"][0]["source"],"left_hand_roi")
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_utc_partition_appends_without_touching_v3_or_historical_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            legacy=root/"camera_observations_v3_2099-01-01.csv"; legacy.write_bytes(b"historical,header\nretain,bytes\n")
            other=root/"old_pose_result.csv"; other.write_bytes(b"old,results\n")
            logger=LOG.HandROIObservationLogger(root)
            first=logger.write_sample(meta(),yolo(),pose(),{},hand_roi())["observations"]
            second=logger.write_sample(meta(2,"2099-01-02T00:00:00Z"),yolo(),pose(),{},hand_roi())["observations"]
            logger.write_sample(meta(3),yolo(),pose(),{},hand_roi())
            self.assertEqual(len(read(first)),2)
            self.assertEqual(len(read(second)),1)
            self.assertEqual(legacy.read_bytes(),b"historical,header\nretain,bytes\n")
            self.assertEqual(other.read_bytes(),b"old,results\n")
            self.assertFalse(any(path.suffix.lower() in (".png",".jpg",".mp4",".avi") for path in root.rglob("*")))

    def test_incompatible_v4_header_is_rejected_without_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"camera_observations_v4_2099-01-01.csv"
            original=b"unknown,header\nhistory,data\n"; path.write_bytes(original)
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                LOG.HandROIObservationLogger(directory).write_sample(meta(),yolo(),pose(),{},hand_roi())
            self.assertEqual(path.read_bytes(),original)

    def test_parallel_writers_share_one_header_and_keep_complete_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            def write(index):
                return LOG.HandROIObservationLogger(directory).write_sample(meta(index),yolo(),pose(),{},hand_roi())["observations"]
            with ThreadPoolExecutor(max_workers=5) as pool:
                paths=list(pool.map(write,range(1,21)))
            rows=read(paths[0])
            self.assertEqual(len(rows),20)
            self.assertEqual({row["sample_id"] for row in rows},{f"sample-{i}" for i in range(1,21)})
            self.assertEqual(paths[0].read_text(encoding="utf-8-sig").count(",".join(LOG.FIELDS)),1)
            for row in rows:
                self.assertEqual(json.loads(row["hand_roi_json"])["sample_id"],row["sample_id"])

    def test_invalid_nested_link_or_states_fail_before_directory_creation(self):
        for edit in (
            lambda roi:roi.update(frame_id=999),
            lambda roi:roi["rois"][0].update(sample_id="different"),
            lambda roi:roi["rois"][0]["raw_detections"][0].update(timestamp_utc="2098-01-01T00:00:00Z"),
            lambda roi:roi["rois"][0].update(raw_detections=None),
            lambda roi:roi["rois"][0].update(mapped_detections=None),
            lambda roi:roi["rois"][1].update(roi_id=roi["rois"][0]["roi_id"]),
            lambda roi:roi["rois"][0]["raw_detections"][0].update(confidence=float("nan")),
        ):
            with self.subTest(edit=edit),tempfile.TemporaryDirectory() as directory:
                target=Path(directory)/"not-created"; value=hand_roi(); edit(value)
                with self.assertRaises((ValueError,TypeError)):
                    LOG.HandROIObservationLogger(target).write_sample(meta(),yolo(),pose(),{},value)
                self.assertFalse(target.exists())

    def test_long_windows_paths_work_without_machine_settings_change(self):
        with tempfile.TemporaryDirectory() as directory:
            base=LOG.local_path(directory)
            target=base/"long-test"/("segment_"+"a"*90)/("segment_"+"b"*90)
            try:
                output=LOG.HandROIObservationLogger(target).write_sample(meta(),yolo(),pose(),{},hand_roi())["observations"]
                self.assertGreater(len(str(output)),260)
                self.assertEqual(len(read(output)),1)
            finally:
                cleanup=(base/"long-test").resolve(); cleanup.relative_to(base)
                self.assertNotEqual(cleanup,base)
                if cleanup.exists(): shutil.rmtree(cleanup)

    def test_unsupported_layout_and_mode_are_rejected_without_files(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({"csv_layout":"split"},{"recording_mode":"unknown"}):
                with self.assertRaises(ValueError): LOG.HandROIObservationLogger(directory,**kwargs)
            self.assertEqual(list(Path(directory).iterdir()),[])


if __name__=="__main__": unittest.main()
