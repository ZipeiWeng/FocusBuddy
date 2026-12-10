"""Synthetic explicit test-media recording, including a real MJPG codec test."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import camera_test_media as MEDIA


def image(value=10, *, width=24, height=16):
    return np.full((height,width,3),value,dtype=np.uint8)


def meta(index=0, original=None):
    original=image() if original is None else original
    return {"session_id":"synthetic-session","sample_id":f"sample-{index}","frame_id":index,
            "timestamp_utc":f"2099-01-01T00:00:{index:02d}Z","frame_width":original.shape[1],
            "frame_height":original.shape[0],"source_frame_sha256":hashlib.sha256(original.tobytes()).hexdigest(),
            "private_config_should_not_be_saved":{"access_key":"synthetic-private"}}


def manifest(state):
    return json.loads(MEDIA.local_path(state["manifest_path"]).read_text(encoding="utf-8"))


def events(state):
    return [json.loads(line) for line in MEDIA.local_path(state["events_path"]).read_text(encoding="utf-8").splitlines()]


class FakeWriter:
    def __init__(self,path,opened=True,fail_after=None):
        self.path=Path(path); self.frames=[]; self.opened=opened; self.fail_after=fail_after; self.closed=False
        self.path.write_bytes(b"fake-codec")
    def isOpened(self): return self.opened
    def write(self,frame):
        if self.fail_after is not None and len(self.frames)>=self.fail_after: raise OSError("synthetic disk failure")
        self.frames.append(frame.copy())
        with self.path.open("ab") as stream: stream.write(b"frame")
    def release(self): self.closed=True


class FakeCV:
    def __init__(self,**kwargs): self.writers=[]; self.kwargs=kwargs
    def VideoWriter_fourcc(self,*args): return 0
    def VideoWriter(self,path,codec,fps,size):
        writer=FakeWriter(path,**self.kwargs); writer.fps=fps; writer.size=size; self.writers.append(writer); return writer
    def imencode(self,*args,**kwargs): return cv2.imencode(*args,**kwargs)


class CameraTestMediaTests(unittest.TestCase):
    def test_temporary_metadata_lock_retries_without_repeating_video_or_losing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=5.)
            recorder.observe(image(),image(),meta(),timestamp_seconds=0.)
            real_replace=MEDIA.os.replace
            attempts=[]
            def sharing_lock(source,target):
                attempts.append((source,target))
                if len(attempts)<3:raise PermissionError('synthetic Windows sharing lock')
                return real_replace(source,target)
            with patch.object(MEDIA.os,'replace',side_effect=sharing_lock),patch.object(MEDIA.time,'sleep') as sleep:
                state=recorder.observe(image(),image(),meta(1),timestamp_seconds=1.)
            self.assertEqual(len(attempts),3)
            self.assertEqual(sleep.call_count,2)
            self.assertEqual(state['error_count'],0)
            self.assertEqual(manifest(state)['observed_source_frame_count'],2)
            self.assertFalse(list(MEDIA.local_path(state['directory']).glob('.manifest_*.tmp')))
            recorder.close()

    def test_permanent_metadata_lock_is_bounded_and_keeps_previous_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=5.)
            state=recorder.observe(image(),image(),meta(),timestamp_seconds=0.)
            path=MEDIA.local_path(state['manifest_path']);before=path.read_bytes()
            with patch.object(MEDIA.os,'replace',side_effect=PermissionError('permanent lock')) as replace, \
                    patch.object(MEDIA.time,'sleep') as sleep,self.assertRaises(PermissionError):
                recorder._manifest()
            self.assertEqual(replace.call_count,4)
            self.assertEqual(sleep.call_count,3)
            self.assertEqual(path.read_bytes(),before)
            self.assertFalse(list(path.parent.glob('.manifest_*.tmp')))
            recorder.close()

    def test_disabled_default_has_no_io_no_codec_and_no_validation_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/"not-created"
            with patch.object(MEDIA,"_load_cv2",side_effect=AssertionError("codec should not load")):
                recorder=MEDIA.CameraTestMediaRecorder(target)
                self.assertEqual(recorder.observe(None,None,{})["status"],"DISABLED")
                self.assertEqual(recorder.close()["status"],"DISABLED")
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_snapshot_pairs_retain_pixels_hashes_ids_and_only_requested_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=5)
            for index,timestamp in enumerate((0.,4.,5.,10.1)):
                original=image(index+10); comparison=image(index+30,width=48,height=32)
                state=recorder.observe(original,comparison,meta(index,original),timestamp_seconds=timestamp)
            state=recorder.close()
            self.assertEqual(state["snapshot_count"],3)
            self.assertEqual(state["video_frame_count"],0)
            data=manifest(state)
            self.assertFalse(data["continuous_raw_video_saved"])
            self.assertTrue(data["not_ground_truth"])
            self.assertEqual(data["observed_source_frame_count"],4)
            self.assertEqual(len(events(state)),4)
            root=MEDIA.local_path(state["directory"])
            self.assertEqual((root/".gitignore").read_text(),"*\n")
            self.assertEqual(len(list(root.glob("*.png"))),6)
            self.assertFalse(list(root.glob("*.avi")))
            for pair in data["snapshots"]:
                self.assertEqual(pair["status"],"OK")
                self.assertEqual(pair["sample_id"],f"sample-{pair['frame_id']}")
                for kind,expected in (("original",pair["frame_id"]+10),("comparison",pair["frame_id"]+30)):
                    saved=pair[kind]; raw=(root/saved["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(),saved["png_sha256"])
                    decoded=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    self.assertTrue(np.all(decoded==expected))
                    self.assertEqual(hashlib.sha256(decoded.tobytes()).hexdigest(),saved["pixels_sha256"])
            self.assertNotIn("synthetic-private",(root/"frames.jsonl").read_text())

    def test_slow_inference_repeats_previous_preview_and_keeps_source_associations(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,fps=4)
            for index,timestamp in enumerate((100.,101.,102.)):
                original=image(index+10); recorder.observe(original,image(index+40),meta(index,original),timestamp_seconds=timestamp)
            state=recorder.close()
            self.assertEqual(state["video_frame_count"],9)
            self.assertEqual(state["repeated_video_frames"],6)
            self.assertEqual(state["source_frames"],3)
            self.assertEqual([int(frame[0,0,0]) for frame in fake.writers[0].frames],[40,40,40,40,41,41,41,41,42])
            data=manifest(state)
            self.assertEqual(data["encoded_fps"],4)
            self.assertEqual(data["video_wall_time_span_seconds"],2.)
            self.assertLessEqual(abs(data["encoded_duration_seconds"]-2.),1/4)
            self.assertTrue(state["video_ready"])
            self.assertTrue(MEDIA.local_path(state["video_path"]).is_file())
            emitted=[r for event in events(state) for r in event["video_emissions"]]
            self.assertEqual({r["source_record_index"] for r in emitted},{0,1,2})
            self.assertTrue(any(r["repeated_preview"] for r in emitted))
            self.assertFalse(fake.writers[0].path.exists())

    def test_fractional_time_close_defaults_to_last_observation_not_monotonic(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,fps=10)
            recorder.observe(image(),image(40),meta(),timestamp_seconds=0.)
            recorder.observe(image(),image(80),meta(1),timestamp_seconds=.25)
            with patch.object(MEDIA.time,"monotonic",return_value=99999999.): state=recorder.close()
            self.assertEqual(state["video_frames"],3)
            self.assertEqual(state["error_count"],0)
            self.assertEqual(manifest(state)["last_observation_timestamp_seconds"],.25)
            self.assertEqual(recorder.close(),state)

    def test_explicit_close_holds_last_preview_until_requested_end(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,fps=4)
            recorder.observe(image(),image(90),meta(),timestamp_seconds=0.)
            state=recorder.close(timestamp_seconds=1.)
            self.assertEqual(state["video_frames"],5)
            self.assertEqual(state["repeated_video_frames"],4)
            self.assertTrue(events(state)[-1]["not_additional_inferences"])
            self.assertEqual(events(state)[-1]["kind"],"video_close_fill")

    def test_odd_video_dimensions_are_padded_but_snapshot_comparison_is_not_changed(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,snapshot_interval=15)
            comparison=image(80,width=25,height=17); before=comparison.copy()
            state=recorder.observe(image(),comparison,meta(),timestamp_seconds=0.)
            state=recorder.close()
            self.assertEqual(fake.writers[0].size,(26,18))
            self.assertEqual(fake.writers[0].frames[0].shape,(18,26,3))
            np.testing.assert_array_equal(fake.writers[0].frames[0][:17,:25],before)
            self.assertTrue(np.all(fake.writers[0].frames[0][17,:]==0))
            self.assertTrue(np.all(fake.writers[0].frames[0][:,25]==0))
            data=manifest(state)
            self.assertEqual(data["video_size"],[26,18])
            self.assertEqual(data["comparison_source_size"],[25,17])
            raw=MEDIA.local_path(state["directory"])/data["snapshots"][0]["comparison"]["path"]
            png=cv2.imdecode(np.frombuffer(raw.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(png,before)
            np.testing.assert_array_equal(comparison,before)

    def test_clock_reversal_large_gap_and_fill_burst_are_reported_without_hanging(self):
        cases=((10.,9.,10.,"clock moved backwards"),(0.,31.,10.,"catch-up limit"),(0.,6.,120.,"frame limit"))
        for start,end,fps,reason in cases:
            with self.subTest(reason=reason),tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()):
                recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,fps=fps)
                recorder.observe(image(),image(),meta(),timestamp_seconds=start)
                state=recorder.observe(image(),image(),meta(1),timestamp_seconds=end)
                self.assertEqual(state["status"],"ERROR")
                self.assertTrue(state["video_failed"])
                self.assertEqual(state["video_frames"],1)
                self.assertTrue(any(reason in r["message"] for r in state["errors"]))
                final=recorder.close()
                self.assertGreater(manifest(final)["error_count"],0)

    def test_encoder_or_writer_failure_is_local_evidence_and_does_not_raise(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=FakeCV(opened=False)):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,snapshot_interval=15)
            state=recorder.observe(image(),image(),meta(),timestamp_seconds=0.)
            self.assertEqual(state["status"],"ERROR")
            self.assertEqual(state["snapshot_count"],1)
            self.assertTrue(any(r["code"]=="video_write_failed" for r in state["errors"]))
            recorder.close()
        class BadPNG(FakeCV):
            def imencode(self,*args,**kwargs): return False,None
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=BadPNG()):
            recorder=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=15)
            state=recorder.observe(image(),image(),meta(),timestamp_seconds=0.)
            self.assertEqual(state["snapshot_count"],0)
            self.assertEqual(state["snapshot_attempts"],1)
            self.assertEqual(manifest(state)["snapshots"][0]["status"],"ERROR")
            recorder.close()

    def test_changed_video_dimensions_fail_explicitly_while_pngs_can_continue(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,snapshot_interval=.5)
            recorder.observe(image(),image(),meta(),timestamp_seconds=0.)
            state=recorder.observe(image(),image(width=26),meta(1),timestamp_seconds=1.)
            self.assertTrue(state["video_failed"])
            self.assertEqual(state["video_frames"],1)
            self.assertEqual(state["snapshot_count"],2)
            recorder.close()

    def test_wrong_hash_or_invalid_metadata_is_retained_as_error_without_saving_wrong_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=15)
            wrong=meta(); wrong["source_frame_sha256"]="0"*64
            state=recorder.observe(image(),image(),wrong,timestamp_seconds=0.)
            self.assertEqual(state["status"],"ERROR")
            self.assertEqual(state["snapshot_count"],0)
            self.assertEqual(events(state)[0]["status"],"ERROR")
            self.assertFalse(list(MEDIA.local_path(state["directory"]).glob("*.png")))
            recorder.close()

    def test_unique_runs_and_existing_final_video_are_never_overwritten(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory,patch.object(MEDIA,"_load_cv2",return_value=fake):
            first=MEDIA.CameraTestMediaRecorder(directory,record_video=True)
            state=first.observe(image(),image(),meta(),timestamp_seconds=0.)
            target=MEDIA.local_path(state["video_path"]); target.write_bytes(b"existing history")
            result=first.close()
            self.assertEqual(target.read_bytes(),b"existing history")
            self.assertTrue(any(r["code"]=="video_publish_failed" for r in result["errors"]))
            second=MEDIA.CameraTestMediaRecorder(directory,snapshot_interval=15)
            other=second.observe(image(),image(),meta(),timestamp_seconds=0.)
            self.assertNotEqual(state["directory"],other["directory"])
            second.close()

    def test_real_small_mjpg_avi_opens_with_duration_and_frame_content(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,fps=4.)
            for index,timestamp in enumerate((0.,.5,1.)):
                original=image(10+index); recorder.observe(original,image((index+1)*40),meta(index,original),timestamp_seconds=timestamp)
            state=recorder.close()
            self.assertEqual(state["error_count"],0,state["errors"])
            self.assertTrue(state["video_ready"])
            capture=cv2.VideoCapture(str(MEDIA.local_path(state["video_path"])))
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS),4.)
                values=[]
                while True:
                    success,frame=capture.read()
                    if not success: break
                    values.append(float(frame.mean()))
                self.assertEqual(len(values),5)
                np.testing.assert_allclose(values,[40,40,80,80,120],atol=8)
            finally: capture.release()

    def test_long_output_paths_support_video_publication_and_exact_png_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            base=MEDIA.local_path(directory); tree=base/"long-test"
            logical=Path(directory)/"long-test"
            while len(str(logical))<300: logical/="long_nested_media_directory_0123456789"
            try:
                recorder=MEDIA.CameraTestMediaRecorder(logical,record_video=True,snapshot_interval=15,fps=4.)
                recorder.observe(image(),image(80),meta(),timestamp_seconds=0.)
                state=recorder.close()
                self.assertEqual(state["error_count"],0,state["errors"])
                self.assertGreater(len(state["video_path"]),260)
                self.assertTrue(MEDIA.local_path(state["video_path"]).is_file())
                self.assertEqual(len(manifest(state)["snapshots"]),1)
                self.assertEqual(len(list(MEDIA.local_path(state["directory"]).glob("*.png"))),2)
                # Decode using a verified short copy: some OpenCV backends cannot
                # open extended Windows paths even though Python storage can.
                short=Path(directory)/"verify.avi"
                short.write_bytes(MEDIA.local_path(state["video_path"]).read_bytes())
                cap=cv2.VideoCapture(str(short))
                try:
                    self.assertTrue(cap.isOpened()); success,_=cap.read(); self.assertTrue(success)
                finally: cap.release()
            finally:
                target=tree.resolve(); target.relative_to(base); self.assertNotEqual(target,base)
                if target.exists(): shutil.rmtree(target)

    def test_bad_configuration_and_close_without_observations_have_no_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({"fps":0},{"fps":float("nan")},{"snapshot_interval":-1},{"snapshot_interval":float("inf")}):
                with self.assertRaises(ValueError): MEDIA.CameraTestMediaRecorder(directory,**kwargs)
            state=MEDIA.CameraTestMediaRecorder(directory,record_video=True).close()
            self.assertEqual(state["status"],"COMPLETED")
            self.assertEqual(list(Path(directory).iterdir()),[])


if __name__=="__main__": unittest.main()
