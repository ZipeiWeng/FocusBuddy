"""Training audit does not promote class-only labels or start training."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.recognition_training_readiness import audit, write_report, _open_readonly_memory
from data_collection.Camera.ai_pose_paths import local_path


def source(root, session="s1"):
    pixels=np.zeros((40,60,3),np.uint8)
    ok,encoded=cv2.imencode('.png',pixels);assert ok
    data=encoded.tobytes();(root/'original.png').write_bytes(data)
    return {"source_id":"D","session_id":session,"frame_id":1,"sample_id":"one","image_path":"original.png",
        "image_sha256":hashlib.sha256(data).hexdigest(),"source_frame_sha256":hashlib.sha256(pixels.tobytes()).hexdigest(),
        "frame_width":60,"frame_height":40,"objects":[],"complete":False}


class TrainingReadinessTests(unittest.TestCase):
    def test_readonly_open_does_not_create_a_missing_database_or_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=local_path(tmp);missing=root/'not_created'/'recognition_memory.sqlite3'
            before=set(root.iterdir())
            with self.assertRaises(FileNotFoundError):_open_readonly_memory(missing)
            self.assertFalse(missing.exists());self.assertEqual(set(root.iterdir()),before)

    def test_real_long_native_path_with_uri_special_characters_is_readonly_and_auditable(self):
        # Keep the owned temporary root extended-length for Windows cleanup too.
        with tempfile.TemporaryDirectory(dir=str(local_path(tempfile.gettempdir()))) as tmp:
            root=local_path(tmp);directory=root/'space # percent% 审核'
            for index in range(5):directory=directory/(str(index)+'_'+('long_segment_'*4))
            directory.mkdir(parents=True)
            path=directory/'recognition_memory.sqlite3'
            self.assertGreater(len(str(path)),300)
            connection=sqlite3.connect(str(path))
            connection.execute('CREATE TABLE records (id TEXT,payload TEXT)')
            connection.execute('CREATE TABLE training_samples (payload TEXT)')
            connection.execute('INSERT INTO records VALUES (?,?)',('one',json.dumps({
                'verification_status':'PSEUDO_LABEL','valid':True,'revision':1})))
            connection.commit();connection.close()
            before=path.read_bytes();before_files=set(directory.iterdir())
            readonly=_open_readonly_memory(path)
            try:
                self.assertEqual(readonly.execute('SELECT id FROM records').fetchall(),[('one',)])
                with self.assertRaises(sqlite3.OperationalError):
                    readonly.execute("INSERT INTO records VALUES ('forbidden','{}')")
                with self.assertRaises(sqlite3.OperationalError):
                    readonly.execute('CREATE TABLE forbidden (id TEXT)')
            finally:readonly.close()
            result=audit(root)
            self.assertEqual(result['audit_errors'],[])
            self.assertEqual(len(result['recognition_memory_stores']),1)
            self.assertEqual(result['recognition_memory_stores'][0]['statuses'],{'PSEUDO_LABEL':1})
            self.assertEqual(result['eligible_unique_images'],0)
            self.assertEqual(path.read_bytes(),before);self.assertEqual(set(directory.iterdir()),before_files)

    def test_unrelated_list_manifest_is_skipped_but_broken_labels_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);voice=root/'voice';voice.mkdir()
            (voice/'manifest.json').write_text('[{"audio":"example.wav"}]',encoding='utf-8')
            result=audit(root)
            self.assertEqual(result['audit_errors'],[])
            self.assertEqual(result['eligible_unique_images'],0)
            (root/'human_labels.json').write_text('[]',encoding='utf-8')
            result=audit(root)
            self.assertEqual(len(result['audit_errors']),1)
            self.assertIn('Annotation metadata must contain an object',result['audit_errors'][0]['error'])

    def test_duplicate_labels_and_overlays_are_not_training_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);s=source(root)
            (root/'review_manifest.json').write_text(json.dumps({'sources':[s]}),encoding='utf-8')
            labels=json.dumps({'labels':{'D1':{'object_name':'laptop'}}})
            for folder in ['one','duplicate']:
                p=root/folder;p.mkdir();(p/'human_labels.json').write_text(labels)
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=audit(root)
            self.assertEqual(result['unique_known_original_pixel_hashes'],1)
            self.assertEqual(len(result['unique_human_label_documents']),1)
            self.assertEqual(result['eligible_unique_images'],0)
            self.assertFalse(result['ready_for_training']);self.assertFalse(result['training_started'])
            self.assertEqual(result['status'],'NOT_READY')
            self.assertEqual({str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()},before)

    def test_complete_manual_bbox_is_eligible_but_one_session_cannot_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);s=source(root);s.update(complete=True,objects=[{'class_name':'laptop','bbox_xyxy':[1,2,40,30],'visibility':'visible','reviewer':'human'}])
            (root/'independent_ground_truth.json').write_text(json.dumps({'sources':[s]}))
            result=audit(root)
            self.assertEqual(result['eligible_unique_images'],1)
            self.assertEqual(result['eligible_class_box_counts'],{'laptop':1})
            self.assertEqual(result['eligible_independent_sessions'],1)
            self.assertIn('INSUFFICIENT_INDEPENDENT_SESSIONS_FOR_TRAIN_VALIDATION_TEST',result['blockers'])
            s['objects'].append({'visibility':'uncertain','bbox_xyxy':[42,2,58,20]})
            (root/'independent_ground_truth.json').write_text(json.dumps({'sources':[s]}))
            self.assertEqual(audit(root)['eligible_unique_images'],0)

    def test_pseudo_memory_is_not_verified_training_and_db_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'recognition_memory.sqlite3'
            db=sqlite3.connect(p)
            db.execute('CREATE TABLE records (id TEXT,payload TEXT)')
            db.execute('CREATE TABLE training_samples (payload TEXT)')
            db.execute('INSERT INTO records VALUES (?,?)',('one',json.dumps({'verification_status':'PSEUDO_LABEL','valid':True,'revision':1})))
            db.execute('INSERT INTO training_samples VALUES (?)',(json.dumps({'record_id':'one','valid':True,'bbox_verified':True,'annotation_complete':True,'export_eligible':True,'record_revision':1}),))
            db.commit();db.close();before=p.read_bytes()
            result=audit(root)
            self.assertEqual(result['eligible_unique_images'],0)
            self.assertEqual(result['recognition_memory_stores'][0]['statuses'],{'PSEUDO_LABEL':1})
            self.assertEqual(p.read_bytes(),before)

    def test_explicit_reports_are_unique_and_do_not_start_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'input';root.mkdir();parent=Path(tmp)/'output'
            a=write_report(root,parent);b=write_report(root,parent)
            self.assertNotEqual(a['report'],b['report'])
            self.assertTrue(Path(a['report']).is_file())
            self.assertEqual(a['api_calls'],0);self.assertFalse(a['weights_modified'])


if __name__=='__main__':unittest.main()
