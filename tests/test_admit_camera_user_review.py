"""CLI admission integration with synthetic images, no models/devices/API."""
from tempfile import TemporaryDirectory
from pathlib import Path
from copy import deepcopy
import json
import unittest

from scripts.admit_camera_user_review import admit
from data_collection.Camera.camera_ai_value_experiment import ABCStudyRecorder
from data_collection.Camera.camera_learning_admission import AdmissionStore
from data_collection.Camera.verification_independent_review import save_object,mark_complete
from tests.test_camera_ai_value_experiment import fixture,outputs
from tests.test_local_question_learning import frame


class AdmitUserReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.plan,_=fixture(self.root,simulation=False)
        self.pixels,self.meta=frame(1)
        self.store=AdmissionStore(Path(self.plan['arms']['B']['training_root'])/'admissions',
            source_policy='user_only',allow_training_images=True)

    def review(self):
        result=self.store.create_user_review(self.pixels,self.meta,user_initiated=True,environment_id='desk_dev')
        return result['review_directory']

    def record(self,environment='desk_dev',meta=None):
        source=self.meta if meta is None else meta
        with ABCStudyRecorder(self.plan['plan'])as recorder:
            recorder.append_frame(source,outputs(self.plan,source),environment_id=environment,capture_group='group',
                event_id='event',elapsed_seconds=0)

    def multi_review(self):
        directory=Path(self.review());self.record()
        pixels,meta=frame(2);second=self.store.create_user_review(pixels,meta,user_initiated=True,environment_id='desk_dev')
        second_dir=Path(second['review_directory']);path=directory/'independent_ground_truth.json'
        value=json.loads(path.read_bytes());source=deepcopy(json.loads((second_dir/'independent_ground_truth.json').read_bytes())['sources'][0])
        source.update(source_id='F0002',image_path='second.png');(directory/'second.png').write_bytes((second_dir/'original.png').read_bytes())
        value['sources'].append(source);path.write_text(json.dumps(value),encoding='utf-8');self.record(meta=meta)
        for identifier in('F0001','F0002'):
            save_object(directory,identifier,[10,10,45,45],'camera');mark_complete(directory,identifier,confirmed=True)
        return directory

    def test_exact_development_frame_requires_finished_human_boxes(self):
        directory=self.review();self.record()
        with self.assertRaises(ValueError):admit(self.plan['plan'],'B',directory)
        save_object(directory,'F0001',[10,10,45,45],'speaker');mark_complete(directory,'F0001',confirmed=True)
        receipt=admit(self.plan['plan'],'B',directory)
        self.assertEqual(receipt['status'],'ADMITTED_REVIEWED_FRAME');self.assertFalse(receipt['training_started'])
        self.assertEqual(receipt['collection_scope'],self.store.collection_scope)

    def test_cross_arm_missing_source_and_heldout_source_are_rejected(self):
        directory=self.review()
        save_object(directory,'F0001',[10,10,45,45],'speaker');mark_complete(directory,'F0001',confirmed=True)
        with self.assertRaises(ValueError):admit(self.plan['plan'],'C',directory)
        with self.assertRaises(ValueError):admit(self.plan['plan'],'B',directory)
        self.record('desk_new')
        with self.assertRaises(ValueError):admit(self.plan['plan'],'B',directory)
        self.assertEqual(self.store.list_reviewed_frames(),[])

    def test_explicit_camera_crop_admits_visible_target_and_preserves_original_review(self):
        directory = self.review()
        self.record()
        save_object(directory, 'F0001', [20, 20, 40, 40], 'camera')
        save_object(directory, 'F0001', [48, 12, 63, 58], 'monitor', visibility='occluded')
        mark_complete(directory, 'F0001', confirmed=True)
        annotation_path = Path(directory) / 'independent_ground_truth.json'
        original = annotation_path.read_bytes()
        with self.assertRaises(ValueError):
            admit(self.plan['plan'], 'B', directory)
        receipt = admit(self.plan['plan'], 'B', directory, crop_around_class='camera')
        record = self.store.list_reviewed_frames()[0]
        self.assertEqual(receipt['status'], 'ADMITTED_REVIEWED_FRAME')
        self.assertEqual(record['selection']['exclude_unresolved_around_class'], 'camera')
        self.assertEqual([box['class_name'] for box in record['annotations']], ['camera'])
        self.assertEqual(annotation_path.read_bytes(), original)

    def test_native_multi_image_review_admits_every_selected_frame(self):
        directory=self.multi_review();path=directory/'independent_ground_truth.json';before=path.read_bytes()
        result=admit(self.plan['plan'],'B',directory)
        self.assertEqual(result['admitted_frames'],2);self.assertEqual(result['admission_count'],2)
        self.assertEqual(len(self.store.list_reviewed_frames()),2)
        self.assertEqual({item['source_id']for item in result['items']},{'F0001','F0002'})
        self.assertEqual(path.read_bytes(),before);self.assertFalse(result['training_started'])

    def test_multi_image_validates_later_frame_before_admitting_first(self):
        directory=self.multi_review();path=directory/'independent_ground_truth.json';value=json.loads(path.read_bytes())
        value['sources'][1]['complete']=False;path.write_text(json.dumps(value),encoding='utf-8')
        with self.assertRaises(ValueError):admit(self.plan['plan'],'B',directory)
        self.assertEqual(self.store.list_reviewed_frames(),[])
        # An explicit source choice may admit the completed first source only.
        result=admit(self.plan['plan'],'B',directory,source_ids=['F0001'])
        self.assertEqual(result['status'],'ADMITTED_REVIEWED_FRAME')

    def test_explicit_shared_full_human_annotations_get_private_per_arm_provenance(self):
        directory=self.multi_review();before={p:p.read_bytes()for p in directory.iterdir()if p.is_file()}
        with self.assertRaises(ValueError):admit(self.plan['plan'],'both',directory)
        result=admit(self.plan['plan'],'both',directory,shared_human_feedback=True)
        self.assertTrue(result['shared_human_feedback']);self.assertEqual(result['admitted_frames'],2)
        self.assertEqual(result['admission_count'],4)
        cstore=AdmissionStore(Path(self.plan['arms']['C']['training_root'])/'admissions',
            source_policy='ai_and_user',allow_training_images=True)
        b=self.store.list_reviewed_frames();c=cstore.list_reviewed_frames()
        self.assertEqual(len(b),2);self.assertEqual(len(c),2)
        self.assertNotEqual(self.store.collection_scope,cstore.collection_scope)
        self.assertEqual({x['source_identity']['source_frame_sha256']for x in b},
            {x['source_identity']['source_frame_sha256']for x in c})
        for owner,records in(('B',b),('C',c)):
            for record in records:
                self.assertTrue(record['human_bbox_verified']);self.assertIsNone(record['ai_evidence'])
                self.assertEqual(record['annotations'][0]['class_name'],'camera')
                review=Path(record['selection']['review_directory'])
                self.assertTrue(review.is_relative_to(Path(self.plan['arms'][owner]['training_root'])))
                metadata=json.loads((review/'independent_ground_truth.json').read_bytes())
                self.assertTrue(metadata['shared_human_feedback_origin']['explicit_user_shared_training'])
                self.assertEqual(metadata['collection_scope'],record['collection_scope'])
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)

    def test_shared_rejects_heldout_with_or_without_crop_without_admissions(self):
        directory=Path(self.review());self.record('desk_new')
        save_object(directory,'F0001',[10,10,45,45],'camera');mark_complete(directory,'F0001',confirmed=True)
        with self.assertRaises(ValueError):admit(self.plan['plan'],'both',directory,shared_human_feedback=True)
        with self.assertRaises(ValueError):admit(self.plan['plan'],'both',directory,shared_human_feedback=True,crop_around_class='camera')
        self.assertEqual(self.store.list_reviewed_frames(),[])

    def test_shared_camera_crop_reproduces_identical_pixels_labels_and_preserves_audit(self):
        from data_collection.Camera.camera_user_review_learning import _load_user_selection
        directory=Path(self.review());self.record()
        save_object(directory,'F0001',[20,20,40,40],'camera')
        save_object(directory,'F0001',[48,12,63,58],'monitor',visibility='occluded')
        mark_complete(directory,'F0001',confirmed=True)
        before={p:p.read_bytes()for p in directory.iterdir()if p.is_file()}
        with self.assertRaises(ValueError):admit(self.plan['plan'],'both',directory,shared_human_feedback=True)
        result=admit(self.plan['plan'],'both',directory,shared_human_feedback=True,crop_around_class='camera')
        self.assertEqual(result['admission_count'],2)
        stores=[self.store,AdmissionStore(Path(self.plan['arms']['C']['training_root'])/'admissions',
            source_policy='ai_and_user',allow_training_images=True)]
        prepared=[]
        for store in stores:
            record=store.list_reviewed_frames()[0]
            self.assertEqual(record['selection']['exclude_unresolved_around_class'],'camera')
            item,_=_load_user_selection(store,record['selection']);prepared.append(item)
            self.assertTrue(item['training_crop']['applied'])
            self.assertEqual([a['class_name']for a in item['annotations']],['camera'])
            self.assertEqual(item['source']['objects'][1]['visibility'],'occluded')
        for key in('image','training_frame_sha256','training_crop','annotations'):
            self.assertEqual(prepared[0][key],prepared[1][key])
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)


if __name__=='__main__':unittest.main()
