"""Synthetic bridge/GUI-helper checks, without GUI, camera, API or training."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from data_collection.Camera.verification_training_from_quick import prepare_training_review
from data_collection.Camera.verification_quick_review import load_review, record_answer, save_frame_review
from data_collection.Camera.verification_box_audit import audit_box_review
from data_collection.Camera.verification_independent_review import AnnotationApp, mark_complete, save_object
from tests.test_live_pipeline_evaluation import prediction
import tests.test_verification_quick_review as fixtures


class TrainingFromQuickTests(unittest.TestCase):
    def fixture(self,root,local=None,*,frames=1):
        return fixtures.QuickReviewTests.make_review(self,root,local,[],frames=frames)[0]

    def finish(self,directory,source='F01',*,missing=None,uncertain=None):
        return save_frame_review(directory,source,missing_classes=missing or [],uncertain_classes=uncertain or [],
                                 confirmed_complete=True,reviewer='human')

    def payload(self,result):
        return json.loads((Path(result['directory'])/'independent_ground_truth.json').read_text(encoding='utf-8'))

    def test_reuses_only_human_categories_with_pending_boxes_and_preserves_old_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root,[prediction('bottle'),prediction('remote control',box=[60,20,90,60])])
            record_answer(quick,'F01_C001','correct')
            record_answer(quick,'F01_C002','wrong',corrected_class='相机');self.finish(quick)
            before={str(path.relative_to(quick)):path.read_bytes() for path in quick.rglob('*') if path.is_file()}
            result=prepare_training_review(quick,output_parent=root/'training');value=self.payload(result)
            self.assertEqual(value['purpose'],'training_box_review')
            self.assertFalse(value['eligible_for_independent_test_evaluation'])
            source=value['sources'][0];self.assertFalse(source['complete'])
            self.assertEqual([obj['class_name'] for obj in source['objects']],['bottle','camera'])
            self.assertTrue(all(obj['bbox_reviewed'] is False and obj['reviewer']=='pending_human_box_review'
                                for obj in source['objects']))
            self.assertEqual(audit_box_review(result['directory'])['summary']['training_export_eligible_frames'],0)
            self.assertEqual({str(path.relative_to(quick)):path.read_bytes() for path in quick.rglob('*') if path.is_file()},before)
            self.assertEqual((Path(result['directory'])/source['image_path']).read_bytes(),
                             (quick/'originals'/'F01.png').read_bytes())
            self.assertFalse(result['training_started']);self.assertEqual(result['new_api_calls'],0)

    def test_wrong_and_uncertain_are_pending_not_assumed_real_occlusion_or_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root,[prediction('cat'),prediction('cup',box=[60,20,90,60])])
            record_answer(quick,'F01_C001','wrong');record_answer(quick,'F01_C002','uncertain');self.finish(quick)
            result=prepare_training_review(quick,output_parent=root/'training');objects=self.payload(result)['sources'][0]['objects']
            self.assertEqual([obj['class_name'] for obj in objects],[None,None])
            self.assertTrue(all(obj['visibility']=='uncertain' and obj['not_physical_occlusion_claim'] for obj in objects))
            self.assertEqual(objects[0]['original_human_judgments'][0]['verdict'],'wrong')
            mark_complete(result['directory'],'F01',confirmed=True,reviewer='new-human')
            self.assertEqual(audit_box_review(result['directory'])['summary']['training_export_eligible_frames'],0)

    def test_no_object_is_preserved_judgment_not_a_verified_training_negative_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root)
            record_answer(quick,'F01_C001','no_object');self.finish(quick)
            result=prepare_training_review(quick,output_parent=root/'training');source=self.payload(result)['sources'][0]
            self.assertEqual(source['objects'],[])
            self.assertEqual(source['quick_no_object_judgments'][0]['verdict'],'no_object')
            self.assertFalse(source['complete']);self.assertEqual(result['original_no_object_judgments'],1)

    def test_no_box_stays_null_and_remains_ineligible_even_after_frame_confirmation(self):
        no_box=prediction('bottle');no_box.pop('bbox_xyxy')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root,[no_box])
            record_answer(quick,'F01_C001','correct');self.finish(quick)
            result=prepare_training_review(quick,output_parent=root/'training');obj=self.payload(result)['sources'][0]['objects'][0]
            self.assertIsNone(obj['bbox_xyxy']);self.assertTrue(obj['unlocalized_pending'])
            self.assertEqual(obj['class_name'],'bottle');self.assertEqual(result['unlocalized_pending'],1)
            mark_complete(result['directory'],'F01',confirmed=True,reviewer='human')
            quality=audit_box_review(result['directory'])
            self.assertEqual(quality['summary']['training_export_eligible_frames'],0)
            self.assertIn('INVALID_BOX',quality['summary']['issue_counts'])
            save_object(result['directory'],'F01',[1,2,30,50],'bottle',object_id=obj['object_id'],reviewer='human')
            mark_complete(result['directory'],'F01',confirmed=True,reviewer='human')
            self.assertEqual(audit_box_review(result['directory'])['summary']['training_export_eligible_frames'],1)

    def test_category_only_missed_and_uncertain_classes_get_no_fabricated_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root)
            record_answer(quick,'F01_C001','correct');self.finish(quick,missing=['扬声器'],uncertain=['床'])
            result=prepare_training_review(quick,output_parent=root/'training');objects=self.payload(result)['sources'][0]['objects']
            pending=[obj for obj in objects if obj['unlocalized_pending']]
            self.assertEqual({obj['suggested_class_name'] for obj in pending},{'bed','speaker'})
            self.assertTrue(all(obj['bbox_xyxy'] is None and obj['class_name'] is None for obj in pending))
            mark_complete(result['directory'],'F01',confirmed=True,reviewer='human')
            self.assertEqual(audit_box_review(result['directory'])['summary']['training_export_eligible_frames'],0)

    def test_incomplete_or_unanswered_sources_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root);output=root/'training'
            with self.assertRaises(ValueError):prepare_training_review(quick,output_parent=output)
            self.assertFalse(output.exists())
            record_answer(quick,'F01_C001','correct')
            with self.assertRaises(ValueError):prepare_training_review(quick,output_parent=output)
            self.assertFalse(output.exists())

    def test_selection_is_explicit_distinct_and_other_incomplete_frames_are_not_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root,frames=2)
            record_answer(quick,'F01_C001','correct');self.finish(quick)
            result=prepare_training_review(quick,['F01'],root/'training')
            self.assertEqual([source['source_id'] for source in self.payload(result)['sources']],['F01'])
            for identifiers in ([],['F01','F01'],['UNKNOWN'],'F01'):
                with self.subTest(identifiers=identifiers),self.assertRaises(ValueError):
                    prepare_training_review(quick,identifiers,root/'training')

    def test_changed_pixels_or_audited_human_answer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root)
            record_answer(quick,'F01_C001','correct');self.finish(quick)
            path=quick/'answers.json';original=path.read_bytes();state=json.loads(original)
            state['answers']['F01_C001']['confirmed_class']='camera'
            path.write_text(json.dumps(state),encoding='utf-8')
            with self.assertRaises(ValueError):prepare_training_review(quick,output_parent=root/'training')
            path.write_bytes(original);(quick/'originals'/'F01.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):prepare_training_review(quick,output_parent=root/'training')
            self.assertFalse((root/'training').exists())

    def test_same_actual_category_and_exact_geometry_dedup_retains_all_human_source_ids(self):
        # Two different proposed classes receive the same corrected human class.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);quick=self.fixture(root,[prediction('phone'),prediction('remote'),prediction('camera',box=[11,20,40,60])])
            record_answer(quick,'F01_C001','wrong',corrected_class='camera')
            record_answer(quick,'F01_C002','wrong',corrected_class='camera')
            record_answer(quick,'F01_C003','correct');self.finish(quick)
            result=prepare_training_review(quick,output_parent=root/'training');objects=self.payload(result)['sources'][0]['objects']
            self.assertEqual(len(objects),2)
            self.assertEqual(objects[0]['source_candidate_ids'],['F01_C001','F01_C002'])
            self.assertEqual(len(objects[0]['original_human_judgments']),2)
            proof=json.loads((Path(result['directory'])/'training_preparation.json').read_text(encoding='utf-8'))
            self.assertEqual(proof['source_snapshots'][0]['objects'],objects)
            self.assertIn('answers_sha256',proof)

    def test_existing_annotation_app_handles_unlocalized_row_without_losing_list_indices(self):
        source={'source_id':'F01','frame_id':1,'complete':False,'objects':[
            {'object_id':'pending_missing','bbox_xyxy':None,'class_name':None,'suggested_class_name':'speaker','visibility':'uncertain'},
            {'object_id':'pending_visible','bbox_xyxy':[1,2,10,12],'class_name':'bottle','visibility':'visible'}]}
        app=AnnotationApp.__new__(AnnotationApp);app.training_review=False;app.value={'sources':[source]};app.index=0;app.directory=Path('.')
        app.source=lambda:deepcopy(source);app.canvas=Mock();app.canvas.winfo_width.return_value=100;app.canvas.winfo_height.return_value=80
        app.listbox=Mock();app.heading=Mock();app.name=Mock();app.visibility=Mock();app.Image=SimpleNamespace(
            fromarray=lambda _:SimpleNamespace(resize=lambda *_:object()),Resampling=SimpleNamespace(LANCZOS=1))
        app.ImageTk=SimpleNamespace(PhotoImage=lambda _:object())
        from unittest.mock import patch
        with patch('data_collection.Camera.verification_independent_review._source_pixels',return_value=np.zeros((40,60,3),np.uint8)):
            app.show()
        self.assertEqual(app.listbox.insert.call_count,2)
        self.assertIn('未定位',app.listbox.insert.call_args_list[0].args[1])
        self.assertEqual(app.canvas.create_rectangle.call_count,1)
        app.listbox.curselection.return_value=(0,);app.select()
        self.assertEqual(app.selection,'pending_missing');self.assertIsNone(app.draft)
        app.listbox.curselection.return_value=(1,);app.select()
        self.assertEqual(app.selection,'pending_visible');self.assertEqual(app.draft,[1.,2.,10.,12.])
        app.training_review=True;app.quality_message=Mock()
        source['objects'][0]['pending_reason']='wrong_category_without_actual_label_pending_review'
        quality={'sources':[{'source_id':'F01','issues':[{'code':'UNRESOLVED_REGION'},{'code':'INVALID_BOX'}]}]}
        with patch('data_collection.Camera.verification_independent_review._source_pixels',return_value=np.zeros((40,60,3),np.uint8)),\
                patch('data_collection.Camera.verification_box_audit.audit_box_review',return_value=quality):
            app.show()
        self.assertIn('原来判错',app.listbox.insert.call_args_list[-2].args[1])
        text=app.quality_message.set.call_args.args[0]
        self.assertIn('待判断/不确定区域 1',text);self.assertIn('无效/未定位框 1',text)
        self.assertIn('类别正确≠框已确认',text);self.assertIn('真实看不清请保留不确定',text)


if __name__=='__main__':unittest.main()
