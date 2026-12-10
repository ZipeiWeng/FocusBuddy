"""Local evidence rendering uses synthetic images, never camera/network I/O."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera import ai_pose_visualization as VIS


class RecordingCV:
    def __init__(self):
        self.circles, self.lines = [], []

    def __getattr__(self, name):
        return getattr(cv2, name)

    def circle(self, image, xy, radius, colour, thickness, *args):
        self.circles.append((xy, radius, colour, thickness))
        return cv2.circle(image, xy, radius, colour, thickness, *args)

    def line(self, image, first, second, colour, thickness, *args):
        self.lines.append((first, second, colour, thickness))
        return cv2.line(image, first, second, colour, thickness, *args)


def model_point(identifier, x=.25, y=.5, reliable=True):
    return {'pose_index':0, 'landmark_id':identifier, 'x':x, 'y':y, 'z':-.1,
            'visibility':.95, 'presence':.95, 'reliable':reliable,
            'analysis_x':x if reliable else None, 'analysis_y':y if reliable else None,
            'reliability_status':'RELIABLE' if reliable else 'UNKNOWN'}


class VisualizationTests(unittest.TestCase):
    def fixture(self, directory):
        pixels=np.zeros((240,320,3),np.uint8)
        pixels[:,:,0]=np.arange(320,dtype=np.uint16).astype(np.uint8)[None,:]
        pixels[:,:,1]=np.arange(240,dtype=np.uint8)[:,None]
        ok, data=cv2.imencode('.png',pixels)
        self.assertTrue(ok)
        path=Path(directory)/'synthetic_original.png'
        path.write_bytes(data.tobytes())
        raw={'status':'OK','landmarks':[model_point(11,.3,.2),model_point(13,.3,.45),
                                       model_point(15,.4,.7),model_point(0,.6,.2)]}
        filtered=deepcopy(raw)
        filtered['landmarks'][2].update(reliable=False,analysis_x=None,analysis_y=None,reliability_status='UNKNOWN')
        branch={'raw':raw,'filtered':filtered}
        sample={'sample_id':'synthetic_1','session_id':'test','frame_id':2,
                'timestamp_utc':'2099-01-01T12:00:00Z','width':320,'height':240,
                'image_path':str(path),'image_sha256':hashlib.sha256(data.tobytes()).hexdigest(),
                'pair_frame':{'branches':{'full':deepcopy(branch),'heavy':deepcopy(branch)}}}
        annotation={'sample_id':'synthetic_1','status':'ok','model':'synthetic_vision',
                    'joints':[{'landmark_id':15,'visibility':'visible','x_px':128,'y_px':168,
                               'confidence':.95,'reason':'visible in synthetic test'}]}
        return sample, annotation, pixels

    def test_original_tile_and_all_input_objects_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            sample, annotation, pixels=self.fixture(directory)
            before_sample,before_annotation=deepcopy(sample),deepcopy(annotation)
            source_bytes=Path(sample['image_path']).read_bytes()
            result=VIS.render_annotation_comparison(sample,annotation,panel_width=320)
            y=VIS.HEADER_HEIGHT+VIS.PANEL_HEADER_HEIGHT
            np.testing.assert_array_equal(result[y:y+240,:320],pixels)
            self.assertEqual(result.shape[1],640)
            self.assertEqual(Path(sample['image_path']).read_bytes(),source_bytes)
            self.assertEqual(sample,before_sample)
            self.assertEqual(annotation,before_annotation)

    def test_ai_uncertain_occluded_low_confidence_and_duplicate_joints_are_not_plotted(self):
        pixels=np.zeros((240,320,3),np.uint8)
        point=lambda i,state,confidence=.99:{'landmark_id':i,'visibility':state,'x_px':80,'y_px':120,'confidence':confidence}
        annotation={'status':'ok','joints':[point(15,'visible'),point(13,'uncertain'),
            point(14,'occluded'),point(12,'visible',.4),point(16,'visible'),point(16,'visible'),point(0,'visible')]}
        recording=RecordingCV()
        _,status,notes=VIS._draw_ai(pixels,annotation,recording,min_ai_confidence=.7)
        self.assertEqual(len(recording.circles),1)
        self.assertEqual(recording.circles[0][0],(80,120))
        self.assertEqual(recording.lines,[])
        self.assertIn('1/6',status)
        self.assertIn('L elbow=uncertain',notes)
        self.assertIn('R elbow=occluded',notes)
        self.assertIn('R shoulder=low confidence',notes)

    def test_ai_error_never_uses_even_plausible_returned_coordinates(self):
        recording=RecordingCV()
        VIS._draw_ai(np.zeros((240,320,3),np.uint8),{'status':'error','joints':[
            {'landmark_id':15,'visibility':'visible','confidence':1.,'x_px':80,'y_px':120}]},
            recording,min_ai_confidence=.7)
        self.assertEqual(recording.circles,[])

    def test_anatomically_ambiguous_ai_does_not_draw_visible_coordinates(self):
        flags=({'anatomical_sides_unambiguous':False},{'left_right_uncertain':True},
               {'anatomical_sides_uncertain':True})
        for flag in flags:
            with self.subTest(flag=flag):
                recording=RecordingCV()
                _,status,notes=VIS._draw_ai(np.zeros((240,320,3),np.uint8),{
                    'status':'ok',**flag,'joints':[{'landmark_id':15,'visibility':'visible',
                    'confidence':1.,'x_px':80,'y_px':120}]},recording,min_ai_confidence=.7)
                self.assertEqual(recording.circles,[])
                self.assertEqual(recording.lines,[])
                self.assertIn('0/6',status)
                self.assertIn('L wrist=anatomical sides uncertain',notes)

    def test_model_raw_and_filtered_layers_distinguish_rejected_points_without_fake_acceptance(self):
        raw={'status':'OK','landmarks':[model_point(13,.3,.4),model_point(15,.5,.6),model_point(0)]}
        filtered=deepcopy(raw)
        # Explicitly unavailable analysis coordinates may not fall back to raw.
        filtered['landmarks'][1].update(reliable=True,analysis_x=None,analysis_y=None)
        recording=RecordingCV()
        _,status,_=VIS._draw_model(np.zeros((240,320,3),np.uint8),{'raw':raw,'filtered':filtered},recording)
        self.assertIn('raw hypotheses 2/6',status)
        self.assertIn('accepted 1/6',status)
        self.assertEqual(len(recording.lines),1)
        self.assertEqual(recording.lines[0][2],VIS.RAW_COLOUR)
        self.assertEqual(sum(item[2]==VIS.REJECTED_COLOUR for item in recording.circles),1)
        self.assertEqual(sum(item[2]==VIS.LEFT_COLOUR for item in recording.circles),1)

    def test_full_and_heavy_use_the_same_canvas_geometry_and_side_colours(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            result=VIS.render_annotation_comparison(sample,annotation,panel_width=320)
            tile=VIS.PANEL_HEADER_HEIGHT+240+VIS.PANEL_FOOTER_HEIGHT
            y=VIS.HEADER_HEIGHT+tile+VIS.PANEL_HEADER_HEIGHT
            np.testing.assert_array_equal(result[y:y+240,:320],result[y:y+240,320:])

    def test_failed_model_cannot_display_stale_filtered_coordinates(self):
        recording=RecordingCV()
        VIS._draw_model(np.zeros((240,320,3),np.uint8),{
            'raw':{'status':'ERROR','landmarks':[]},
            'filtered':{'status':'OK','landmarks':[model_point(15)]}},recording)
        self.assertEqual(recording.circles,[])
        self.assertEqual(recording.lines,[])

    def test_normalized_border_and_outside_coordinates_are_not_clamped_into_valid_points(self):
        for x,y in ((1,.5),(.5,1),(1.1,.5),(-.01,.5)):
            with self.subTest(x=x,y=y):
                observation={'status':'OK','landmarks':[model_point(15,x,y)]}
                recording=RecordingCV()
                _,status,_=VIS._draw_model(np.zeros((240,320,3),np.uint8),
                    {'raw':observation,'filtered':deepcopy(observation)},recording)
                self.assertEqual(recording.circles,[])
                self.assertEqual(recording.lines,[])
                self.assertIn('raw hypotheses 0/6',status)
                self.assertIn('accepted 0/6',status)

    def test_different_raw_filtered_timestamps_suppress_stale_acceptance(self):
        raw={'status':'OK','timestamp_ms':1,'landmarks':[model_point(15)]}
        filtered={**deepcopy(raw),'timestamp_ms':2}
        recording=RecordingCV()
        _,status,_=VIS._draw_model(np.zeros((240,320,3),np.uint8),
            {'raw':raw,'filtered':filtered},recording)
        self.assertIn('accepted 0/6',status)
        self.assertFalse(any(item[2] in (VIS.LEFT_COLOUR,VIS.RIGHT_COLOUR) for item in recording.circles))

    def test_ineligible_pair_never_draws_stale_model_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            sample['pair_frame']['comparison_eligible']=False
            recording=RecordingCV()
            VIS.render_annotation_comparison(sample,annotation,cv2_module=recording)
            self.assertEqual(len(recording.circles),1)  # Independent AI reference only.
            self.assertEqual(recording.circles[0][2],VIS.AI_COLOUR)
            self.assertEqual(recording.lines,[])

    def test_pair_source_and_annotation_identities_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            mismatches=({'frame_id':999},{'session_id':'other'},{'timestamp_utc':'other'},
                        {'frame_width':640},{'frame_height':480})
            for mismatch in mismatches:
                with self.subTest(mismatch=mismatch):
                    bad=deepcopy(sample)
                    bad['pair_frame'].update(mismatch)
                    with self.assertRaisesRegex(ValueError,'paired model outputs'):
                        VIS.render_annotation_comparison(bad,annotation)
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                VIS.render_annotation_comparison(sample,{**annotation,'image_sha256':'0'*64})

    def test_hash_and_dimension_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            bad=deepcopy(sample)
            bad['image_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                VIS.render_annotation_comparison(bad,annotation)
            bad=deepcopy(sample)
            bad['height']=241
            with self.assertRaisesRegex(ValueError,'dimensions'):
                VIS.render_annotation_comparison(bad,annotation)

    def test_missing_original_makes_explicit_status_card_with_no_coordinate_drawing(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            sample['image_path']=str(Path(directory)/'missing.png')
            recording=RecordingCV()
            rendered=VIS.render_annotation_comparison(sample,annotation,cv2_module=recording)
            self.assertEqual(recording.circles,[])
            self.assertEqual(recording.lines,[])
            self.assertEqual(rendered.shape[1],960)

    def test_wrong_sample_labels_cannot_be_rendered_on_another_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            annotation['sample_id']='different_sample'
            with self.assertRaisesRegex(ValueError,'different sample'):
                VIS.render_annotation_comparison(sample,annotation)

    def test_explicit_local_png_export_is_unique_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            sample,annotation,_=self.fixture(directory)
            source_bytes=Path(sample['image_path']).read_bytes()
            output=Path(directory)/'review'
            first=VIS.write_visualizations(output,[sample],[annotation])
            old_bytes=first[0].read_bytes()
            second=VIS.write_visualizations(output,[sample],[annotation])
            self.assertNotEqual(first[0],second[0])
            self.assertEqual(first[0].read_bytes(),old_bytes)
            self.assertEqual(Path(sample['image_path']).read_bytes(),source_bytes)
            self.assertEqual(len(list(output.glob('*.png'))),2)
            self.assertFalse(list(output.rglob('*.mp4')))
            with self.assertRaisesRegex(ValueError,'Multiple AI annotations'):
                VIS.write_visualizations(output,[sample],[annotation,annotation])

    def test_empty_export_creates_no_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'not_created'
            self.assertEqual(VIS.write_visualizations(output,[],[]),[])
            self.assertFalse(output.exists())

    def test_long_source_and_output_paths_remain_readable_and_preserve_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            base = VIS.local_path(directory)
            tree = base / 'long_path_test'
            # Keep the complete filename over the old Windows MAX_PATH limit.
            logical = Path(directory) / 'long_path_test'
            while len(str(logical)) < 300:
                logical /= 'synthetic_reference_nested_directory_0123456789'
            folder = VIS.local_path(logical)
            try:
                folder.mkdir(parents=True)
                sample, annotation, pixels = self.fixture(folder)
                # Pass ordinary long paths to the API, not pre-normalized ones.
                sample['image_path'] = str(logical / 'synthetic_original.png')
                before = VIS.local_path(sample['image_path']).read_bytes()
                paths = VIS.write_visualizations(logical / 'review', [sample], [annotation], panel_width=320)
                self.assertGreater(len(str(paths[0])), 260)
                self.assertTrue(paths[0].is_file())
                rendered = cv2.imdecode(np.frombuffer(paths[0].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                y = VIS.HEADER_HEIGHT + VIS.PANEL_HEADER_HEIGHT
                np.testing.assert_array_equal(rendered[y:y+240, :320], pixels)
                self.assertEqual(VIS.local_path(sample['image_path']).read_bytes(), before)
            finally:
                # Native long-path cleanup, verified inside this temporary tree.
                target = tree.resolve()
                self.assertTrue(target.is_relative_to(base))
                self.assertNotEqual(target, base)
                if target.exists():
                    shutil.rmtree(target)


if __name__=='__main__': unittest.main()
