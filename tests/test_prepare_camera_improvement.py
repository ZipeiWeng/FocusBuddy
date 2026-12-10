"""Offline plan preparation freezes identities, not model accuracy claims."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from scripts.prepare_camera_improvement import prepare
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.recognition_improvement_protocol import canonical_protocol_sha256


class PrepareImprovementTests(unittest.TestCase):
    def test_existing_reviews_are_development_with_unchanged_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);review=root/'review';review.mkdir()
            pixels=np.full((24,32,3),40,np.uint8);ok,encoded=cv2.imencode('.png',pixels);self.assertTrue(ok)
            image=encoded.tobytes();(review/'source.png').write_bytes(image)
            source={'source_id':'F01','session_id':'old_session','frame_id':1,'sample_id':'old_sample',
                'source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),
                'timestamp_utc':'2026-01-01T00:00:00Z','image_path':'source.png','image_sha256':hashlib.sha256(image).hexdigest(),
                'complete':True,'objects':[{'visibility':'visible','class_name':'camera'}]}
            annotation=json.dumps({'schema_version':'independent_object_ground_truth_v1','sources':[source]}).encode()
            (review/'independent_ground_truth.json').write_bytes(annotation)
            model=root/'model.pt';model.write_bytes(b'fake immutable model for no-inference test')
            baseline=freeze_baseline(model,root/'models')
            result=prepare([review,review],output_root=root/'runs',baseline_manifest=baseline['manifest_path'])
            folder=Path(result['directory']);registry=json.loads((folder/'source_registry.json').read_bytes())
            protocol=json.loads((folder/'protocol.json').read_bytes())
            self.assertEqual(result['registered_development_frames'],1)
            self.assertEqual(result['final_test_frames'],0)
            self.assertEqual(registry['sources'][0]['role'],'development')
            self.assertTrue(registry['sources'][0]['development_exposed'])
            self.assertIsNone(registry['sources'][0]['environment_id'])
            self.assertEqual(registry['protocol_sha256'],canonical_protocol_sha256(protocol))
            self.assertEqual((review/'independent_ground_truth.json').read_bytes(),annotation)
            self.assertEqual((review/'source.png').read_bytes(),image)
            self.assertEqual(model.read_bytes(),b'fake immutable model for no-inference test')


if __name__=='__main__':unittest.main()
