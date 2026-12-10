"""Artifact/score binding contracts using synthetic candidate data only."""
from copy import deepcopy
import unittest
from scripts.assess_camera_improvement import assess_with_artifact_verification
from tests.test_recognition_improvement_protocol import example,confirmed_protocol


class AssessmentArtifactTests(unittest.TestCase):
    def test_real_file_verification_is_required_even_when_synthetic_scores_pass(self):
        protocol=confirmed_protocol();summary,registry=example(protocol)
        def missing(snapshot,**kwargs):
            raise ValueError('file changed or missing')
        result=assess_with_artifact_verification(summary,registry,protocol,verifier=missing)
        self.assertFalse(result['achieved'])
        self.assertFalse(result['candidate_artifacts_verified'])
        self.assertIn('CANDIDATE_ARTIFACT_VERIFICATION_FAILED',result['reasons'])

    def test_checked_files_do_not_override_wrong_output_identity(self):
        protocol=confirmed_protocol();summary,registry=example(protocol)
        calls=[]
        def verified(snapshot,**kwargs):
            calls.append((deepcopy(snapshot),kwargs))
            return snapshot
        result=assess_with_artifact_verification(summary,registry,protocol,verifier=verified)
        self.assertTrue(result['achieved'])
        self.assertTrue(result['candidate_artifacts_verified'])
        self.assertEqual(calls[0][1]['expected_protocol_sha256'],registry['protocol_sha256'])
        summary['comparison_provenance']['candidate_freeze_sha256']='f'*64
        result=assess_with_artifact_verification(summary,registry,protocol,verifier=verified)
        self.assertFalse(result['achieved'])


if __name__=='__main__':unittest.main()
