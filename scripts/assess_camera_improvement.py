"""Write a new local acceptance report without running a model or changing data."""
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.recognition_improvement_protocol import assess


def assess_with_artifact_verification(summary, registry, protocol, *, verifier=None):
    """Check real frozen files as well as declared scores/identities."""
    result=assess(summary,registry,protocol)
    snapshot=registry.get('candidate_freeze')
    result['candidate_artifacts_verified']=False
    if isinstance(snapshot,dict):
        if verifier is None:
            from scripts.register_camera_final_test import verify_candidate_freeze
            verifier=verify_candidate_freeze
        try:
            verifier(snapshot,expected_protocol_sha256=registry.get('protocol_sha256'))
            result['candidate_artifacts_verified']=True
        except (OSError,ValueError,TypeError):
            result['achieved']=False;result['status']='NOT_MET'
            result['reasons']=sorted(set(result['reasons'])|{'CANDIDATE_ARTIFACT_VERIFICATION_FAILED'})
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',required=True)
    parser.add_argument('--registry',required=True)
    parser.add_argument('--protocol',required=True)
    parser.add_argument('--output-root',required=True)
    args=parser.parse_args(argv)
    def read(path):
        source=local_path(path)
        if source.stat().st_size>32*1024*1024:raise ValueError('Evaluation input exceeds its bound')
        return json.loads(source.read_text(encoding='utf-8'))
    result=assess_with_artifact_verification(read(args.evaluation),read(args.registry),read(args.protocol))
    directory=local_path(args.output_root)/('acceptance_'+uuid4().hex[:12])
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'.gitignore').write_text('*\n',encoding='utf-8')
    with (directory/'acceptance.json').open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'report':str(directory/'acceptance.json'),**result},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
