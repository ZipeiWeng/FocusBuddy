"""Shared opt-in candidate configuration controls for the two Camera launchers."""
import json


def add_candidate_options(parser):
    parser.add_argument('--verification-candidate-freeze',default=None,
                        help='Verify an existing candidate snapshot before capture or API setup')
    parser.add_argument('--test-environment-id',default=None,
                        help='Real physical environment from the frozen selection plan')
    parser.add_argument('--export-candidate-config',default=None,
                        help='Write resolved configuration and exit without capture/model/API')
    parser.add_argument('--selection-plan',default=None,
                        help='Explicit JSON sampling plan used only with configuration export')


def handle_candidate_options(options,args):
    """No signature/export flags means no new artifact/memory/model file IO."""
    snapshot=getattr(options,'verification_candidate_freeze',None)
    environment=getattr(options,'test_environment_id',None)
    destination=getattr(options,'export_candidate_config',None)
    plan=getattr(options,'selection_plan',None)
    if not any((snapshot,environment,destination,plan)):
        return {'binding':None,'export':None}
    if destination and snapshot:
        raise ValueError('Export configuration first, then freeze and verify it in a separate command')
    if bool(destination)!=bool(plan):
        raise ValueError('--export-candidate-config and --selection-plan must be used together')
    if environment and not (snapshot or destination):
        raise ValueError('--test-environment-id requires candidate verification or configuration export')
    args.verification_candidate_freeze=snapshot
    args.test_environment_id=environment
    from data_collection.Camera.candidate_runtime_binding import resolved_runtime_configuration,verify_runtime_binding
    if destination:
        from data_collection.Camera.ai_pose_paths import local_path
        from data_collection.Camera.recognition_improvement_protocol import canonical_candidate_sha256
        source=local_path(plan)
        if source.stat().st_size>1024*1024:
            raise ValueError('Sampling plan exceeds its bound')
        selection=json.loads(source.read_text(encoding='utf-8-sig'))
        configuration=resolved_runtime_configuration(args,selection)
        target=local_path(destination)
        # The sampling plan may also be the caller's source document; never
        # truncate any existing file while exporting the resolved configuration.
        encoded=json.dumps(configuration,ensure_ascii=False,indent=2,allow_nan=False)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf-8') as stream:stream.write(encoded+'\n')
        return {'binding':None,'export':{'prepared_only':True,'configuration_export':str(target),
            'configuration_sha256':canonical_candidate_sha256(configuration),
            'camera_opened':False,'api_calls':0,'models_loaded':False}}
    return {'binding':verify_runtime_binding(args),'export':None}
