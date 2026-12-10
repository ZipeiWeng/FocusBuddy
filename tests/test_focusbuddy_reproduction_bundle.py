"""Source ZIP policy tests; all private files/credentials below are fabricated."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from scripts import build_focusbuddy_reproduction_bundle as bundle


class ReproductionBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def put(self,name,data):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data if isinstance(data,bytes)else data.encode('utf-8'));return path

    def basic(self):
        self.put('README.md','# Synthetic fixture\n');self.put('.gitignore','data/\n')
        self.put('scripts/run_camera_ai_value_synthetic_demo.py','print("SYNTHETIC ONLY")\n')
        self.put('data_collection/Camera/logger.py','VALUE = 1\n');self.put('data_fusion/fuse.py','VALUE = 2\n')
        self.put('tests/test_example.py','assert 1 == 1\n');self.put('docs/guide.md','# Instructions\n')

    def test_only_allowlisted_source_is_packaged_and_every_extracted_file_matches_sha(self):
        self.basic()
        for name in('data/private.csv','data/secret.py','data_collection/Camera/models/weights.pt',
                'data_collection/Camera/models/private.md','data_collection/Camera/private/sensor.txt',
                'data_collection/Phone/docs/shortcut.json','data_collection/Camera/key.env','data_collection/Camera/api_key.txt',
                'docs/private.png','docs/course.pdf','docs/history.csv','scripts/.env','tmp/old.py'):
            self.put(name,'FABRICATED_PRIVATE_CONTENT')
        self.put('data_collection/PC/browser/extension/manifest.json',json.dumps({'name':'FocusBuddy Test','manifest_version':3,'version':'1.0'}))
        self.put('data_collection/Camera/voice_profile.json',json.dumps({'selected_profile':'c-bright'}))
        self.put('data_collection/PC/pc_logger_config.json',json.dumps({'window_title':{'enabled':True,'default':False,'processes':{'code.exe':True}}}))
        result=bundle.build_bundle(self.root);self.assertEqual(result['status'],'LOCAL_REVIEW_REQUIRED')
        directory=Path(result['directory']);manifest=json.loads(Path(result['manifest']).read_text(encoding='utf-8'))
        names={item['path']for item in manifest['files']}
        self.assertIn('data_collection/Camera/logger.py',names);self.assertIn('scripts/run_camera_ai_value_synthetic_demo.py',names)
        self.assertIn('data_collection/PC/browser/extension/manifest.json',names)
        self.assertIn('data_collection/Camera/voice_profile.json',names);self.assertIn('data_collection/PC/pc_logger_config.json',names)
        self.assertTrue(all(not name.startswith('data/')for name in names))
        self.assertFalse(manifest['scan_is_complete_privacy_review']);self.assertFalse(manifest['uploaded'])
        extracted=directory/'verified_extraction';checked=bundle.verify_bundle(directory,extract_to=extracted)
        self.assertTrue(checked['extracted']);self.assertEqual(checked['files_verified'],len(manifest['files']))
        for item in manifest['files']:
            self.assertEqual(hashlib.sha256((extracted/item['path']).read_bytes()).hexdigest(),item['sha256'])
        self.assertIn('LOCAL_REVIEW_REQUIRED',(directory/'LOCAL_REVIEW_REQUIRED.md').read_text())

    def test_literal_credentials_stop_archive_and_reports_never_include_the_value(self):
        for kind in('token','url'):
            with self.subTest(kind=kind):
                root=self.root/kind;root.mkdir();self.put(kind+'/README.md','# Test\n')
                value=('sk-'+('x'*40))if kind=='token'else'private-value-that-must-not-be-displayed'
                source="TOKEN = '"+value+"'\n"if kind=='token'else"URL = 'http://localhost/path?key="+value+"'\n"
                self.put(kind+'/scripts/unsafe.py',source);output=StringIO()
                with redirect_stdout(output):result=bundle.build_bundle(root)
                self.assertEqual(result['status'],'STOPPED_SOURCE_SCAN')
                report=(Path(result['directory'])/'build_report.json').read_text()
                self.assertNotIn(value,report+output.getvalue()+json.dumps(result))
                self.assertEqual(list(Path(result['directory']).glob('*.zip')),[])
                self.assertEqual(result['findings'][0]['path'],'scripts/unsafe.py')

    def test_only_explicitly_labelled_fake_test_token_exception_is_allowed(self):
        self.basic();fake='sk-test-'+('q'*35)
        self.put('tests/test_token_fixture.py',"TOKEN = '"+fake+"' # BUNDLE_SYNTHETIC_FIXTURE\n")
        self.assertEqual(bundle.build_bundle(self.root)['status'],'LOCAL_REVIEW_REQUIRED')
        self.put('tests/test_token_fixture.py',"TOKEN = '"+fake+"'\n")
        self.assertEqual(bundle.build_bundle(self.root)['status'],'STOPPED_SOURCE_SCAN')

    def test_audited_legacy_fixture_exception_is_bound_to_exact_path_line_and_hash(self):
        self.basic();fake='sk-test-'+('y'*35);line="TOKEN = '"+fake+"'"
        self.put('tests/legacy.py',line+'\n')
        approved={'tests/legacy.py':{1:hashlib.sha256(line.encode()).hexdigest()}}
        with patch.object(bundle,'AUDITED_SYNTHETIC_LINES',approved):
            self.assertEqual(bundle.build_bundle(self.root)['status'],'LOCAL_REVIEW_REQUIRED')
            self.put('tests/legacy.py',line+' # changed\n')
            self.assertEqual(bundle.build_bundle(self.root)['status'],'STOPPED_SOURCE_SCAN')

    def test_url_placeholders_are_not_treated_as_actual_authentication_values(self):
        self.basic();self.put('docs/url.md','http://localhost/health?key=YOUR_ACCESS_KEY\nhttp://localhost/state?key={key}\n')
        self.assertEqual(bundle.build_bundle(self.root)['status'],'LOCAL_REVIEW_REQUIRED')

    def test_source_size_and_uncontrolled_json_configuration_fail_closed(self):
        self.basic();large=self.put('scripts/large.py',b'a'*(bundle.MAX_FILE_BYTES+1))
        result=bundle.build_bundle(self.root);self.assertEqual(result['status'],'STOPPED_SOURCE_SCAN')
        self.assertEqual(result['findings'][0]['reason'],'source_file_exceeds_2MiB');large.unlink()
        self.put('data_collection/PC/browser/extension/manifest.json',json.dumps({'name':'FocusBuddy Test','manifest_version':3,'secret':'not static'}))
        self.assertEqual(bundle.build_bundle(self.root)['status'],'STOPPED_SOURCE_SCAN')

    def test_linklike_source_and_workspace_escape_are_rejected(self):
        self.basic();original=bundle._linklike
        with patch.object(bundle,'_linklike',side_effect=lambda path:path.name=='logger.py'or original(path)):
            result=bundle.build_bundle(self.root)
        self.assertEqual(result['status'],'STOPPED_SOURCE_POLICY')
        self.assertEqual(result['reason'],'source_symlink_or_junction_not_allowed')
        outside=self.root.parent/'outside_source.py'
        with self.assertRaisesRegex(ValueError,'outside_workspace'):bundle._safe(outside,self.root)

    def test_observed_parallel_change_retries_and_packages_only_the_new_complete_snapshot(self):
        self.basic();target=self.root/'data_collection/Camera/logger.py';original=bundle._validate_snapshot;calls=[0]
        def changing(root,snapshot):
            calls[0]+=1
            if calls[0]==1:target.write_bytes(b'VALUE = 99\n')
            return original(root,snapshot)
        with patch.object(bundle,'_validate_snapshot',side_effect=changing),redirect_stdout(StringIO()):result=bundle.build_bundle(self.root)
        self.assertEqual(result['attempt'],2)
        with zipfile.ZipFile(result['archive'])as zipped:self.assertEqual(zipped.read('data_collection/Camera/logger.py'),b'VALUE = 99\n')

    def test_continuously_changing_sources_never_publish_an_archive(self):
        self.basic()
        with patch.object(bundle,'_validate_snapshot',side_effect=bundle.SourceChanged(['scripts/example.py'])),redirect_stdout(StringIO()):
            result=bundle.build_bundle(self.root,max_attempts=2)
        self.assertEqual(result['status'],'STOPPED_SOURCE_CHANGED')
        self.assertEqual(len(result['attempts']),2);self.assertEqual(list(Path(result['directory']).glob('*.zip')),[])

    def test_archive_tampering_is_detected_and_no_existing_extraction_is_overwritten(self):
        self.basic();result=bundle.build_bundle(self.root);directory=Path(result['directory'])
        existing=directory/'exists';existing.mkdir()
        with self.assertRaises(FileExistsError):bundle.verify_bundle(directory,extract_to=existing)
        path=Path(result['archive']);path.write_bytes(path.read_bytes()+b'TAMPER')
        with self.assertRaisesRegex(ValueError,'Archive SHA mismatch'):bundle.verify_bundle(directory)


if __name__=='__main__':unittest.main()
