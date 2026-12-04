import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_export', ROOT / 'tools/check_reference.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_reference_check_detects_drift_and_undocumented_changes(tmp_path):
    file = tmp_path / 'host.py'
    file.write_text('reference host\n')
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = {'files': {'host.py': {'reference_sha256': digest, 'shipped_sha256': digest}}}
    assert checker.check(tmp_path, manifest) == []
    file.write_text('changed host\n')
    assert 'hash mismatch' in checker.check(tmp_path, manifest)[0]
    manifest['files']['host.py']['shipped_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    assert 'no explanation' in checker.check(tmp_path, manifest)[0]
    manifest['files']['host.py']['adaptation'] = 'Reviewed portable configuration change.'
    assert checker.check(tmp_path, manifest) == []


def test_reference_check_rejects_paths_outside_export(tmp_path):
    assert 'invalid manifest path' in checker.check(tmp_path, {'files': {'../host.py': {}}})[0]


def test_export_preserves_original_control_and_recording_core():
    manifest = json.loads((ROOT / 'tools/reference_manifest.json').read_text())
    core = [name for name in manifest['files'] if name.startswith('plugins/')]
    core += ['kit5_walk_act/pi/pad_walk.py', 'kit5_walk_act/tools/relabel_carry.py',
             'kit5_walk_act/tools/mask_gait_state.py', 'kit5_walk_act/tools/carry_guard.py']
    assert core
    for name in core:
        item = manifest['files'][name]
        assert item['reference_sha256'] == item['shipped_sha256'], name
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == item['reference_sha256'], name
