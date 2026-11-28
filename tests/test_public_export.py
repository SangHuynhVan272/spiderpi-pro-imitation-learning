"""The shareable checkout: audit passes, runtime folders stay ignored, scanner catches what it must."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('check_public', ROOT / 'tools/check_public.py')
check_public = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_public)


def test_checkout_passes_the_public_audit():
    failures, _, count = check_public.scan()
    assert not failures, failures
    assert count > 50


def test_runtime_outputs_are_gitignored():
    ignored = (ROOT / '.gitignore').read_text().split()
    for entry in ('data/', 'outputs/', 'logs/', 'evidence/', 'calibration/', 'config.env'):
        assert entry in ignored


def test_scanner_flags_addresses_paths_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(check_public, 'ROOT', tmp_path)
    (tmp_path / 'ok.sh').write_text('PI_HOST="pi@<PI_HOST>"\nSDK=/home/pi/sdk\nTRAIN_DIR=/home/train_user/x\nlocalhost 127.0.0.1\n')
    assert check_public.scan() == ([], [], 1)
    # Built from pieces so this test file itself passes the audit.
    bad = ['PI_HOST=pi@' + '.'.join(['10', '1', '2', '3']), 'MAC=' + ':'.join(['aa'] * 6),
           'P=/' + 'home/someone/x', 'T=hf_' + 'a' * 34, 'labhost', 'NAME=spiderpi_carry' + '_v' + '4']
    (tmp_path / 'bad.sh').write_text('\n'.join(bad) + '\n')
    failures, _, _ = check_public.scan(deny=['labhost'])
    kinds = ' '.join(failures)
    for word in ('IP address', 'MAC address', 'absolute path', 'token', 'deny file', 'internal version'):
        assert word in kinds
    (tmp_path / 'kit5_walk_act' / 'data').mkdir(parents=True)
    (tmp_path / 'kit5_walk_act' / 'data' / 'x.parquet').write_text('runtime')
    assert any('x.parquet' in s for s in check_public.scan(deny=['labhost'])[1])
