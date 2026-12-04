#!/usr/bin/env python3
"""Check the shipped source against the documented reference export (no robot needed)."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root, manifest):
    failures = []
    for name, item in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            failures.append(f'{name}: invalid manifest path')
            continue
        path = root / relative
        if path.is_symlink() or not path.is_file():
            failures.append(f'{name}: missing file or symlink')
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item['shipped_sha256']:
            failures.append(f'{name}: shipped hash mismatch; review the change before updating provenance')
        if item.get('reference_sha256') != item['shipped_sha256'] and not item.get('adaptation'):
            failures.append(f'{name}: difference from reference has no explanation')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'tools/reference_manifest.json')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    failures = check(ROOT, manifest)
    for failure in failures:
        print('[FAIL]', failure)
    if failures:
        return 1
    exact = sum(v.get('reference_sha256') == v['shipped_sha256'] for v in manifest['files'].values())
    print(f'[PASS] Reference export: {len(manifest["files"])} files verified; {exact} byte-identical to reference snapshot.')
    print('[NOT CHECKED] Robot motion, bus reliability and model success rate.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
