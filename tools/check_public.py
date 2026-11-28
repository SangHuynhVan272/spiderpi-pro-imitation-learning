#!/usr/bin/env python3
"""Audit distributable files before sharing: machine paths, addresses, secrets, internal names and runtime assets.

    python tools/check_public.py [--deny-file FILE]

Runtime folders that .gitignore excludes (data/, outputs/, logs/, evidence/, calibration/, config.env, venvs) are
listed but not scanned. --deny-file adds words that must not appear (one per line, e.g. your lab's host and account
names); keep that file outside the checkout so the list itself is never shared.
"""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
IGNORE_DIRS = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache', 'build', 'dist', '.cache'}
# Created by running the scripts; .gitignore keeps them out of any shared copy.
RUNTIME_DIRS = {'data', 'outputs', 'logs', 'evidence', 'calibration'}
RUNTIME_FILES = {'config.env'}
ASSETS = {'.pdf', '.pptx', '.docx', '.zip', '.tar', '.gz', '.mp4', '.avi', '.mov', '.parquet', '.safetensors',
          '.pt', '.pth', '.ckpt', '.pem', '.key', '.jpg', '.jpeg', '.png'}
PRIVATE_FILES = {'task_home.json', 'carry_home.json', 'temporary_home.json', 'connection.json',
                 'recording_state.json', 'id_rsa', 'id_ed25519', '.env'}
# /home/pi is the vendor image's default user; /home/train_user is the documented placeholder.
PRIVATE_ROOT = re.compile(r'/(?:home|media|mnt|Users)/(?!pi/|pi\b|train_user/|train_user\b)[A-Za-z0-9_.-]+')
IPV4 = re.compile(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])')
# 10.42.1.1: the PC cable profile's address in the setup instructions; 192.168.149.1: the Pi's address on its own
# vendor hotspot. Both are the same on every kit; not lab addresses.
ALLOWED_IPS = {'127.0.0.1', '0.0.0.0', '10.42.1.1', '192.168.149.1'}
MAC = re.compile(r'(?<![\w:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![\w:])')
# Internal iteration names (a _v<N> suffix, 'carry v<N>', layout codes V2xx): public names carry no version numbers.
INTERNAL_VERSION = re.compile(r'(?<![A-Za-z0-9])(?:[A-Za-z0-9]+_v\d+[a-z]?|[Cc]arry v\d+|V2\d\d)(?![A-Za-z0-9])')
SECRET = re.compile(r'(?:hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|'
                    r'-----BEGIN [A-Z ]*PRIVATE KEY-----)')


def runtime(relative):
    parts = relative.parts
    return relative.name in RUNTIME_FILES or any(p in RUNTIME_DIRS for p in parts[:-1])


def files():
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if any(p in IGNORE_DIRS or p.endswith('.egg-info') for p in relative.parts):
            continue
        if path.is_file() or path.is_symlink():
            yield path, relative


def scan(deny=()):
    failures, skipped, count = [], [], 0
    deny_re = re.compile('|'.join(rf'(?<![A-Za-z0-9_]){re.escape(w)}(?![A-Za-z0-9_])' for w in deny)) if deny else None
    for path, relative in files():
        if runtime(relative):
            skipped.append(str(relative)); continue
        count += 1
        name = str(relative)
        if path.name in PRIVATE_FILES:
            failures.append(name + ': local measured setup/runtime artifact')
        if path.is_symlink():
            failures.append(name + ': symlink'); continue
        if path.suffix.lower() in ASSETS or path.stat().st_size > 2_000_000:
            failures.append(name + ': generated/large/binary asset requires review'); continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            failures.append(name + ': unreviewed binary file'); continue
        for number, line in enumerate(text.splitlines(), 1):
            where = f'{name}:{number}'
            if PRIVATE_ROOT.search(line): failures.append(where + ': machine-specific absolute path')
            for ip in IPV4.findall(line):
                if ip not in ALLOWED_IPS and all(int(p) < 256 for p in ip.split('.')):
                    failures.append(f'{where}: IP address {ip}')
            if MAC.search(line): failures.append(where + ': MAC address')
            if SECRET.search(line): failures.append(where + ': token or private key')
            if INTERNAL_VERSION.search(line): failures.append(where + ': internal version name')
            if deny_re and deny_re.search(line): failures.append(where + ': word from the deny file')
    return failures, skipped, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--deny-file', type=Path, help='extra words that must not appear, one per line')
    args = parser.parse_args(argv)
    deny = []
    if args.deny_file:
        deny = [w.strip() for w in args.deny_file.read_text().splitlines() if w.strip() and not w.startswith('#')]
    failures, skipped, count = scan(deny)
    if skipped:
        print(f'Not scanned (runtime files excluded by .gitignore): {len(skipped)}')
    if failures:
        print('\n'.join(failures), file=sys.stderr)
        return 1
    extra = f' ({len(deny)} deny-file words checked)' if deny else ''
    print(f'Public source audit passed: {count} files; no machine paths, addresses, secrets or bundled assets{extra}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
