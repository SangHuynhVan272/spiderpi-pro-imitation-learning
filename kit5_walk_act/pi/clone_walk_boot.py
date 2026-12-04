"""Temporary controller handoff for clone sessions; never installs boot services."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
PAUSE = Path('/dev/shm/kit5_clone_walk_session_pause.json')
REST_STATE = Path('/dev/shm/kit5_robot_rest.json')
PADS = ('kit5-walk-pad.service', 'kit5-pad.service')


def state(unit):
    result = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'UnitFileState'],
                            capture_output=True, text=True, check=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('status', 'pause', 'resume'))
    args = parser.parse_args()
    if HERE.name != 'kit5walk_clone':
        raise SystemExit('Use this helper only in the private kit5walk_clone runtime.')
    if args.command == 'status':
        result = {unit: state(unit) for unit in PADS}
        pattern = '^' + re.escape(str(HERE / '.venv/bin/python')) + ' kit5_walk_pad_service[.]py'
        active = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True)
        result['clone_pad_pids'] = active.stdout.split()
        print(json.dumps(result, indent=2))
    elif args.command == 'pause':
        if PAUSE.exists():
            print('Clone handoff already recorded.'); return
        running = [unit for unit in PADS if state(unit).get('ActiveState') == 'active']
        PAUSE.write_text(json.dumps(running))
        for unit in running:
            subprocess.run(['sudo', '-n', 'systemctl', 'stop', unit], check=True)
        print('Boot pad temporarily paused for clone session:', running)
    else:
        if REST_STATE.exists():
            raise SystemExit('Robot is resting; wake it explicitly before resuming a controller.')
        pattern = '^' + re.escape(str(HERE / '.venv/bin/python')) + ' .*'
        owners = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True)
        if any(int(pid) != os.getpid() for pid in owners.stdout.split()):
            raise SystemExit('Clone process still running; leave the boot pad paused.')
        running = json.loads(PAUSE.read_text()) if PAUSE.exists() else []
        if any(unit not in PADS for unit in running):
            raise SystemExit('Invalid clone handoff marker.')
        for unit in running:
            subprocess.run(['sudo', '-n', 'systemctl', 'start', unit], check=True)
        PAUSE.unlink(missing_ok=True)
        print('Boot pad resumed after clone session:', running)


if __name__ == '__main__':
    main()
