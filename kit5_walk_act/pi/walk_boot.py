#!/usr/bin/env python3
"""Pi-side switch between the boot pads (run from ~/kit5walk; systemctl calls use sudo).

  walk_boot.py status                 which boot pad is enabled / running
  walk_boot.py install --args "..."   write /etc/systemd/system/kit5-walk-pad.service, disable kit5-pad.service
                                      (unit file kept), enable + start the walk boot pad
  walk_boot.py arm                    back to the arm task's kit5-pad.service (walk unit disabled, kept)
  walk_boot.py pause | resume         stop whichever boot pad runs for a walk session, start it again afterwards
The legs never re-stand on these switches: both pads share the once-per-boot flag /dev/shm/kit5_pad_stood.
"""
import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WALK, ARM = 'kit5-walk-pad.service', 'kit5-pad.service'
UNIT = Path('/etc/systemd/system') / WALK
PAUSE = Path('/dev/shm/kit5_walk_session_pause.json')
HOST_PATTERN = '[l]erobot_robot_spiderpi.host|[p]ad_kit5.py|[p]ad_walk.py|[s]etup_home.py'


def systemctl(*args, check=True):
    return subprocess.run(['sudo', 'systemctl', *args], check=check)


def state(name):
    out = subprocess.run(['systemctl', 'show', name, '-p', 'ActiveState', '-p', 'UnitFileState'],
                         capture_output=True, text=True).stdout
    return dict(line.split('=', 1) for line in out.split() if '=' in line)


def switch(stop, start):
    """Disable + stop one boot pad (unit file kept), check it is really down, then enable + start the other: the two
    never run or start at boot together."""
    systemctl('disable', '--now', stop, check=False)
    left = state(stop)
    if left.get('ActiveState') == 'active' or left.get('UnitFileState') == 'enabled':
        raise SystemExit(f'{stop} is still {left}; not starting {start} next to it')
    systemctl('enable', start)
    systemctl('restart', start)  # also picks up a re-rendered unit (new step sizes) when it was already running


def host_running():
    return subprocess.run(['pgrep', '-f', HOST_PATTERN], capture_output=True).returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('status', 'install', 'arm', 'pause', 'resume'))
    p.add_argument('--args', default='', help='install: arguments for kit5_walk_pad_service.py')
    a = p.parse_args()
    if a.command == 'status':
        print(json.dumps({WALK: state(WALK), ARM: state(ARM), 'session_pause': json.loads(PAUSE.read_text())
                          if PAUSE.exists() else None}, indent=2))
        return
    if a.command in ('install', 'arm') and host_running():
        raise SystemExit('A PC session (host / HOME setup) is running; stop it first.')
    if a.command == 'install':
        text = (HERE / WALK).read_text().replace('@ARGS@', a.args)
        tmp = HERE / (WALK + '.rendered')
        tmp.write_text(text)
        subprocess.run(['sudo', 'cp', str(tmp), str(UNIT)], check=True)
        systemctl('daemon-reload')
        switch(stop=ARM, start=WALK)
        if '--carry' in a.args.split():
            print('Boot pad: KIT5 CARRY (boots in XYZ, 2 beeps; START -> HOME keeping the gripper -> WALK, 1 beep; '
                  'R1 in WALK opens the gripper). Back: 02_boot_pad.sh --arm')
        else:
            print('Boot pad: KIT5 WALK (MODE: walk 1 / XYZ 2 / legs 3 / joints 4). Back: 02_boot_pad.sh --arm')
    elif a.command == 'arm':
        switch(stop=WALK, start=ARM)
        print('Boot pad: arm task kit5-pad.service (MODE: XYZ 1 / legs 2 / joints 3)')
    elif a.command == 'pause':
        if PAUSE.exists():
            print('Boot pad already paused for a walk session'); return
        running = [name for name in (WALK, ARM) if state(name).get('ActiveState') == 'active']
        PAUSE.write_text(json.dumps(running))
        for name in running:
            systemctl('stop', name)
        print('Boot pad paused for the walk session:', running or 'none was running')
    else:  # resume
        if host_running():
            raise SystemExit('Walk host still running: boot pad stays paused.')
        running = json.loads(PAUSE.read_text()) if PAUSE.exists() else []
        for name in running:
            systemctl('start', name)
        PAUSE.unlink(missing_ok=True)
        print('Boot pad resumed:', running or 'nothing to resume')


if __name__ == '__main__':
    main()
