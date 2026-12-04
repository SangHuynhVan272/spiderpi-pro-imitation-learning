"""Pause/restore the boot pad controller (Hiwonder joystick/spiderpi services or KIT5 kit5-pad.service).

pause/restore/check never change what starts at boot. boot-kit5 / boot-vendor do: they choose whether the robot boots
into Hiwonder's programs (factory) or into the KIT5 pad (legs + arm XYZ, kit5_pad_service.py). wifi.service and
the other hiwonder-toolbox services are never touched.

boot-kit5 is the normal state for the course (vendor services disabled, not removed). The KIT5 boot pad hands the
servo bus to PC-started programs by itself (BusClaim in hardware.py) and takes it back when they exit, so
check/pause leave kit5-pad.service alone: no sudo and no 90 s wait in the PC path. Only active vendor services
(robot booted with --boot-vendor) are stopped by pause.
pause-kitpad/resume-kitpad are separate, explicit HOME-capture operations: temporarily stop only KitPad
before a host handoff, preserve its previous activity, and leave boot enablement/the standing flag unchanged.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

VENDOR = ("joystick.service", "spiderpi.service")
KIT5 = "kit5-pad.service"
SERVICES = (*VENDOR, KIT5)
HERE = Path(__file__).resolve().parent
UNIT = Path("/etc/systemd/system") / KIT5
# tmpfs: a pause lasts one boot (a reboot starts the enabled services again). On disk, a file left from 14/11
# survived the reboot and blocked --boot-kit5 on 15/11.
STATE = Path("/dev/shm/kit5_vendor_service_state.json")
STOOD = Path('/dev/shm/kit5_pad_stood')
PAD_PAUSE = Path('/dev/shm/kit5_home_capture_pad_pause.json')
REST_PAD_PAUSE = Path('/dev/shm/kit5_rest_pad_pause.json')
REST_STATE = Path('/dev/shm/kit5_robot_rest.json')
if HERE.name.endswith('_clone'):
    # Do not consume the original project's handoff markers.
    STATE = Path('/dev/shm/kit5_clone_vendor_service_state.json')
    PAD_PAUSE = Path('/dev/shm/kit5_clone_home_capture_pad_pause.json')
    REST_PAD_PAUSE = Path('/dev/shm/kit5_clone_rest_pad_pause.json')


def status(name):
    result = subprocess.run(["systemctl", "show", name, "--property=ActiveState,LoadState,UnitFileState,MainPID,ExecStart"],
                            check=True, capture_output=True, text=True)
    state = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    pid = state.get('MainPID','0')
    if pid.isdigit() and int(pid)>0:
        try:state['RunningCommand']=(Path('/proc')/pid/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except OSError:state['RunningCommand']='unavailable'
    return state


def change(verb, name):
    if verb == "stop" and name in VENDOR:
        # joystick.py ignores SIGTERM: a plain stop waited the full 90 s systemd timeout before SIGKILL
        # (KIT5 2026-11-15), while the robot stood and the arm stalled in the vendor pose and heated up.
        # The servos keep their last position, so kill at once.
        subprocess.run(["sudo", "systemctl", "kill", "--signal=SIGKILL", name], check=False)
    subprocess.run(["sudo", "systemctl", verb, name], check=True)


def kit5_running():
    """A PC-started KIT5 program (host, standalone XYZ, HOME setup); kit5-pad.service itself is not counted."""
    pattern = "[l]erobot_robot_spiderpi.host|[p]ad_kit5.py|[p]ad_xyz_kit5.py|[s]etup_home.py|[r]est_robot.py"
    return subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", pattern], capture_output=True).returncode == 0


def install_unit(mode_button="auto", legs="stand", cool_arm="hold", thermal_mode="off"):
    """Write kit5-pad.service for this checkout (folder, Python and user of the deployed copy, MODE button)."""
    if mode_button != "auto" and not mode_button.isdigit():
        raise SystemExit("--mode-button must be a button index or auto")
    text = (HERE / KIT5).read_text()
    if legs not in ("stand", "box"):
        raise SystemExit("--legs must be stand or box")
    if cool_arm not in ("hold", "unload"):
        raise SystemExit("--cool-arm must be hold or unload")
    if thermal_mode not in ("off", "monitor", "guard"):
        raise SystemExit("--thermal-mode must be off, monitor or guard")
    text = text.replace("kit5_pad_service.py\n", f"kit5_pad_service.py --mode-button {mode_button} --legs {legs} --cool-arm {cool_arm} --thermal-mode {thermal_mode}\n")
    text = text.replace("/home/pi/kit5/.venv/bin/python", sys.executable).replace("/home/pi/kit5", str(HERE))
    text = text.replace("User=pi", "User=" + os.environ.get("USER", "pi"))
    subprocess.run(["sudo", "tee", str(UNIT)], input=text, text=True, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["sudo", "systemctl", "daemon-reload"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status", "pause", "restore", "check", "boot-kit5", "boot-vendor",
                                         "pause-kitpad", "resume-kitpad"))
    parser.add_argument("--mode-button", default="auto", help="boot-kit5: pad index of the MODE button, or auto")
    parser.add_argument("--legs", default="stand", help="boot-kit5: stand, or box (robot body on a fixed stand)")
    parser.add_argument("--cool-arm", choices=("hold", "unload"), default="hold",
                        help="boot-kit5: same cooling torque setting as the PC host; support the arm for unload")
    parser.add_argument("--thermal-mode", choices=("off", "monitor", "guard"), default="off",
                        help="boot-kit5: off (default), read-only monitor, or legacy guard")
    parser.add_argument('--pause-reason', choices=('home','rest'), default='home')
    args = parser.parse_args()
    if HERE.name.endswith('_clone') and args.mode in ('boot-kit5', 'boot-vendor'):
        raise SystemExit('Clone runtime cannot replace original startup services.')
    if REST_STATE.exists() and args.mode in ('check','resume-kitpad','restore','boot-kit5','boot-vendor'):
        raise SystemExit('Robot is resting; run 00_start_session.sh --wake before starting controllers.')
    states = {name: status(name) for name in SERVICES}
    pause_path = REST_PAD_PAUSE if args.pause_reason=='rest' else PAD_PAUSE
    other_pause = PAD_PAUSE if args.pause_reason=='rest' else REST_PAD_PAUSE
    if args.mode == "status":
        print(json.dumps({**states, "wifi.service": status("wifi.service"),
                          "home_capture_pad_pause":json.loads(PAD_PAUSE.read_text()) if PAD_PAUSE.exists() else None,
                          "rest_pad_pause":json.loads(REST_PAD_PAUSE.read_text()) if REST_PAD_PAUSE.exists() else None,
                          "robot_rest":json.loads(REST_STATE.read_text()) if REST_STATE.exists() else None}, indent=2))
    elif args.mode == 'pause-kitpad':
        if HERE.name.endswith('_clone'):
            pads = (KIT5, 'kit5-walk-pad.service')
            if not pause_path.exists():
                previous = [unit for unit in pads if status(unit).get('ActiveState') == 'active']
                pause_path.write_text(json.dumps({'active_units': previous}))
                pause_path.chmod(0o600)
            for unit in pads:
                if status(unit).get('ActiveState') not in ('inactive', 'failed'):
                    change('stop', unit)
            print('Boot pads temporarily paused for clone setup; startup files unchanged.')
            return
        # Used BEFORE stopping a HOME-selection host: no gap in which a pad
        # input or idle-rest timeout can take the arm back to the old HOME.
        if not pause_path.exists():
            pause_path.write_text(json.dumps(dict(was_active=states[KIT5].get('ActiveState')=='active'))+'\n')
            pause_path.chmod(0o600)
        if states[KIT5].get('ActiveState') not in ('inactive','failed'):
            change('stop',KIT5)
        print(f'KitPad paused for {args.pause_reason}; boot enablement and stance flag unchanged.')
    elif args.mode == 'resume-kitpad':
        if kit5_running():raise SystemExit('Finish the HOME/host process before resuming KitPad.')
        if HERE.name.endswith('_clone'):
            if pause_path.exists():
                previous = json.loads(pause_path.read_text())['active_units']
                if any(unit not in (KIT5, 'kit5-walk-pad.service') for unit in previous):
                    raise SystemExit('Invalid clone setup handoff marker.')
                if other_pause.exists():
                    outer = json.loads(other_pause.read_text())
                    outer['active_units'] = sorted(set(outer['active_units']) | set(previous))
                    other_pause.write_text(json.dumps(outer))
                else:
                    for unit in previous:
                        change('start', unit)
                pause_path.unlink()
            print('Previous boot-pad activity restored after clone setup.')
            return
        if pause_path.exists():
            previous=json.loads(pause_path.read_text())
            if previous['was_active']:
                if other_pause.exists():
                    # A nested pause must not lose the original active state or
                    # start KitPad before the outer operation has completed.
                    outer=json.loads(other_pause.read_text());outer['was_active']=True
                    other_pause.write_text(json.dumps(outer)+'\n')
                else:change('start',KIT5)
            pause_path.unlink()
        print('KitPad previous activity restored unless another pause is still active; no re-stand.')
    elif args.mode in ("boot-kit5", "boot-vendor"):
        if kit5_running():
            raise SystemExit("Stop the KIT5 host/pad program first (04_start_host.sh --stop).")
        if STATE.exists():
            raise SystemExit("Controllers are paused by a KIT5 session; run restore (01_vendor_mode.sh --vendor) first.")
        if args.mode == "boot-kit5":
            previous = states[KIT5].get('RunningCommand') or states[KIT5].get('ExecStart','')
            install_unit(args.mode_button, args.legs, args.cool_arm, args.thermal_mode)
            if args.legs=='stand' and '--legs box' in previous:
                # Explicit box -> stand transition: the old once-per-boot marker does not certify standing now.
                STOOD.unlink(missing_ok=True)
            for name in VENDOR:
                change("disable", name)
                change("stop", name)
            change("enable", KIT5)
            change("restart", KIT5)  # start alone leaves an already-running box/old-policy process untouched
            print("Boot pad: KIT5 (legs stand up, arm folded; MODE cycles XYZ 1 beep / legs 2 / joints 3). "
                  "PC sessions take the bus over and give it back automatically. Rollback: --boot-vendor")
        else:
            change("disable", KIT5)
            change("stop", KIT5)
            for name in reversed(VENDOR):
                change("enable", name)
                change("start", name)
            print("Boot pad: Hiwonder factory programs (joystick.py stands up and moves the arm to its own pose).")
    elif args.mode == "check":
        busy = [s for s in VENDOR if states[s].get("ActiveState") not in ("inactive", "failed")]
        if busy:
            raise SystemExit(f"Vendor controller still active: {busy}. Run 01_vendor_mode.sh --kit5 first.")
    elif args.mode == "pause":
        active = [s for s in VENDOR if states[s].get("ActiveState") not in ("inactive", "failed")]
        if not active:  # boot-kit5: vendor services disabled; kit5-pad hands the bus over itself (no sudo)
            print("No vendor controller running; the KIT5 boot pad (if any) hands over the servo bus by itself.")
            return
        if not STATE.exists():
            STATE.write_text(json.dumps(states, indent=2) + "\n")
            STATE.chmod(0o600)
        for name in active:
            change("stop", name)
        print("Vendor controller paused for KIT5; boot enablement and wifi.service unchanged.")
    else:
        if kit5_running():
            raise SystemExit("Stop the KIT5 host with 04_start_host.sh --stop before restoring vendor services.")
        if not STATE.exists():
            raise SystemExit("No saved service state; refusing to guess which services to start.")
        previous = json.loads(STATE.read_text())
        for name in reversed(SERVICES):
            if previous[name].get("ActiveState") == "active":
                change("start", name)
        STATE.unlink()
        print("Saved vendor controller state restored. Starting joystick.py can move the robot.")


if __name__ == "__main__":
    main()
