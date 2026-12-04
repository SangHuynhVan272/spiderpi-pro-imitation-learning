#!/usr/bin/env python3
"""Set measured HOME from real feedback; camera is viewed on PC via an SSH tunnel.

--mode set: support arm, Enter releases 21-24, move by hand, Enter saves and holds.
--mode capture: Enter saves current held pose, without releasing torque.
--mode camera: camera only, never opens UART. HTTP listens on Pi loopback only.
"""
import argparse
import importlib.util
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE/'lerobot_robot_spiderpi', HERE.parents[1]/'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break
from lerobot_robot_spiderpi.hardware import ArmBus, JOINTS, load_limits, camera_telemetry
from lerobot_robot_spiderpi.home import MAX_LOAD_OFFSET, save_home, validate_home, candidate_pose, candidate_goal

PAGE = b'''<!doctype html><meta charset="utf-8"><title>KIT5 HOME camera</title>
<style>body{background:#16202b;color:#edf2f7;font:18px sans-serif;max-width:900px;margin:24px auto}img{width:100%;max-width:800px}pre{white-space:pre-wrap}</style>
<h1>KIT5 - camera va HOME</h1><p>Chan giu nguyen. Thao tac Enter trong terminal PC. Giu canh tay truoc khi nha luc.</p>
<img id="camera" alt="Waiting for camera"><pre id="state"></pre>
<script>const img=document.getElementById('camera');function frame(){img.src='/frame.jpg?t='+Date.now()};img.onload=()=>setTimeout(frame,150);img.onerror=()=>setTimeout(frame,500);frame();
setInterval(async()=>{try{let x=await(await fetch('/state')).json();document.getElementById('state').textContent=JSON.stringify(x,null,2)}catch(e){}},200);</script>'''


class Preview:
    def __init__(self, port, camera=0, mock=False):
        self.lock = threading.Lock()
        self.state, self.jpeg, self.error = {'phase':'starting'}, None, None
        self.stop = threading.Event()
        self.camera, self.mock = camera, mock
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_GET(self):
                with owner.lock:
                    data, kind = (PAGE, 'text/html; charset=utf-8')
                    if self.path.startswith('/state'):
                        data, kind = json.dumps({**owner.state, 'camera_error':owner.error}).encode(), 'application/json'
                    elif self.path.startswith('/frame.jpg'):
                        data, kind = owner.jpeg, 'image/jpeg'
                    elif self.path != '/':
                        self.send_error(404); return
                if data is None:
                    self.send_error(503, 'Camera not ready'); return
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                try: self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError): pass
        self.server = ThreadingHTTPServer(('127.0.0.1',port), Handler)
        self.server.daemon_threads = True
        self.http = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker = threading.Thread(target=self._camera, daemon=True)

    def start(self):
        self.http.start(); self.worker.start()

    def update(self, **values):
        with self.lock: self.state.update(values)

    def _camera(self):
        import cv2
        import numpy as np
        cap = None
        try:
            if not self.mock:
                cap = cv2.VideoCapture(self.camera)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
                if not cap.isOpened(): raise ConnectionError('Cannot open camera')
                self.update(camera_settings=camera_telemetry(cap))
            while not self.stop.is_set():
                if self.mock:
                    frame = np.zeros((480,640,3), dtype=np.uint8)
                    cv2.putText(frame,'SOFTWARE MOCK - NOT ROBOT',(25,220),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
                else:
                    ok, frame = cap.read()
                    if not ok: raise ConnectionError('Camera stopped returning frames')
                ok, data = cv2.imencode('.jpg',frame,[int(cv2.IMWRITE_JPEG_QUALITY),85])
                if not ok: raise ConnectionError('JPEG encoding failed')
                with self.lock: self.jpeg = data.tobytes()
                self.stop.wait(.07)
        except Exception as error:
            with self.lock: self.error = str(error)
        finally:
            if cap is not None: cap.release()

    def close(self):
        self.stop.set()
        self.server.shutdown(); self.server.server_close()
        self.worker.join(timeout=2); self.http.join(timeout=2)


def held_pose(bus):
    """Complete feedback clamped to the commandable 0..1000, without HOME range checks.

    Used for the live display, stability samples and re-holding torque: a back-driven servo can read
    outside 0..1000 or outside the HOME range (KIT5 2026-11-15: gripper=90, elbow=-13), and that must
    never stop the arm from being held again. HOME ranges are checked only when saving.
    """
    values = bus.read()
    if bus.failures: raise ConnectionError('Incomplete servo feedback; HOME not saved')
    return {j: min(max(int(round(values[j])), 0), 1000) for j in JOINTS}


def stable_pose(bus, samples=4, spread=4):
    """Feedback that is complete and not moving (same rule as before saving)."""
    poses = [held_pose(bus)]
    for _ in range(samples-1):
        time.sleep(.08); poses.append(held_pose(bus))
    if any(max(p[j] for p in poses)-min(p[j] for p in poses) > spread for j in JOINTS):
        raise ValueError('Arm still moving after loading the HOME goal')
    return poses[-1]


def fresh_pose(bus):
    return validate_home(held_pose(bus))


def measured_tip(home, limits=None):
    path = HERE/'arm_ik.py'
    if not path.exists():
        path = HERE.parents[1]/'plugins/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py'
    spec = importlib.util.spec_from_file_location('kit5_home_ik',path)
    ik = importlib.util.module_from_spec(spec); spec.loader.exec_module(ik)
    return ik.validate_cartesian_home(home, limits)


def set_pose(bus, preview, directory, *, release=True, release_gripper=False, limits=None,
             enter_ready=None, confirm=input, setup_context=None,expected_pose=None,candidate_tolerance=5.,
             expected_goal=None, home_tolerance=20., settle_s=.5):
    """Only arm IDs are addressed; save only stable, complete, operator-confirmed feedback."""
    released = False
    if release:
        confirm('SUPPORT THE ARM by hand. Enter releases torque on servos 21-24 (legs stay as they are)... ')
    try:
        if release:
            released = True
            bus.torque(False, joints=JOINTS if release_gripper else JOINTS[:-1])
        preview.update(phase='move_by_hand' if release else 'capture_held_pose')
        print('Camera: http://127.0.0.1:8085/ | Move the arm, hold it still, Enter SAVES HOME; Ctrl+C cancels.',flush=True)
        while True:
            if getattr(preview,'error',None): raise ConnectionError('Camera: '+preview.error)
            values = bus.read()  # raises only after ArmBus.MAX_STALE_READS incomplete scans in a row
            if bus.failures:
                # A missed reply happens on the kit; keep torque state as is and try again, never save it.
                preview.update(feedback='incomplete')
                print('\rServo feedback missing, reading again...'+' '*30,end='',flush=True)
                time.sleep(.1)
                continue
            pose = {j: min(max(int(round(values[j])), 0), 1000) for j in JOINTS}
            preview.update(positions=pose, feedback='ok')
            print('\r'+' '.join(f'{j}({21+i})={pose[j]:4d}' for i,j in enumerate(JOINTS))+'   ',end='',flush=True)
            selected = enter_ready() if enter_ready else bool(select.select([sys.stdin],[],[],.2)[0])
            if selected:
                if enter_ready is None:
                    if sys.stdin.readline()=='': raise EOFError('SSH input closed; HOME not saved')
                try:
                    samples = [held_pose(bus)]
                    for _ in range(3):
                        time.sleep(.08); samples.append(held_pose(bus))
                except ConnectionError:
                    print('\nServo feedback missing while sampling. Hold still and press Enter again.',flush=True)
                    continue
                if any(max(p[j] for p in samples)-min(p[j] for p in samples)>4 for j in JOINTS):
                    print('\nThe arm is still moving. Hold still and press Enter again.',flush=True)
                    continue
                try:
                    pose = validate_home(samples[-1], limits)
                    # HOME is the commanded goal. A guarded capture re-asserts the load-corrected goal found by
                    # the HOME tool's goto (writing the feedback instead dropped loaded joints by their sag, KIT5
                    # review 17/11); without a candidate the held feedback is the goal, as before.
                    goal = validate_home(expected_goal, limits) if expected_goal is not None else pose
                    if expected_goal is not None:
                        # A host stop during the handover may have re-targeted the drooped feedback; the corrected
                        # goal restores it. Accept only the neighbourhood the goto correction itself may span.
                        delta={j:pose[j]-goal[j] for j in JOINTS}
                        if max(abs(v) for v in delta.values())>MAX_LOAD_OFFSET:
                            raise ValueError('Current feedback is far from the candidate goal: '+json.dumps(delta))
                    elif expected_pose is not None:
                        delta={j:pose[j]-expected_pose[j] for j in JOINTS}
                        if max(abs(v) for v in delta.values())>candidate_tolerance:
                            raise ValueError('Current feedback differs from selected candidate: '+json.dumps(delta))
                    tip = measured_tip(goal, limits)
                except ValueError as error:
                    print('\n[HOME NOT SAVED] '+str(error)+'. Adjust the pose and press Enter again.',flush=True)
                    continue
                # Never jump to the previous HOME: the goal is the held pose or its verified load-corrected goal.
                # Up to MAX_LOAD_OFFSET pulses back to the corrected goal: 1 s keeps it below HOMING speed.
                bus.write(goal,1. if expected_goal is not None else .3)
                bus.torque(True, joints=JOINTS)
                released = False
                time.sleep(settle_s+(1. if expected_goal is not None and settle_s else 0.))
                observed = None
                if expected_pose is not None:
                    # Verify AFTER loading the goal: a check before the write could not see a goal that loses the
                    # load compensation. Nothing is saved unless the camera view's feedback is still the candidate.
                    try:
                        observed = stable_pose(bus)
                        delta = {j: observed[j]-expected_pose[j] for j in JOINTS}
                        if max(abs(v) for v in delta.values()) > candidate_tolerance:
                            raise ValueError('After loading the HOME goal, feedback differs from the candidate: '+json.dumps(delta))
                        sag = {j: observed[j]-goal[j] for j in JOINTS}
                        if max(abs(v) for v in sag.values()) > home_tolerance:
                            raise ValueError('HOME feedback settles beyond the recorder HOME tolerance: '+json.dumps(sag))
                    except (ValueError, ConnectionError) as error:
                        print('\n[HOME NOT SAVED] '+str(error)+'. The arm is holding at the goal; check it, then press Enter again.',flush=True)
                        continue
                else:
                    try: observed = held_pose(bus)
                    except ConnectionError: observed = None  # informational only outside a candidate capture
                    if observed and max(abs(observed[j]-goal[j]) for j in JOINTS) > home_tolerance:
                        print('\n[WARNING] Held feedback is outside the recorder HOME tolerance; START/recorder may not reach HOME.',flush=True)
                record = save_home(directory,goal,limits=limits,tip=tip,mock=bus.mock,setup_context=setup_context,
                    candidate_reference=dict(pose=expected_pose,goal=goal,tolerance_pulses=candidate_tolerance)
                        if expected_pose is not None else None,
                    observed_feedback=observed)
                preview.update(phase='saved',home=goal,observed=observed,tip_model=tip)
                print('\n[SAVED HOME] goal '+json.dumps(goal)+' | feedback '+json.dumps(observed)+
                      '\nHolding at the selected HOME; the legs receive no commands.',flush=True)
                return record
    finally:
        if released:
            error = None
            for _ in range(10):  # a single missed reply must not leave the arm limp
                try:
                    pose = held_pose(bus)
                    bus.write(pose,.3); bus.torque(True,joints=JOINTS)
                    print('\nTorque is back on at the current pose; the previous HOME is unchanged.',flush=True)
                    break
                except Exception as caught:
                    error = caught
                    time.sleep(.1)
            else:
                print('\nCould NOT read enough feedback to hold safely: '+str(error)+'. Keep supporting the arm.',file=sys.stderr,flush=True)


def goto_pose(bus, preview, directory, goal, *, limits=None, confirm=input, setup_context=None,
              home_tolerance=20., move_s=3., settle_s=1.):
    """Fixed HOME (03_home.sh --default): drive the arm to `goal`, check the real feedback, save on Enter.

    No torque release and no hand placement: the goal is the HOME, the feedback after loading must settle within the
    recorder HOME tolerance, and the operator confirms the camera view before anything is saved.
    """
    goal = validate_home(goal, limits)
    tip = measured_tip(goal, limits)
    text = ','.join(str(goal[j]) for j in JOINTS)
    confirm(f'The arm will move to HOME {text} in {move_s:g} s. Clear the arm area, Enter to run (Ctrl+C cancels)... ')
    bus.torque(True, joints=JOINTS)  # load first: switching torque on holds the present position, which would stop a move
    bus.write(goal, move_s)
    time.sleep(move_s + settle_s)
    observed = stable_pose(bus)
    preview.update(phase='goto', positions=observed, home=goal)
    sag = {j: observed[j] - goal[j] for j in JOINTS}
    print('Feedback ' + json.dumps(observed) + ' | sag ' + json.dumps(sag), flush=True)
    if max(abs(v) for v in sag.values()) > home_tolerance:
        raise ValueError(f'HOME feedback is more than {home_tolerance:g} pulses off the goal: {json.dumps(sag)}; '
                         'HOME not saved')
    confirm('Camera: http://127.0.0.1:8085/ - is the block cell in view? Enter SAVES HOME (Ctrl+C cancels)... ')
    record = save_home(directory, goal, limits=limits, tip=tip, mock=bus.mock, setup_context=setup_context,
                       candidate_reference=dict(goal=goal, tolerance_pulses=home_tolerance,
                                                chosen_by='fixed default HOME, 03_home.sh --default'),
                       observed_feedback=observed)
    preview.update(phase='saved', home=goal, observed=observed, tip_model=tip)
    print('[SAVED HOME] goal ' + json.dumps(goal) + ' | feedback ' + json.dumps(observed), flush=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('set','capture','camera','goto'),default='set')
    parser.add_argument('--goal',default='',help='goto: B,S,E,W,G pulses of the fixed HOME')
    parser.add_argument('--sdk-path',default='/home/pi/spiderpi/spiderpi_sdk/common_sdk')
    parser.add_argument('--serial-port',default='/dev/ttyAMA0')
    parser.add_argument('--camera',default='0')
    parser.add_argument('--web-port',type=int,default=8085)
    parser.add_argument('--directory',type=Path,default=HERE)
    parser.add_argument('--calibration-file',type=Path)
    parser.add_argument('--release-gripper',action='store_true')
    parser.add_argument('--mock',action='store_true')
    parser.add_argument('--legs',choices=('stand','box'),default='stand')
    parser.add_argument('--setup-id',default='factory_stand')
    parser.add_argument('--candidate-file',type=Path,help='guard capture against the observed, open-gripper candidate')
    parser.add_argument('--candidate-tolerance-pulses',type=float,default=5.)
    parser.add_argument('--home-tolerance-pulses',type=float,default=20.,help='= recorder HOME_TOLERANCE_PULSES: max goal-feedback load offset')
    args = parser.parse_args(argv)
    if not math.isfinite(args.candidate_tolerance_pulses) or args.candidate_tolerance_pulses<=0 or args.candidate_tolerance_pulses>20:
        raise ValueError('Candidate tolerance must be >0 and <=20 pulses')
    if args.candidate_file and args.mode!='capture':raise ValueError('Candidate guard is for capture mode only')
    if not math.isfinite(args.home_tolerance_pulses) or not 0<args.home_tolerance_pulses<=60:
        raise ValueError('HOME tolerance must be >0 and <=60 pulses')
    if not args.mock:
        subprocess.run([sys.executable,str(HERE/'vendor_mode.py'),'check'],check=True)
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    camera = int(args.camera) if args.camera.isdigit() else args.camera
    preview, bus = Preview(args.web_port,camera,args.mock), None
    try:
        preview.start()
        deadline=time.monotonic()+6
        while preview.jpeg is None and preview.error is None and time.monotonic()<deadline: time.sleep(.05)
        if preview.error or preview.jpeg is None: raise ConnectionError(preview.error or 'Camera initialization timed out')
        if args.mode=='camera':
            print('[CAMERA] Camera only. Ctrl+C stops. No servo commands.',flush=True)
            while True:
                if preview.error: raise ConnectionError(preview.error)
                time.sleep(.5)
        bus = ArmBus(args.serial_port,args.sdk_path,args.mock,read_retries=1,sdk_read_retries=1)
        bus.connect()
        limits = load_limits(args.calibration_file) if args.calibration_file and args.calibration_file.exists() else None
        from lerobot_robot_spiderpi.setup_contract import digest
        context=dict(legs_mode=args.legs,setup_id=args.setup_id,camera_source=str(args.camera),
                     calibration_sha256=digest(json.loads(args.calibration_file.read_text())) if limits else None)
        expected=goal=None
        if args.candidate_file:
            if limits is None:raise ValueError('Candidate capture requires joint calibration')
            record=json.loads(args.candidate_file.read_text())
            expected=candidate_pose(record,limits,mock=args.mock,calibration_sha256=context['calibration_sha256'])
            goal=candidate_goal(record,limits,expected)
            measured_tip(goal,limits)
        if args.mode=='goto':
            if limits is None and not args.mock:raise ValueError('Fixed HOME needs the joint calibration: run 03_calibrate.sh first')
            target=dict(zip(JOINTS,(int(v) for v in args.goal.split(','))))
            if len(target)!=len(JOINTS):raise ValueError('--goal needs 5 pulses: base,shoulder,elbow,wrist,gripper')
            goto_pose(bus,preview,args.directory,target,limits=limits,setup_context=context,
                      home_tolerance=args.home_tolerance_pulses)
            return 0
        set_pose(bus,preview,args.directory,release=args.mode=='set',release_gripper=args.release_gripper,
                 limits=limits,setup_context=context,expected_pose=expected,candidate_tolerance=args.candidate_tolerance_pulses,
                 expected_goal=goal,home_tolerance=args.home_tolerance_pulses)
    except KeyboardInterrupt:
        print('\n[CANCELLED] HOME not replaced unless SAVED HOME was printed.',flush=True)
        return 130
    finally:
        if bus: bus.close()
        preview.close()
    return 0


if __name__=='__main__': sys.exit(main())
