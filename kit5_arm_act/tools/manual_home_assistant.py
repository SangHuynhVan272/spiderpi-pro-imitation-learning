"""Camera-guided arm steps; defaults to a local mock. Never moves legs or saves the standard HOME.

Live mode connects to the existing host started with --no-home --no-stand --thermal-mode off.
One JSON request per stdin line: snapshot, joint, xyz, candidate, goto, rebase, stop, quit.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.hardware import JOINTS, load_limits
from lerobot_robot_spiderpi.home import candidate_pose, MAX_LOAD_OFFSET
from lerobot_robot_spiderpi.setup_contract import digest

IK_PATH=ROOT/'plugins/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py'
spec=importlib.util.spec_from_file_location('home_assistant_ik',IK_PATH)
ik=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ik;spec.loader.exec_module(ik)


def finite(value):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
        raise ValueError('Expected a finite number')
    return float(value)


def validate_live_host(header,limits,calibration):
    setup=header.get('_setup') or {}
    if (setup.get('legs_mode')!='stand' or setup.get('thermal_mode')!='off' or
            setup.get('startup_home') is not False or setup.get('mock') is not False):
        raise ValueError('Use the reviewed standing/no-home/thermal-off host before moving the real arm')
    if setup.get('joint_limits')!={j:list(limits[j]) for j in JOINTS} or setup.get('calibration_sha256')!=digest(calibration):
        raise ValueError('Pi and PC arm calibrations differ; no motion allowed')


def plan_step(present, request, limits, max_step=20):
    """Reject, rather than silently clip, large/out-of-range requests. XYZ units are model cm."""
    pose={j:finite(present[j]) for j in JOINTS};kind=request['op'];target=dict(pose)
    if kind=='joint':
        joint=request['joint']
        if joint not in JOINTS:raise ValueError('Arm joints only; leg control is unavailable')
        target[joint]+=finite(request['delta'])
    elif kind=='xyz':
        x,y,z,pitch=ik.forward(pose)
        roundtrip=ik.inverse(x,y,z,pitch=pitch,pitch_range=(pitch,pitch))
        if roundtrip is None or max(abs(roundtrip[j]-pose[j]) for j in ik.ARM_JOINTS)>2:
            raise ValueError('Current pose does not round-trip through IK; use small joint steps first')
        delta=[finite(request.get(a,0)) for a in ('dx','dy','dz')]
        dp=finite(request.get('pitch_delta',0))
        if np.linalg.norm(delta)>.5 or abs(dp)>3:raise ValueError('XYZ step >0.5 model cm or pitch step >3 degrees')
        point=(x+delta[0],y+delta[1],z+delta[2]);pitch+=dp
        for v,(lo,hi) in zip(point,[(-20,20),(4,38),(-10,40)]):
            if not lo<=v<=hi:raise ValueError('Outside current XYZ model workspace')
        solved=ik.inverse(*point,pitch=pitch,pitch_range=(pitch,pitch))
        if solved is None:raise ValueError('Unreachable XYZ/pitch; no command sent')
        target.update(solved)
    else:raise ValueError('Unknown motion operation')
    for j in JOINTS:
        lo,hi=limits[j]
        if not lo<=target[j]<=hi:raise ValueError(f'{j} outside measured calibration')
        if abs(target[j]-pose[j])>max_step:raise ValueError(f'{j} step exceeds {max_step} pulses; use a smaller step')
    return {j:int(round(target[j])) for j in JOINTS}


class MockRobot:
    def __init__(self,pose):self.pose=dict(pose);self.sent=[]
    def get_observation(self):
        image=np.zeros((480,640,3),dtype=np.uint8);image[:,:,1]=45
        return {j+'.pos':float(v) for j,v in self.pose.items()}|{'arm':image}
    def move_to(self,target,seconds):
        self.sent.append((target,seconds));self.pose={j:target[j+'.pos'] for j in JOINTS};return target
    def send_action(self,target):return self.move_to(target,.2)
    def hold(self):return self.send_action({j+'.pos':float(v) for j,v in self.pose.items()})
    def disconnect(self):pass


class Session:
    def __init__(self,robot,limits,directory,*,mock=False,sleep=time.sleep):
        self.robot,self.limits,self.directory,self.mock,self.sleep=robot,limits,Path(directory),mock,sleep
        self.directory.mkdir(parents=True,exist_ok=False)
        self.index=0;self.halted=False;self.commanded=None
    def observe(self,fresh_s=.15,max_reads=300):
        # The host pushes 30 Hz frames; while this tool waits for the next request they pile up in the
        # TCP buffers and one get_observation returns a frame (and feedback) as old as the idle time
        # (measured 17/11 live: idle 20 s -> 20 s old). Drain until the newest frame is fresh.
        lag=getattr(self.robot,'observation_lag',None)
        if lag is None:observation=self.robot.get_observation()
        else:
            # Draining the backlog can leave a short gap before the host's next frame; the client then
            # reports "silent" although the host is streaming. Retry within a bounded window.
            observation=None;reads=0;error=None;deadline=time.monotonic()+3.
            while observation is None or lag()>fresh_s:
                if reads>=max_reads or time.monotonic()>deadline:
                    raise ConnectionError(f'No fresh host frame (last error: {error}); inspect the link')
                reads+=1
                try:observation=self.robot.get_observation()
                except ConnectionError as caught:error=caught;self.sleep(.02)
        pose={j:float(observation[j+'.pos']) for j in JOINTS}
        image=observation['arm']
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:raise ValueError('Camera frame shape/type mismatch')
        return pose,image
    def snapshot(self,label='snapshot'):
        pose,image=self.observe();self.index+=1
        stem=f'{self.index:04d}_{label}';picture=self.directory/(stem+'.png')
        Image.fromarray(image).save(picture)
        record={'index':self.index,'at_unix_s':time.time(),'mock':self.mock,'pose':pose,
                'tip_model_cm_and_pitch_degrees':list(ik.forward(pose)), 'image':str(picture),
                'legs':'unchanged by this tool; factory standing posture is established before the session',
                'joint_limits':{j:list(self.limits[j]) for j in JOINTS},
                'camera_settings':(getattr(self.robot,'last_header',{}) or {}).get('_camera_settings'),
                'calibration_sha256':((getattr(self.robot,'last_header',{}) or {}).get('_setup') or {}).get('calibration_sha256'),
                'last_commanded_pose':self.commanded,'standard_home_changed':False}
        (self.directory/(stem+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        return record
    def handle(self,request):
        kind=request.get('op')
        if kind in ('snapshot','candidate'):
            if kind=='candidate':
                samples=[self.observe()[0]]
                for _ in range(3):
                    self.sleep(.08);samples.append(self.observe()[0])
                if any(max(p[j] for p in samples)-min(p[j] for p in samples)>4 for j in JOINTS):
                    raise ValueError('Candidate feedback is still moving; wait and observe again')
            result=self.snapshot(kind)
            if kind=='candidate':
                result['teleop_home_check']=ik.validate_cartesian_home(result['pose'],self.limits)
                if request.get('gripper_open_confirmed') is not True:
                    raise ValueError('Observe the open gripper before marking gripper_open_confirmed=true')
                result.update(status='candidate_only_not_standard',label=str(request.get('label','')),
                              gripper_open_confirmed=True,candidate_file=str(self.directory/f'candidate_{self.index:04d}.json'))
                Path(result['candidate_file']).write_text(json.dumps(result,indent=2)+'\n')
            return result
        if kind=='stop':
            self.halted=True
            try:
                self.robot.hold()  # independent of camera validation; host uses its own current feedback
            except Exception as error:
                raise RuntimeError('Stop requested; acknowledgement unavailable; inspect host state: '+str(error)) from error
            return {'status':'stopped','standard_home_changed':False}
        if self.halted:raise ValueError('Session stopped; start a new session before moving again')
        if kind=='rebase':
            self.observe()
            self.robot.hold()
            pose,_=self.observe()
            self.commanded=dict(pose)
            return self.snapshot('rebase_after_hold')
        if kind=='goto':
            number=request.get('candidate')
            if isinstance(number,bool) or not isinstance(number,int) or number<1:
                raise ValueError('candidate must be a positive saved candidate index')
            record=json.loads((self.directory/f'candidate_{number:04d}.json').read_text())
            target=candidate_pose(record,self.limits,mock=self.mock,
                calibration_sha256=((getattr(self.robot,'last_header',{}) or {}).get('_setup') or {}).get('calibration_sha256'))
            ik.validate_cartesian_home(target,self.limits)
            pose,_=self.observe()
            if any(not self.limits[j][0]<=pose[j]<=self.limits[j][1] for j in JOINTS):
                raise ValueError('Present pose outside calibration; inspect it before a return move')
            # Rebase the host step limiter at actual feedback before a coordinated return.
            # Continuous ordinary sends keep the watchdog and gripper squeeze active.
            self.robot.hold()
            # Start from the goal that was held when the candidate's feedback was observed (live 17/11: goal
            # shoulder 469 gave feedback 454; returning to 454 itself settled at 449, inside the old settle exit,
            # and the guarded capture then measured -9 and refused).
            goal=dict(target);held=record.get('last_commanded_pose')
            if held:
                try:
                    held={j:float(held[j]) for j in JOINTS}
                    if all(self.limits[j][0]<=held[j]<=self.limits[j][1] and abs(held[j]-target[j])<=MAX_LOAD_OFFSET
                           for j in JOINTS):
                        goal=held
                except (KeyError,TypeError,ValueError):pass
            seconds=max(1.5,max(abs(goal[j]-pose[j]) for j in JOINTS)/150.)
            result=self.settle(target,request,self.move(pose,goal,seconds,request,reference=target))
            # Capture handoff: the candidate's observed feedback plus the load-corrected goal that reproduces it.
            # 03_home.sh --capture --candidate <this file> re-asserts that goal and verifies feedback after loading.
            handoff=dict(record,command_goal={j:int(round(self.commanded[j])) for j in JOINTS},
                         goto_feedback=result['pose'],source_candidate=number,
                         note='pose = observed candidate feedback; command_goal = held goal reproducing it')
            path=self.directory/f'capture_candidate_{number:04d}.json'
            path.write_text(json.dumps(handoff,indent=2)+'\n')
            result['capture_candidate_file']=str(path)
            return result
        if kind not in ('joint','xyz'):raise ValueError('Use snapshot, joint, xyz, candidate, goto, rebase, stop or quit')
        pose,_=self.observe()
        # Hold the last commanded joints, rather than progressively following load-induced sag in feedback.
        target=plan_step(self.commanded or pose,request,self.limits)
        seconds=finite(request.get('seconds',.35))
        if not .25<=seconds<=2:raise ValueError('Duration must be 0.25..2 s')
        return self.move(self.commanded or pose,target,seconds,request)

    def settle(self,target,request,result,*,tolerance=5.,aim=2.,rounds=6,max_offset=60.):
        """Bring the observed pose, not only the goal, back to a candidate's saved feedback.

        A candidate stores feedback. Commanding those numbers leaves loaded joints below them: in the
        KIT5 host traces of 15/11 the shoulder settled 9-37 pulses (elbow 5-15) under a held goal. The
        guarded capture accepts only +-5 pulses, so correct the goal from fresh feedback in small,
        observed steps (<=20 pulses per joint, goal within max_offset of the candidate).
        """
        try:
            for _ in range(rounds):
                error=result['feedback_error_pulses']
                # Aim inside the capture tolerance, not at its edge: a goal that just meets +-5 here
                # loses a few more pulses after the host handover and fails the capture check.
                if max(abs(v) for v in error.values())<=aim:
                    result['candidate_pose']=dict(target);return result
                start=dict(self.commanded)
                goal={}
                for j in JOINTS:
                    step=0. if abs(error[j])<=2 else min(max(-error[j],-20.),20.)
                    goal[j]=start[j]+step
                    if abs(goal[j]-target[j])>max_offset or not self.limits[j][0]<=goal[j]<=self.limits[j][1]:
                        raise RuntimeError(f'{j} needs a goal beyond the bounded load correction; inspect load/contact')
                result=self.move(start,goal,.35,request,reference=target)
            if max(abs(v) for v in result['feedback_error_pulses'].values())>tolerance:
                raise RuntimeError('Candidate feedback not reproduced within capture tolerance: '+
                                   json.dumps(result['feedback_error_pulses']))
            return result
        except BaseException as error:
            self.halted=True
            try:self.robot.hold()
            except Exception:pass
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RuntimeError('Motion may have been applied; inspect feedback/camera before continuing: '+str(error)) from error

    def move(self,start,target,seconds,request,*,tolerance=None,reference=None):
        try:
            # Use the ordinary squeeze-limited send path, with fresh observations and regular heartbeats.
            # A single timed move followed by a long sleep was interrupted by the host's 500-ms watchdog.
            start=dict(start)
            steps=max(1,int(math.ceil(seconds*15)))
            for index in range(1,steps+1):
                tick=time.monotonic()
                self.observe()  # reject a lost camera/feedback before the next incremental command
                point={j:float(start[j]+(target[j]-start[j])*index/steps) for j in JOINTS}
                ack=self.robot.send_action({j+'.pos':v for j,v in point.items()})
                if max(abs(float(ack[j+'.pos'])-point[j]) for j in JOINTS)>1:
                    raise RuntimeError('Host goals differ from the bounded plan; inspect calibration before resuming')
                self.commanded={j:float(ack[j+'.pos']) for j in JOINTS}
                self.sleep(max(0,seconds/steps-(time.monotonic()-tick)))
            self.sleep(.12)
            result=self.snapshot('after_step')
            reference=target if reference is None else reference
            result['feedback_error_pulses']={j:result['pose'][j]-reference[j] for j in JOINTS}
            if tolerance is not None and max(abs(v) for v in result['feedback_error_pulses'].values())>tolerance:
                raise RuntimeError('Return target not reached within feedback tolerance; inspect load/observation')
        except BaseException as error:
            self.halted=True
            try:self.robot.hold()
            except Exception:pass  # the host watchdog remains the fallback if transport/acknowledgement is lost
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RuntimeError('Motion may have been applied; inspect feedback/camera before continuing: '+str(error)) from error
        result.update(request=request,target=target,acknowledged=ack)
        with (self.directory/'actions.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',action='store_true',help='Connect to an already-running no-home/no-stand host; default is local mock')
    p.add_argument('--ip',default='192.168.149.1')
    p.add_argument('--calibration',type=Path,default=ROOT/'kit5_arm_act/calibration/spiderpi_kit5.json')
    p.add_argument('--directory',type=Path,required=True)
    args=p.parse_args(argv);limits=load_limits(args.calibration)
    if args.live:
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
        from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
        robot=SpiderPiArmClient(SpiderPiArmClientConfig(remote_ip=args.ip,
            cameras={'arm':OpenCVCameraConfig(index_or_path=0,width=640,height=480,fps=30)}))
        robot.connect()
        try:validate_live_host(robot.last_header,limits,json.loads(args.calibration.read_text()))
        except BaseException:
            robot.disconnect();raise
    else:
        old=json.loads((ROOT/'kit5_arm_act/calibration/task_home.json').read_text())['home']
        robot=MockRobot(old)
    try:
        session=Session(robot,limits,args.directory,mock=not args.live)
        print(json.dumps({'status':'ready','mode':'LIVE' if args.live else 'MOCK','snapshot':session.snapshot()}),flush=True)
        for line in sys.stdin:
            try:
                request=json.loads(line)
                if request.get('op')=='quit':break
                print(json.dumps({'ok':True,'result':session.handle(request)}),flush=True)
            except (ValueError,KeyError,TypeError) as error:
                print(json.dumps({'ok':False,'error':str(error),'command_applied':False}),flush=True)
            except Exception as error:
                session.halted=True
                print(json.dumps({'ok':False,'error':str(error),'status':'fault_latched',
                                  'command_applied':'unknown; inspect current feedback before resuming'}),flush=True)
    finally:
        robot.disconnect()


if __name__=='__main__':main()
