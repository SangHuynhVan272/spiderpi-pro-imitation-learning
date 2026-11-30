"""Operator-gated episode coordinator. Each SAVED episode is finalized and read back."""
from dataclasses import dataclass
import logging
import math
import os
import signal
from pathlib import Path
import time

from lerobot.scripts import lerobot_record as lr
from lerobot_robot_spiderpi.control_runtime import AsyncStatus
from lerobot_robot_spiderpi.hardware import parse_rest
from lerobot_robot_spiderpi.home import atomic_json
from . import episode_events
from .record import _record_loop_with_sent_targets


@dataclass
class Kit5RecordConfig(lr.RecordConfig):
    setup_contract_file: str | None = None
    status_path: str | None = None
    home_timeout_s: float = 25.
    # Loaded servos settle a few pulses off target (shoulder 6-12 pulses seen on the kit). 20 pulses = 4.8 deg.
    home_tolerance_pulses: float = 20.
    # One SELECT per episode: in READY the next episode starts on the first real pad motion (stick past the deadzone,
    # D-pad, R1/R2, Y/A); SELECT still starts it by hand. False = SELECT only.
    auto_start: bool = True
    # READY idle longer than this at HOME: the arm goes to the folded rest pose (less holding load, KIT5 heat 15/11).
    # The first motion brings it back to HOME (pad ignored meanwhile), settles, beeps and recording starts. 0 = off.
    ready_idle_rest_s: float = 15.
    rest_pose: str | None = 'home'  # home (no idle move), vendor (joystick.py 500,705,90,330) or 4 pulses
    rest_move_s: float = 1.5
    # HOMING after SELECT/X: one coordinated timed move (all joints arrive together) at this speed instead of the
    # 40-pulse steps per frame (up to 600 pulses/s per joint, joints out of step): KIT5 15/11 operator, the arm
    # "ran back to HOME very hard" after each SELECT.
    home_speed: float = 150.  # pulses/s for the largest joint move
    home_min_s: float = 1.5
    home_settle_s: float = 1.
    # Recording plan CSV (episode, ..., prompt): READY shows the plan row of the episode about to be recorded
    # (KIT5 carry 20/11: block colour / yaw / offset and robot start for each episode). None = no plan line.
    plan_file: str | None = None


def plan_prompt(path, index):
    """The 'prompt' of plan row `index` (episode number in the dataset), or None (no file, no row, no prompt)."""
    if not path:
        return None
    import csv
    try:
        with open(path, newline='') as stream:
            rows = {int(r['episode']): r for r in csv.DictReader(stream)}
    except (OSError, KeyError, ValueError):
        logging.exception('Recording plan %s unreadable; no plan line', path)
        return None
    row = rows.get(index)
    return (row.get('prompt') or None) if row else None


class HostCooling(Exception):
    """The KIT5 host started its COOLING flow (a servo reached the rest temperature)."""


class SessionStatus:
    def __init__(self,path):
        self.value = dict(recording=False, source='kit5_recorder')
        self.writer = AsyncStatus(path)

    def emit(self,phase,index,message,**values):
        self.value.update(phase=phase,episode_index=index,user_episode=index+1,
                          recording=phase=='RECORDING',message=message,
                          updated_at_unix=time.time(),**values)
        self.writer.submit(self.value)
        detail=' '.join(f'{key}={value}' for key,value in values.items())
        logging.info('[%s] Episode %d (episode_index=%d) - %s %s',phase,index+1,index,message,detail)

    def close(self): self.writer.close(self.value)


def strict_video(dataset):
    """Pinned LeRobot normally only warns on dropped frames; KIT5 rejects that episode."""
    encoder=dataset.writer._streaming_encoder
    if encoder is None: return
    original_finish=encoder.finish_episode
    def finish():
        if any(encoder._dropped_frames.values()):
            raise RuntimeError('Video encoder dropped frames; episode not accepted')
        result=original_finish()
        if any(stats is None for _,stats in result.values()):
            raise RuntimeError('Video encoder did not finish successfully; episode not accepted')
        return result
    encoder.finish_episode=finish


def checkpoint(dataset,index,frames):
    """Use public finalize/readback/resume boundaries, not private parquet flush methods."""
    dataset.save_episode()
    dataset.finalize()
    for path in Path(dataset.root).rglob('*'):
        if path.is_file() and path.suffix in ('.json','.parquet','.mp4'):
            with path.open('rb') as stream: os.fsync(stream.fileno())
    reader=lr.LeRobotDataset(dataset.repo_id,root=dataset.root,video_backend='pyav')
    if reader.num_episodes!=index+1: raise RuntimeError('Readback episode count mismatch')
    first=reader.num_frames-frames
    if first<0: raise RuntimeError('Readback frame count mismatch')
    for row_index in (first,reader.num_frames-1):
        row=reader[row_index]
        if int(row['episode_index'])!=index: raise RuntimeError('Readback episode index mismatch')
        for key in ('observation.state','action'):
            size=reader.meta.features[key]['shape'][0]  # 5 joints; 8 with the walk task's gait channels
            if row[key].numel()!=size or not bool(row[key].isfinite().all()):
                raise RuntimeError('Invalid readback '+key)
        for key in reader.meta.video_keys:
            if row[key].ndim!=3: raise RuntimeError('Video readback failed: '+key)
    return str(dataset.root)


class RecorderSession:
    def __init__(self,cfg,robot,teleop,opener,loop_kwargs,status,events):
        self.cfg,self.robot,self.teleop=cfg,robot,teleop
        self.opener,self.loop_kwargs,self.status,self.events=opener,loop_kwargs,status,events
        self.dataset=None
        if robot is not None and hasattr(robot,'cooling_aware'): robot.cooling_aware=True  # we handle COOLING
        self.home=dict(teleop.config.start_pulses or teleop.config.home)
        self.home_action={j+'.pos':float(v) for j,v in self.home.items()}
        self.period=1./cfg.dataset.fps
        self.gait=bool(getattr(getattr(teleop,'config',None),'gait',False))
        if self.gait: teleop.on_mode_change=self.mode_changed

    def mode_changed(self,mode):
        """Walk task: MODE toggled legs (mode 1, 1 beep) <-> arm (mode 2, 2 beeps). Outside an episode the mode is
        reset to legs every tick (reset_teleop), so only switches during capture beep."""
        if not episode_events.capturing(): return
        if hasattr(self.robot,'beep_next'): self.robot.beep_next(1 if mode=='legs' else 2)
        logging.info('[MODE] %s',{'legs':'CHAN (di bo)','arm':'TAY (gap)'}[mode])

    @property
    def rest_action(self):
        return {j+'.pos':float(v) for j,v in parse_rest(getattr(self.cfg,'rest_pose',None),self.home).items()}

    def clear_events(self):
        self.events.update(exit_early=False,rerecord_episode=False,decision=None)

    def reset_teleop(self):
        self.teleop.integrator.home=dict(self.home)
        self.teleop.integrator.reset()
        if self.teleop.cartesian: self.teleop.cartesian.reset()
        self.teleop.home_next=False
        self.teleop.last_time=None
        if hasattr(self.teleop,'reset_episode_state'): self.teleop.reset_episode_state()  # start mode; carry: arm
        elif getattr(self,'gait',False): self.teleop.mode=self.teleop.config.start_mode

    def poll(self,hold):
        obs=self.robot.get_observation()
        if getattr(self.robot,'host_state','ok')!='ok': raise HostCooling()
        self.teleop.get_action()  # only poll controls/B; do not send generated movement while preparing
        if self.events['stop_recording']: raise KeyboardInterrupt('Operator stopped session')
        self.robot.send_action(hold)
        if self.cfg.display_data:
            lr.log_visualization_data(self.cfg.display_mode,observation=obs,action=hold,
                                      compress_images=self.cfg.display_compressed_images)
        return obs

    def neutral(self,allow_select=False):
        pad=self.teleop.joystick
        if any(abs(pad.get_axis(i))>=self.teleop.config.deadzone for i in range(4)): return False
        if pad.get_numhats() and any(pad.get_hat(0)): return False
        ignored={self.teleop.buttons['done']} if allow_select else set()
        return not any(pad.get_button(i) for i in range(max(self.teleop.buttons.values())+1) if i not in ignored)

    def motion(self):
        """A real pad motion that starts the next episode: stick past the deadzone, D-pad, R1/R2 or Y/A."""
        pad,cfg=self.teleop.joystick,self.teleop.config
        if any(abs(pad.get_axis(i))>cfg.deadzone for i in range(4)): return True
        if pad.get_numhats() and any(pad.get_hat(0)): return True
        buttons=[self.teleop.buttons['open'],self.teleop.buttons['close'],
                 getattr(cfg,'tilt_up_button',-1),getattr(cfg,'tilt_down_button',-1)]
        if getattr(self,'gait',False): buttons+=list(self.teleop.turn_buttons)  # L2/R2 turn also starts
        return any(b>=0 and pad.get_button(b) for b in buttons)

    def start_pressed(self,held_before):
        """Walk task: START pressed (edge) in READY starts the episode after the arm is checked at HOME."""
        return bool(self.teleop.joystick.get_button(self.teleop.buttons['home'])) and not held_before

    def ensure_home(self,index):
        """Walk task: before the start beep, the arm must really be at HOME (real feedback within tolerance)."""
        obs=self.robot.get_observation()
        error=max(abs(obs[j+'.pos']-self.home[j]) for j in self.home)
        if error>self.cfg.home_tolerance_pulses:
            logging.info('START: arm %.0f pulses off HOME; moving it HOME before recording',error)
            self.rest_to_home(index)

    def timed_move(self,action,seconds):
        mover=getattr(self.robot,'move_to',None)
        if mover: mover(action,seconds)
        else: self.robot.send_action(action)

    def beep(self):
        if hasattr(self.robot,'beep_next'): self.robot.beep_next(1)

    def wait_cooling(self,index):
        """Host COOLING: arm at the rest pose, robot sitting; wait until it stood up and the arm is back HOME."""
        episode_events.set_phase('cooling');self.clear_events()
        shown=None;started=time.monotonic()
        while getattr(self.robot,'host_state','ok')!='ok':
            tick=time.monotonic()
            obs=self.robot.get_observation()
            self.teleop.get_action()
            if self.events['stop_recording']: raise KeyboardInterrupt('Operator stopped session')
            self.robot.send_action({j+'.pos':obs[j+'.pos'] for j in self.home})  # acknowledged, not applied
            detail=getattr(self.robot,'host_detail',{})
            key=(detail.get('state'),detail.get('hottest'))
            if key!=shown or time.monotonic()-started>=10:
                shown,started=key,time.monotonic()
                self.status.emit('COOLING',index,'Servos hot: arm to rest pose, robot sits; stands up by itself once cool',
                                 host_state=detail.get('state'),hottest=detail.get('hottest'),
                                 trigger=detail.get('trigger'),cooling_s=detail.get('cooling_s'))
            time.sleep(max(0.,self.period-(time.monotonic()-tick)))
        self.status.emit('COOLED',index,'Cooled: robot stands, arm to HOME')

    def rest_to_home(self,index):
        """Rest pose -> HOME (coordinated), settle, beep. Pad motion during the transit is ignored."""
        episode_events.set_phase('homing');self.clear_events()
        self.status.emit('HOMING',index,'From rest pose to HOME; not recording')
        self.timed_move(self.home_action,getattr(self.cfg,'rest_move_s',1.5))
        start=time.monotonic();settled=None;error={}
        while time.monotonic()-start<self.cfg.home_timeout_s:
            tick=time.monotonic()
            obs=self.poll(self.home_action)
            error={j:round(obs[j+'.pos']-self.home[j]) for j in self.home}
            close=all(abs(e)<=self.cfg.home_tolerance_pulses for e in error.values())
            settled=(settled or time.monotonic()) if close else None
            if settled is not None and time.monotonic()-settled>=getattr(self.cfg,'home_settle_s',1.): break
            time.sleep(max(0.,self.period-(time.monotonic()-tick)))
        else: raise TimeoutError(f'HOME not reached from the rest pose (feedback - HOME = {error} pulses)')
        self.reset_teleop()

    def home_and_ready(self,index,*,last=False):
        while True:
            try:
                return self._home_and_ready(index,last=last)
            except HostCooling:
                self.wait_cooling(index)

    def _home_and_ready(self,index,*,last=False):
        episode_events.set_phase('homing');self.clear_events()
        self.status.emit('HOMING',index,'Going to the saved HOME; B stops')
        self.reset_teleop()
        obs=self.robot.get_observation()
        if getattr(self.robot,'host_state','ok')!='ok': raise HostCooling()
        distance=max(abs(obs[j+'.pos']-self.home[j]) for j in self.home)
        seconds=max(getattr(self.cfg,'home_min_s',1.5),distance/max(getattr(self.cfg,'home_speed',150.),1.))
        self.timed_move(self.home_action,seconds)
        start=time.monotonic();settled=None;error={}
        while time.monotonic()-start<self.cfg.home_timeout_s:
            tick=time.monotonic()
            obs=self.poll(self.home_action)
            error={j:round(obs[j+'.pos']-self.home[j]) for j in self.home}
            close=all(abs(e)<=self.cfg.home_tolerance_pulses for e in error.values())
            settled=(settled or time.monotonic()) if close else None
            if settled is not None and time.monotonic()-settled>=.3: break
            time.sleep(max(0.,self.period-(time.monotonic()-tick)))
        else: raise TimeoutError(f'HOME not reached from real feedback (feedback - HOME = {error} pulses, tolerance '
                                 f'{self.cfg.home_tolerance_pulses:g}); recording remains blocked. Raise '
                                 'HOME_TOLERANCE_PULSES only if the arm visibly is at HOME.')
        self.reset_teleop()
        if last:
            self.status.emit('DONE',index,'All episodes saved; arm is at HOME')
            return
        episode_events.set_phase('waiting_neutral');self.clear_events()
        self.status.emit('PREPARING',index,'Release the buttons, centre the sticks; place the block and check the camera')
        armed=resting=False;idle_since=time.monotonic()
        ready_text=('Ready: stick / D-pad / R1 R2 / Y A starts recording (or SELECT)' if getattr(self.cfg,'auto_start',True)
                    else 'Ready. Press SELECT to start')
        if getattr(self.teleop,'carry',False) is True:
            ready_text=('Ready (carry): robot on the start line, block on the paper; START (arm to HOME) starts recording in ARM mode. '
                        'Grip R2 -> START (HOME keeps the grip, switches to LEGS) -> D-pad walk -> R1 release -> SELECT save')
        elif self.gait:
            ready_text=('Ready: put the robot on the start line, press START (arm to HOME) to start recording; '
                        'D-pad walks, MODE switches to the arm, SELECT saves')
        prompt=plan_prompt(getattr(self.cfg,'plan_file',None),index)
        if prompt:
            ready_text=f'EPISODE {index+1}: {prompt} || {ready_text}'
            logging.info('%s\n  EPISODE %d: %s\n%s','='*72,index+1,prompt,'='*72)
        start_held=True  # START must be released once in READY before it starts an episode
        while True:
            tick=time.monotonic()
            self.poll(self.rest_action if resting else self.home_action);self.reset_teleop()
            selected=moved=started=False
            if not armed:
                if self.neutral():
                    self.clear_events();episode_events.set_phase('ready');armed=True;idle_since=time.monotonic()
                    self.status.emit('READY',index,ready_text)
            elif (selected:=self.events['exit_early']) or (moved:=getattr(self.cfg,'auto_start',True) and self.motion()) \
                    or (started:=self.gait and self.start_pressed(start_held)):
                by_motion=bool(moved) and not selected
                if resting: self.rest_to_home(index)
                elif started and not selected: self.ensure_home(index)  # walk task: START = arm at HOME, then record
                self.clear_events();self.reset_teleop();self.beep()
                if by_motion and not resting:
                    # The trigger motion goes into the first frame: one control period of movement, no idle lead-in.
                    self.teleop.last_time=time.monotonic()-self.period
                return
            elif (not resting and getattr(self.cfg,'ready_idle_rest_s',0)>0 and self.rest_action!=self.home_action
                  and time.monotonic()-idle_since>getattr(self.cfg,'ready_idle_rest_s',0)):
                self.timed_move(self.rest_action,getattr(self.cfg,'rest_move_s',1.5));resting=True
                self.status.emit('RESTING',index,'Idle too long: arm to rest pose. Move a stick to return to HOME, then recording starts')
            if self.gait: start_held=bool(self.teleop.joystick.get_button(self.teleop.buttons['home']))
            time.sleep(max(0.,self.period-(time.monotonic()-tick)))

    def review(self,index):
        episode_events.set_phase('review');self.clear_events()
        self.status.emit('REVIEW',index,'Time is up / recording stopped. SELECT saves; X discards')
        obs=self.robot.get_observation()
        hold={j+'.pos':obs[j+'.pos'] for j in self.home}
        while not self.events['exit_early']:
            tick=time.monotonic();self.poll(hold)
            time.sleep(max(0.,self.period-(time.monotonic()-tick)))
        return self.events.get('decision') or 'save'

    def run(self):
        self.dataset=self.opener(self.cfg.resume)
        strict_video(self.dataset)
        completed=0
        while completed<self.cfg.dataset.num_episodes:
            index=self.dataset.num_episodes
            self.home_and_ready(index)
            self.clear_events();episode_events.set_phase('recording')
            self.status.emit('RECORDING',index,'Recording. SELECT saves; X discards/retries; B stops',frames=0)
            start=last_progress=time.monotonic()
            def progress():
                nonlocal last_progress
                if time.monotonic()-last_progress>=1.:
                    last_progress=time.monotonic()
                    # hottest servo from the host header: the operator sees the heat rising before COOLING
                    hot=(getattr(self.robot,'last_header',None) or {}).get('_hottest')
                    extra={'nong_nhat':hot} if hot else {}
                    if self.gait: extra['mode']=getattr(self.teleop,'mode','?')
                    self.status.emit('RECORDING',index,'Recording',frames=self.dataset.writer.episode_buffer['size'],
                                     elapsed_s=round(last_progress-start,1),**extra)
            _record_loop_with_sent_targets(**self.loop_kwargs,robot=self.robot,teleop=self.teleop,
                    dataset=self.dataset,events=self.events,
                    control_time_s=math.inf if self.cfg.dataset.episode_time_s==0 else self.cfg.dataset.episode_time_s,
                    progress=progress)
            if self.events['stop_recording']: raise KeyboardInterrupt('Operator stopped session')
            decision=self.events.get('decision')
            if not decision and self.events.get('rerecord_episode'): decision='discard'  # keyboard left arrow
            if not decision:
                try: decision=self.review(index)
                except HostCooling: decision='cooling'
            frames=self.dataset.writer.episode_buffer['size']
            if decision=='cooling':
                episode_events.set_phase('discarding')
                self.dataset.clear_episode_buffer()
                self.status.emit('DISCARDED',index,'Servos hot: the episode being recorded was discarded automatically (COOLING)',frames=frames)
                self.wait_cooling(index)
                self.clear_events();continue
            if decision=='discard' or frames<2:
                episode_events.set_phase('discarding')
                self.status.emit('DISCARDING',index,'Discarding the buffer/temporary video; this episode is not saved')
                self.dataset.clear_episode_buffer()
                self.status.emit('DISCARDED',index,'Discarded. The same episode will be retried',frames=frames)
                self.clear_events();continue
            episode_events.set_phase('saving')
            self.status.emit('SAVING',index,'Closing video, writing data and reading it back; the next episode has not started')
            saving=time.monotonic();path=checkpoint(self.dataset,index,frames)
            self.status.emit('SAVED',index,'Saved and read back OK',frames=frames,
                             save_s=round(time.monotonic()-saving,3),dataset_path=path)
            completed+=1
            if completed==self.cfg.dataset.num_episodes:
                self.home_and_ready(index,last=True)
                return self.dataset
            self.dataset=self.opener(True)
            strict_video(self.dataset)
        return self.dataset


@lr.parser.wrap()
def record(cfg:Kit5RecordConfig):
    lr.init_logging()
    if cfg.dataset.video_encoding_batch_size!=1:
        raise ValueError('KIT5 commits each episode: video_encoding_batch_size must be 1')
    if cfg.dataset.num_episodes<1 or cfg.home_timeout_s<=0 or cfg.home_tolerance_pulses<=0 or cfg.dataset.root is None:
        raise ValueError('Invalid episode count/HOME settings, or missing dataset.root')
    if cfg.dataset.push_to_hub: raise ValueError('Capture locally first; dataset.push_to_hub must be false')
    error_marker=Path(cfg.dataset.root)/'KIT5_CAPTURE_ERROR.json'
    if error_marker.exists(): raise RuntimeError('Previous recording/save failed; inspect '+str(error_marker)+' before resuming')
    if not math.isfinite(cfg.dataset.episode_time_s) or cfg.dataset.episode_time_s<0:
        raise ValueError('episode_time_s must be finite and nonnegative; 0 means no time limit')
    expected_setup=None
    if getattr(cfg,'setup_contract_file',None):
        from lerobot_robot_spiderpi.setup_contract import read_manifest,check_dataset
        expected_setup=read_manifest(cfg.setup_contract_file)
        check_dataset(cfg.dataset.root,expected_setup)
        if cfg.dataset.fps!=expected_setup['contract']['fps'] or cfg.dataset.single_task!=expected_setup['contract']['task']:
            raise ValueError('Recorder FPS/task differs from the captured setup contract')
        if cfg.home_tolerance_pulses!=expected_setup['contract'].get('home_tolerance_pulses',20):
            raise ValueError('Recorder HOME tolerance differs from the captured setup contract')
    elif not getattr(cfg.robot,'mock',False):
        raise ValueError('Real recording requires setup_contract_file; use scripts/06_record.sh')
    robot=lr.make_robot_from_config(cfg.robot)
    teleop=lr.make_teleoperator_from_config(cfg.teleop)
    if teleop.name!='spiderpi_gamepad': raise ValueError('KIT5 recorder requires spiderpi_gamepad')
    if getattr(cfg.robot,'pipelined',False):raise ValueError('Recording needs acknowledged actions; pipelined mode is rollout-only')
    if expected_setup and dict(teleop.config.start_pulses or teleop.config.home)!=expected_setup['contract']['runtime']['home']:
        raise ValueError('Teleoperator HOME differs from the captured setup contract')
    tp,rp,op=lr.make_default_processors()
    features=lr.combine_feature_dicts(
        lr.aggregate_pipeline_dataset_features(pipeline=tp,initial_features=lr.create_initial_features(action=robot.action_features),use_videos=cfg.dataset.video),
        lr.aggregate_pipeline_dataset_features(pipeline=op,initial_features=lr.create_initial_features(observation=robot.observation_features),use_videos=cfg.dataset.video))
    def opener(resume):
        options=dict(root=cfg.dataset.root,batch_encoding_size=1,rgb_encoder=cfg.dataset.rgb_encoder,
                     depth_encoder=cfg.dataset.depth_encoder,encoder_threads=cfg.dataset.encoder_threads,
                     streaming_encoding=cfg.dataset.streaming_encoding,encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                     image_writer_processes=cfg.dataset.num_image_writer_processes,
                     image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera*len(robot.cameras))
        if resume:
            result=lr.LeRobotDataset.resume(cfg.dataset.repo_id,**options)
            lr.sanity_check_dataset_robot_compatibility(result,robot,cfg.dataset.fps,features)
        else:
            result=lr.LeRobotDataset.create(cfg.dataset.repo_id,cfg.dataset.fps,robot_type=robot.name,
                                           features=features,use_videos=cfg.dataset.video,**options)
        if expected_setup:
            from lerobot_robot_spiderpi.setup_contract import stamp_dataset
            stamp_dataset(cfg.dataset.root,expected_setup)
        return result
    path=Path(cfg.dataset.root)
    status=SessionStatus(cfg.status_path or str(path.parent/(path.name+'_session.json')))
    listener=session=None
    try:
        if cfg.display_data:
            lr.init_visualization(cfg.display_mode,session_name='KIT5 recording',ip=cfg.display_ip,port=cfg.display_port)
        teleop.connect();robot.connect()
        if expected_setup:
            from lerobot_robot_spiderpi.setup_contract import match_runtime
            match_runtime(expected_setup,getattr(robot,'last_header',{}).get('_setup'))
        if os.environ.get('KIT5_KEYBOARD_CONTROLS')=='1':
            listener,events=lr.init_keyboard_listener()
        else:
            # Pad only (SELECT/X/B). KIT5 2026-11-15: LeRobot's listener takes arrow keys from any window (Rerun
            # timeline!) and n/r/q typed into the recorder terminal; they ended or discarded episodes mid-task and
            # sent the arm HOME. KIT5_KEYBOARD_CONTROLS=1 restores the keyboard.
            listener,events=None,dict(exit_early=False,rerecord_episode=False,stop_recording=False)
            logging.info('Keyboard episode controls OFF: use the pad (SELECT start/save, X discard, B stop)')
        episode_events.attach(events,managed=True)
        loop_kwargs=dict(fps=cfg.dataset.fps,teleop_action_processor=tp,robot_action_processor=rp,
                         robot_observation_processor=op,single_task=cfg.dataset.single_task,
                         display_data=cfg.display_data,display_mode=cfg.display_mode,
                         display_compressed_images=cfg.display_compressed_images)
        session=RecorderSession(cfg,robot,teleop,opener,loop_kwargs,status,events)
        return session.run()
    except KeyboardInterrupt:
        dataset=session.dataset if session else None
        index=status.value.get('episode_index',dataset.num_episodes if dataset is not None else 0)
        if status.value.get('phase')=='SAVING':
            try: atomic_json(error_marker,dict(error='Interrupted while saving; inspect dataset before resuming',at=time.time()))
            except OSError: logging.exception('Cannot write error marker; save remains interrupted')
            status.emit('ERROR',index,'Saving was interrupted; check the dataset before trying again')
            raise RuntimeError('Save interrupted; dataset requires review')
        if dataset is not None and not dataset._is_finalized: dataset.clear_episode_buffer()
        status.emit('STOPPED',index,'Stopped; the episode being recorded was discarded, SAVED episodes are kept')
        return None
    except Exception as error:
        dataset=session.dataset if session else None
        if 'B pressed: stop session' in str(error):
            if dataset is not None and not dataset._is_finalized: dataset.clear_episode_buffer()
            status.emit('STOPPED',status.value.get('episode_index',0),
                        'B stopped the host; SAVED episodes are kept. Stop/restart the host before trying again')
            return None
        if dataset is not None:
            try: atomic_json(error_marker,dict(error=str(error),phase=status.value.get('phase'),at=time.time()))
            except OSError: logging.exception('Cannot write error marker; recording remains stopped')
            if not dataset._is_finalized:
                try: dataset.clear_episode_buffer()
                except Exception: logging.exception('Could not clear failed episode buffer')
        status.emit('ERROR',status.value.get('episode_index',dataset.num_episodes if dataset is not None else 0),
                    str(error)+'; the next episode does not start by itself')
        raise
    finally:
        try:
            if session and session.dataset is not None: session.dataset.finalize()
        finally:
            if robot.is_connected: robot.disconnect()
            if teleop.is_connected: teleop.disconnect()
            if listener is not None: listener.stop()
            episode_events.attach(None)
            if cfg.display_data: lr.shutdown_visualization(cfg.display_mode)
            status.close()


def main():
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    lr.register_third_party_plugins()
    record()
