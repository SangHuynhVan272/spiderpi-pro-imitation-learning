"""Offline integration check: virtual Pi pad + mock arm/camera -> real LeRobot dataset.

Uses loopback only. Outputs are software fixtures, never robot demonstrations.
Run with the KIT5 Python: tools/mock_pad_capture.py --out outputs/mock_pad_<unique-name>
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def write_input(path, *, button=None, y=0.):
    buttons = [0] * 12
    if button is not None:
        buttons[button] = 1
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'axes': [0., y, 0., 0.], 'buttons': buttons}))
    temp.replace(path)


def run_mock_host(args):
    from lerobot_robot_spiderpi import host
    from lerobot_robot_spiderpi.gamepad import PadState

    class FilePad:
        def __init__(self, _): self.state = PadState()
        def start(self): pass
        def close(self): pass
        def snapshot(self):
            data = json.loads(Path(args.input).read_text())
            self.state.update(name='SHANWAN software fixture', **data)
            return self.state.snapshot()

    host.PiGamepad = FilePad
    host.main(['--mock', '--gamepad', '--no-home', '--no-stand', '--duration-s=180',
               '--home=500,463,147,140,200', '--home-file='+str(Path(args.input).parent/'task_home.json'),
               '--width=160', '--height=120', '--max-loop-hz=30',
               f'--port-zmq-cmd={args.cmd}', f'--port-zmq-observations={args.obs}',
               f'--port-zmq-gamepad={args.pad}'])


def unused_ports():
    sockets = [socket.socket() for _ in range(3)]
    try:
        for sock in sockets: sock.bind(('127.0.0.1', 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets: sock.close()


def wait_log(path, text, process, timeout=30, start=0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        content = path.read_text(errors='replace') if path.exists() else ''
        if text in content[start:]: return len(content)
        if process.poll() is not None:
            raise RuntimeError(f'Process exited {process.returncode}; see {path}\n{content[-3500:]}')
        time.sleep(.05)
    raise TimeoutError(f'Timed out waiting for {text!r}; see {path}')


def run_capture(out):
    out.mkdir(parents=True, exist_ok=False)
    input_path = out / 'virtual_pad.json'
    (out/'task_home.json').write_text(json.dumps({'home':dict(zip(('base','shoulder','elbow','wrist','gripper'),(500,463,147,140,200))),'source':'software_mock'})+'\n')
    write_input(input_path)
    cmd, obs, pad = unused_ports()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               HF_LEROBOT_HOME=str(out / 'cache'), HF_HOME=str(out / 'hf_cache'),
               DISPLAY='', WAYLAND_DISPLAY='', PYTHONUNBUFFERED='1')
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    host_log, record_log = out / 'host.log', out / 'record.log'
    processes = []
    try:
        with host_log.open('w') as host_output, record_log.open('w') as record_output:
            server = subprocess.Popen([sys.executable, '-u', __file__, '--host', '--input', str(input_path),
                                       '--cmd', str(cmd), '--obs', str(obs), '--pad', str(pad)],
                                      stdout=host_output, stderr=subprocess.STDOUT, env=env)
            processes.append(server)
            wait_log(host_log, 'host ready', server)
            flags = ['--robot.type=spiderpi_arm_client', '--robot.remote_ip=127.0.0.1',
                     f'--robot.port_zmq_cmd={cmd}', f'--robot.port_zmq_observations={obs}', '--robot.id=mock_pad',
                     '--robot.cameras={arm: {type: opencv, index_or_path: 0, width: 160, height: 120, fps: 15}}',
                     '--teleop.type=spiderpi_gamepad', '--teleop.remote_ip=127.0.0.1',
                     '--teleop.home={base: 500, shoulder: 463, elbow: 147, wrist: 140, gripper: 200}',
                     '--teleop.start_pulses={base: 500, shoulder: 463, elbow: 147, wrist: 140, gripper: 200}',
                     f'--teleop.port_zmq_gamepad={pad}', '--teleop.button_profile=auto',
                     '--display_data=false', '--play_sounds=false', '--dataset.repo_id=local/software_mock_pad',
                     f'--dataset.root={out / "data"}', '--dataset.push_to_hub=false', '--dataset.fps=15',
                     '--dataset.num_episodes=2', '--dataset.episode_time_s=30', '--dataset.reset_time_s=30',
                     '--dataset.streaming_encoding=true', '--dataset.encoder_threads=2',
                     '--dataset.rgb_encoder.vcodec=h264', '--dataset.rgb_encoder.video_backend=pyav',
                     '--dataset.single_task=SOFTWARE MOCK: virtual pad capture, not a hardware demonstration']
            recorder = subprocess.Popen([sys.executable, '-u', '-m', 'lerobot_teleoperator_spiderpi.record', *flags],
                                        stdout=record_output, stderr=subprocess.STDOUT, env=env)
            processes.append(recorder)
            wait_log(record_log, '[READY] Luot 1', recorder)

            def press(index, hold=.16):
                write_input(input_path, button=index)
                time.sleep(hold)
                write_input(input_path)
                time.sleep(.16)

            mark=record_log.stat().st_size
            press(10)  # READY -> first attempt
            wait_log(record_log,'[RECORDING] Luot 1',recorder,start=mark)
            write_input(input_path, y=-.4)
            time.sleep(.5)
            mark = record_log.stat().st_size
            press(3)  # X: discard immediately, HOME, require a fresh SELECT
            wait_log(record_log, '[DISCARDED] Luot 1', recorder, start=mark)
            wait_log(record_log, '[READY] Luot 1', recorder, start=mark)
            mark=record_log.stat().st_size
            press(10)
            wait_log(record_log, '[RECORDING] Luot 1', recorder, start=mark)
            write_input(input_path, y=-.5)
            time.sleep(.6)
            press(9)  # close
            mark = record_log.stat().st_size
            press(10)  # finalize and read back before reporting SAVED
            wait_log(record_log, '[SAVING] Luot 1', recorder, start=mark)
            press(10)  # a tap while saving/homing must not start the next episode
            wait_log(record_log, '[SAVED] Luot 1', recorder, start=mark)
            wait_log(record_log, '[READY] Luot 2', recorder, start=mark)
            time.sleep(.5)
            assert '[RECORDING] Luot 2' not in record_log.read_text()[mark:]
            # Prove the accepted episode is independently readable before the session ends.
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            partial=LeRobotDataset('local/software_mock_pad',root=out/'data',video_backend='pyav')
            assert partial.num_episodes==1 and partial[0]['action'].numel()==5
            mark=record_log.stat().st_size
            write_input(input_path, y=.4)  # one SELECT per episode: the first stick motion at READY starts episode 1
            wait_log(record_log, '[RECORDING] Luot 2', recorder, start=mark)
            time.sleep(.6)
            press(7)  # open
            press(10)  # final episode also saves and returns HOME
            wait_log(record_log,'[DONE] Luot 2',recorder,start=mark)
            assert recorder.wait(timeout=30) == 0, record_log.read_text()[-3500:]
            # A new session resumes without overwriting accepted episodes; B discards its unfinished attempt.
            resume_flags=[value.replace('--dataset.num_episodes=2','--dataset.num_episodes=1') for value in flags]
            mark=record_log.stat().st_size
            resumed=subprocess.Popen([sys.executable,'-u','-m','lerobot_teleoperator_spiderpi.record',
                                      *resume_flags,'--resume=true'],stdout=record_output,stderr=subprocess.STDOUT,env=env)
            processes.append(resumed)
            wait_log(record_log,'[READY] Luot 3',resumed,start=mark)
            press(10)
            wait_log(record_log,'[RECORDING] Luot 3',resumed,start=mark)
            time.sleep(.4)
            press(1, hold=.8)  # B held (>= 0.5 s) stops; accepted episodes 0/1 must stay intact.
            wait_log(record_log,'[STOPPED] Luot 3',resumed,start=mark)
            assert resumed.wait(timeout=30)==0,record_log.read_text()[-3500:]
            assert not (out/'data/KIT5_CAPTURE_ERROR.json').exists()
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        dataset = LeRobotDataset('local/software_mock_pad', root=out / 'data', video_backend='pyav')
        info = json.loads((out / 'data/meta/info.json').read_text())
        assert info['total_episodes'] == 2
        sample = dataset[0]
        assert tuple(sample['observation.state'].shape) == (5,)
        assert tuple(sample['action'].shape) == (5,)
        assert tuple(sample['observation.images.arm'].shape) == (3, 120, 160)
        assert '[DISCARDED]' in record_log.read_text()
        report = dict(hardware=False, source='software_mock', total_episodes=2, total_frames=len(dataset),
                      select_start_end=True, stick_motion_started_episode_2=True, x_rejected_attempt=True, video_readback=True,
                      first_episode_readable_before_session_end=True, saving_tap_did_not_start_next=True,
                      final_episode_returned_home=True,
                      resumed_and_b_preserved_saved_episodes=True,
                      observation_shape=list(sample['observation.state'].shape),
                      action_shape=list(sample['action'].shape), image_shape=list(sample['observation.images.arm'].shape))
        (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        print('Software capture check passed:', out, flush=True)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--host', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--input')
    for name in ('cmd', 'obs', 'pad'): parser.add_argument('--' + name, type=int)
    args = parser.parse_args()
    if args.host:
        run_mock_host(args)
    elif args.out:
        run_capture(args.out.resolve())
    else:
        parser.error('--out must be a new directory for software fixtures')


if __name__ == '__main__':
    main()
