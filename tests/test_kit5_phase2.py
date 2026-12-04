"""KIT5 Phase 2 (2026-11-15): rest pose, gripper squeeze limit, COOLING flow, pitch schedule, one-SELECT recording,
boot pad first-move HOME and cooling, leg position readout. All on mocks; hardware checks are in SESSION_20261115."""
import csv
import importlib.util
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugins/lerobot_robot_spiderpi'))
sys.path.insert(0, str(ROOT / 'kit5_arm_act/pi'))
from lerobot_robot_spiderpi import hardware as hw
from lerobot_robot_spiderpi.hardware import JOINTS

LIMITS = {'base': (8, 987), 'shoulder': (34, 902), 'elbow': (10, 990), 'wrist': (49, 877), 'gripper': (99, 655)}
HOME = dict(zip(JOINTS, (489, 406, 281, 107, 307)))  # KIT5 HOME 15/11
REST = dict(base=500, shoulder=705, elbow=90, wrist=330, gripper=307)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self): self.t = 0.

    def __call__(self): return self.t


# ---------- rest pose, timed move, gripper squeeze (host side) ----------

def test_rest_pose_is_the_vendor_arm_pose_with_the_home_gripper_never_700():
    assert hw.rest_pose(HOME) == REST
    assert hw.rest_pose(HOME, dict(base=500, shoulder=760, elbow=180, wrist=250))['gripper'] == 307


def test_rest_pose_setting_home_vendor_or_pulses():
    assert hw.parse_rest('home', HOME) == HOME  # default since KIT5 15/11 afternoon
    assert hw.parse_rest('vendor', HOME) == REST and hw.parse_rest(None, HOME) == REST
    assert hw.parse_rest('500,760,180,250', HOME) == dict(base=500, shoulder=760, elbow=180, wrist=250, gripper=307)
    with pytest.raises(ValueError):
        hw.parse_rest('1,2', HOME)


def test_squeeze_limit_clamps_the_sent_gripper_but_the_acknowledged_action_keeps_the_command():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    clock = Clock()
    arm = hw.ArmController(bus, LIMITS, home=HOME, max_relative=1000, squeeze=hw.GripSqueeze(25, clock=clock))
    writes = []
    bus.write = lambda goals, seconds: writes.append(dict(goals))
    arm.present = dict(HOME, gripper=424.)  # jaws stopped on the block
    command = dict(HOME, gripper=655)  # operator: fully closed (R2)
    assert arm.send(command)['gripper'] == 655 and writes[-1]['gripper'] == 655  # not stalled yet
    clock.t += .4
    arm.present = dict(HOME, gripper=425.)  # still not moving
    acknowledged = arm.send(command)
    assert acknowledged['gripper'] == 655  # what LeRobot records = operator intent
    assert writes[-1]['gripper'] == 424 + 25  # what the servo is asked to do (from where the jaws stopped)
    n = len(writes)
    arm.send(command)
    assert len(writes) == n  # same clamp, no re-send
    for noise in (426., 422., 425.):  # feedback jitter while holding the block: no rewrite of the whole arm
        arm.present = dict(HOME, gripper=noise)
        arm.send(command)
    assert len(writes) == n
    arm.present = dict(HOME, gripper=430.)
    released = arm.send(dict(HOME, gripper=300))  # opening releases the clamp at once
    assert released['gripper'] == 300 and writes[-1]['gripper'] == 300


def test_squeeze_does_not_slow_a_free_closing_gripper():
    squeeze, clock = hw.GripSqueeze(25), Clock()
    squeeze.clock = clock
    for present in (300, 350, 400, 450):  # moving: never clamped
        assert squeeze.limit(655, present) == 655
        clock.t += .1
    assert hw.GripSqueeze(0).limit(655, 424) == 655  # 0 = off


def test_timed_move_is_coordinated_and_speed_capped():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    arm = hw.ArmController(bus, LIMITS, home=HOME, max_timed_speed=400)
    arm.observe()
    writes = []
    bus.write = lambda goals, seconds: writes.append((dict(goals), seconds))
    arm.present = dict(HOME)
    goals = arm.move_to(REST, 0.2)
    assert goals == REST and writes[-1][0] == REST
    assert writes[-1][1] == pytest.approx(299 / 400)  # shoulder 406 -> 705 at <= 400 pulses/s
    assert arm.last_goal == REST and arm.send(REST) == REST and len(writes) == 1  # no re-send after the move


# ---------- thermal guard + cooling flow ----------

def temps_bus(temps):
    bus = hw.ArmBus(mock=True)
    bus.connect()
    bus.board.bus_servo_read_temp = lambda sid: [temps[sid]]
    return bus


def cycle(guard, bus, clock, n=23):
    for _ in range(n):
        guard.poll(bus)
        clock.t += .2


def test_thermal_guard_rest_then_cool_enough_needs_fresh_readings_of_every_servo():
    temps = {sid: 40 for sid in list(range(1, 19)) + [21, 22, 23, 24, 25]}
    bus, clock = temps_bus(temps), Clock()
    guard = hw.ThermalGuard(warn_c=65, stop_c=82, clock=clock, watch_legs=True, rest_c=75)
    temps[6] = 76
    cycle(guard, bus, clock)
    assert guard.hot == ('leg6', 6, 76) and guard.fault is None  # rest, not a latched stop
    since = clock.t
    assert not guard.cool_enough(since)
    temps.update({6: 56, 22: 49})
    cycle(guard, bus, clock)
    assert guard.group_cool('arm', since) and not guard.group_cool('legs', since)  # legs resume at <= 55
    temps[6] = 55
    cycle(guard, bus, clock)
    assert guard.cool_enough(since)
    temps[22] = 83
    cycle(guard, bus, clock)
    assert guard.fault and '22' in guard.fault  # last-resort stop still latches


def test_cooling_flow_rest_sit_unload_wait_stand_home_and_logs_the_cooling_times(tmp_path):
    temps = {sid: 40 for sid in list(range(1, 19)) + [21, 22, 23, 24, 25]}
    bus, clock = temps_bus(temps), Clock()
    guard = hw.ThermalGuard(65, 82, clock=clock, watch_legs=True, rest_c=75, resume_arm_c=50, resume_leg_c=55)
    moves, unloads = [], []
    arm = NS(move_to=lambda pose, s: moves.append(dict(pose)), unload=lambda: unloads.append(1))
    legs = hw.MockLegs()
    log = tmp_path / 'cooling_log.csv'
    flow = hw.CoolingFlow(guard, arm, legs, REST, HOME, clock=clock, log_path=log)

    def run(seconds):
        end = clock.t + seconds
        while clock.t < end:
            flow.update(bus)
            clock.t += .05

    run(5)
    assert flow.state == 'ok' and not moves
    temps[22] = 76  # shoulder at the rest temperature; legs warm too
    temps.update({sid: 60 for sid in range(1, 19)})
    run(1)
    assert moves == [REST] and flow.state in ('to_rest', 'sitting')
    run(3)
    assert legs.actions == ['sit', 'unload'] and flow.state == 'cooling' and not unloads  # arm held by default
    assert flow.detail()['trigger'] == 'shoulder=76C'
    temps[22] = 48  # arm cools first
    run(10)
    assert flow.state == 'cooling' and flow.arm_cool_at is not None and flow.legs_cool_at is None
    temps.update({sid: 54 for sid in range(1, 19)})
    run(10)
    assert legs.actions == ['sit', 'unload', 'stand'] and moves == [REST, HOME]
    run(3)
    assert flow.state == 'ok' and guard.hot is None
    rows = list(csv.DictReader(log.open()))
    assert len(rows) == 1 and rows[0]['trigger'] == 'shoulder=76C' and float(rows[0]['total_s']) > 0
    assert float(rows[0]['arm_cool_s']) <= float(rows[0]['legs_cool_s'])


def test_cooling_flow_can_unload_the_arm_when_chosen():
    temps = {21: 40, 22: 80, 23: 40, 24: 40, 25: 40}
    bus, clock = temps_bus(temps), Clock()
    guard = hw.ThermalGuard(65, 82, clock=clock, rest_c=75)
    unloads = []
    arm = NS(move_to=lambda pose, s: None, unload=lambda: unloads.append(1))
    flow = hw.CoolingFlow(guard, arm, None, REST, HOME, arm_unload=True, clock=clock)
    for _ in range(100):
        flow.update(bus)
        clock.t += .05
    assert flow.state == 'cooling' and unloads == [1]


def test_box_cooling_reports_temperatures_unloads_and_returns_only_after_all_arm_cool(tmp_path):
    import json
    temps = {21: 40, 22: 76, 23: 40, 24: 40, 25: 40}
    bus, clock = temps_bus(temps), Clock()
    guard = hw.ThermalGuard(65, 82, clock=clock, rest_c=75)
    moves, unloads = [], []
    arm = NS(move_to=lambda pose, s: moves.append((dict(pose), s)), unload=lambda: unloads.append(1))
    log = tmp_path / 'cooling_log.csv'
    flow = hw.CoolingFlow(guard, arm, None, REST, HOME, arm_unload=True, clock=clock, log_path=log)

    def run(seconds):
        end = clock.t + seconds
        while clock.t < end:
            flow.update(bus)
            clock.t += .05

    run(6)
    status = json.loads(log.with_suffix('.status.json').read_text())
    assert status['state'] == 'cooling' and status['arm_unloaded']
    assert status['temperature_c']['shoulder'] == 76
    assert set(status['read_age_s']) == set(JOINTS)
    assert unloads == [1] and moves == [(REST, 1.5)]
    temps[22] = 51
    run(6)
    assert flow.state == 'cooling' and len(moves) == 1  # one joint over 50 prevents HOME
    temps[22] = 50
    run(6)
    assert flow.state == 'ok' and moves == [(REST, 1.5), (HOME, 2.0)]
    assert json.loads(log.with_suffix('.status.json').read_text())['state'] == 'ok'
    row = list(csv.DictReader(log.open()))[0]
    assert row['arm_unloaded'] == '1' and row['legs_sat'] == '0'


# ---------- PC client: timed move, beep, host state ----------

def test_client_sends_move_time_and_one_beep_with_the_next_command():
    pytest.importorskip('lerobot')
    import json
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    client = SpiderPiArmClient.__new__(SpiderPiArmClient)
    sent = []
    client._connected, client.command_prefix, client.command_number = True, 'p', 0
    client.config = NS(action_timeout_s=.5, pipelined=False)
    client.last_header = {}
    client.cmd_socket = NS(send_string=lambda text: sent.append(json.loads(text)))

    def receive(_):
        client.last_header = dict(_command_id=sent[-1]['_command_id'], _sent={f'{j}.pos': 1 for j in JOINTS},
                                  _state='cooling', _cooling=dict(state='cooling', trigger='leg6=76C'), _hottest='leg6=76C')
        return True
    client._receive = receive
    client.cooling_aware = True  # the KIT5 recorder handles COOLING itself
    action = {f'{j}.pos': float(HOME[j]) for j in JOINTS}
    client.beep_next(1)
    client.move_to(action, 1.5)
    assert sent[-1]['_move_s'] == 1.5 and sent[-1]['_beep'] == 1
    client.send_action(action)
    assert '_beep' not in sent[-1] and '_move_s' not in sent[-1]
    assert client.host_state == 'cooling' and client.host_detail['trigger'] == 'leg6=76C'
    client.cooling_aware = False  # lr rollout / teleoperate: stop instead of fighting the rest move
    from lerobot.utils.errors import DeviceNotConnectedError
    with pytest.raises(DeviceNotConnectedError, match='COOLING'):
        client.send_action(action)


# ---------- pitch schedule (teleop side) ----------

def make_integrator(**kw):
    ik = load('kit5_arm_ik_phase2', 'plugins/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py')
    home = dict(HOME)
    pitch = ik.forward(home)[3]
    workspace = {'x': [-20., 20.], 'y': [4., 38.], 'z': [-10., 40.]}
    args = dict(geo=ik.ArmGeometry(), pitch=pitch, pitch_range=(pitch, pitch), linear_speed=6., start_pulses=home,
                tilt_range=(-90., -10.), pitch_speed=30., pitch_schedule=(22., 33., -35.), pitch_tau=.3)
    args.update(kw)
    return ik, ik.CartesianIntegrator(None, None, LIMITS, workspace, **args), pitch


def test_pitch_schedule_keeps_home_still_and_slants_the_gripper_when_reaching_far():
    ik, cart, home_pitch = make_integrator()
    first = cart.step({}, .05)
    for _ in range(40):
        assert cart.step({}, .05) == first  # HOME (r 20.3 < r_near 22) does not drift: no idle retargets
    for _ in range(400):  # stick forward 20 s at 6 cm/s, as far as reachable
        cart.step({'y': 1.}, .05)
    x, y, z, pitch = ik.forward(cart.joints)
    assert y > 28 and pitch > home_pitch + 15  # far: slanted, as the operator did by hand in b ep1/ep3/ep4
    settled = cart.step({}, .05)
    for _ in range(40):
        last = cart.step({}, .05)
    assert all(abs(last[k] - settled[k]) < 3 for k in last)
    for _ in range(80):
        assert cart.step({}, .05) == last  # converged: no endless tiny retargets


def test_pitch_offset_from_y_a_adds_to_the_schedule_and_resets_at_home():
    ik, cart, home_pitch = make_integrator()
    for _ in range(10):
        cart.step({'pitch': 1.}, .05)  # Y held 0.5 s
    assert cart.pitch_offset == pytest.approx(15, abs=.1) and cart.pitch > home_pitch + 5
    cart.reset()
    assert cart.pitch_offset == 0 and cart.pitch == home_pitch


def test_pitch_schedule_can_be_switched_off():
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import SpiderPiGamepad, SpiderPiGamepadConfig
    on = SpiderPiGamepad(SpiderPiGamepadConfig(start_pulses=HOME))
    off = SpiderPiGamepad(SpiderPiGamepadConfig(start_pulses=HOME, pitch_schedule_enabled=False))
    assert on.cartesian.pitch_schedule == (22., 33., -35.) and off.cartesian.pitch_schedule is None


# ---------- recorder: one SELECT per episode, auto start, idle rest, cooling ----------

class Pad:
    def __init__(self): self.axes, self.buttons, self.hat = [0.] * 4, set(), (0, 0)
    def get_axis(self, i): return self.axes[i]
    def get_numhats(self): return 1
    def get_hat(self, i): return self.hat
    def get_button(self, i): return int(i in self.buttons)


class Robot:
    def __init__(self):
        self.pos, self.host_state, self.moves, self.beeps, self.obs_hook = dict(HOME), 'ok', [], 0, None
        self.host_detail = dict(state='cooling', hottest='leg6=76C', trigger='leg6=76C', cooling_s=1.)

    def get_observation(self):
        if self.obs_hook: self.obs_hook()
        return {f'{j}.pos': float(v) for j, v in self.pos.items()}

    def send_action(self, action):
        if self.host_state == 'ok':
            self.pos = {j: action[f'{j}.pos'] for j in JOINTS}
        return action

    def move_to(self, action, seconds):
        self.moves.append({j: int(action[f'{j}.pos']) for j in JOINTS})
        self.pos = {j: action[f'{j}.pos'] for j in JOINTS}
        return action

    def beep_next(self, n=1): self.beeps += n


class Teleop:
    def __init__(self, hook=None):
        self.joystick, self.hook, self.calls = Pad(), hook, 0
        self.config = NS(start_pulses=dict(HOME), home=dict(HOME), deadzone=.15, tilt_up_button=0, tilt_down_button=2)
        self.buttons = dict(open=5, close=7, slow=4, home=9, done=8, redo=3, stop=1)
        self.integrator = NS(home=None, reset=lambda: None)
        self.cartesian, self.home_next, self.last_time = None, False, None

    def get_action(self):
        self.calls += 1
        assert self.calls < 5000, 'recorder loop did not finish'
        if self.hook: self.hook(self)
        return {}


@pytest.fixture
def recorder():
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import episode_events
    from lerobot_teleoperator_spiderpi import record_session as session
    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    episode_events.attach(events, managed=True)

    def make(teleop, robot, statuses, on_status=None, **cfg):
        options = dict(resume=False, dataset=NS(fps=200, num_episodes=2, episode_time_s=3600), home_timeout_s=5.,
                       home_tolerance_pulses=20., auto_start=True, ready_idle_rest_s=0., rest_pose=None,
                       rest_move_s=1.5, home_settle_s=.02, display_data=False)
        options.update(cfg)

        def emit(phase, index, message, **values):
            statuses.append(phase)
            if on_status: on_status(phase)
        return session.RecorderSession(NS(**options), robot, teleop, None, {}, NS(emit=emit), events)
    yield NS(make=make, events=events, session=session, episode_events=episode_events)
    episode_events.attach(None)


def test_ready_starts_on_the_first_stick_motion_with_a_beep_and_moves_in_the_first_frame(recorder):
    statuses, robot, teleop = [], Robot(), Teleop()
    run = recorder.make(teleop, robot, statuses,
                        on_status=lambda p: p == 'READY' and teleop.joystick.axes.__setitem__(1, -.8))
    t0 = time.monotonic()
    run.home_and_ready(0)
    assert statuses == ['HOMING', 'PREPARING', 'READY'] and robot.beeps == 1
    assert teleop.last_time is not None and t0 < teleop.last_time < time.monotonic()  # first frame gets one period


def test_stick_noise_inside_the_deadzone_does_not_start_and_x_in_ready_is_harmless(recorder):
    statuses, robot, ready_polls = [], Robot(), [0]

    def hook(teleop):
        if statuses[-1:] == ['READY']:
            ready_polls[0] += 1
            teleop.joystick.axes = [.1, -.12, .05, .14]  # drift inside the 0.15 deadzone
            if ready_polls[0] == 30:
                assert not recorder.episode_events.redo_episode()  # X in READY: no discard, no start
            if ready_polls[0] == 60:
                assert recorder.episode_events.end_phase()  # then SELECT starts by hand
            assert ready_polls[0] < 500, 'READY never ended'
        assert teleop.calls < 5000, 'recorder loop did not finish'
    teleop = Teleop(hook)
    run = recorder.make(teleop, robot, statuses)
    run.home_and_ready(0)
    assert ready_polls[0] == 60 and statuses[-1] == 'READY' and robot.moves == [HOME]  # only the timed HOMING
    assert teleop.last_time is None  # started by SELECT, not by a motion


def test_idle_ready_goes_to_rest_then_first_motion_homes_settles_beeps_and_records(recorder):
    statuses, robot, teleop = [], Robot(), Teleop()

    def on_status(phase):
        if phase == 'RESTING':
            teleop.joystick.buttons = {7}  # R2 while resting: brings the arm back first, not recorded
    run = recorder.make(teleop, robot, statuses, on_status=on_status, ready_idle_rest_s=.05)
    run.home_and_ready(0)
    assert robot.moves == [HOME, REST, HOME]  # HOMING, idle rest (gripper keeps the HOME opening), back HOME
    assert statuses[-3:] == ['READY', 'RESTING', 'HOMING'] and robot.beeps == 1
    assert robot.pos == {j: float(v) for j, v in HOME.items()}


def test_one_select_saves_and_the_next_episode_starts_on_stick_motion(recorder, monkeypatch):
    statuses, robot = [], Robot()
    teleop = Teleop()
    session = recorder.session
    saved = []
    dataset = NS(num_episodes=0, writer=NS(_streaming_encoder=None, episode_buffer={'size': 30}))

    def record_loop(**kwargs):
        assert statuses[-1] == 'RECORDING'
        teleop.joystick.axes = [0.] * 4  # operator lets go, then presses SELECT once
        recorder.events.update(decision='save', exit_early=True)

    def checkpoint(ds, index, frames):
        saved.append(index)
        ds.num_episodes += 1
        return 'data/x'
    monkeypatch.setattr(session, '_record_loop_with_sent_targets', record_loop)
    monkeypatch.setattr(session, 'checkpoint', checkpoint)
    run = recorder.make(teleop, robot, statuses,
                        on_status=lambda p: p == 'READY' and teleop.joystick.axes.__setitem__(0, .9))
    run.opener = lambda resume: dataset
    run.run()
    assert saved == [0, 1] and statuses.count('READY') == 2 and robot.beeps == 2  # no SELECT needed to start
    assert statuses.count('SAVED') == 2 and 'REVIEW' not in statuses


def test_host_cooling_discards_the_episode_in_progress_and_waits_until_ready(recorder, monkeypatch):
    statuses, robot = [], Robot()
    teleop = Teleop()
    session = recorder.session
    cleared, saved, loops = [], [], []
    dataset = NS(num_episodes=0, writer=NS(_streaming_encoder=None, episode_buffer={'size': 40}),
                 clear_episode_buffer=lambda: cleared.append(1))

    def record_loop(**kwargs):
        loops.append(1)
        teleop.joystick.axes = [0.] * 4
        if len(loops) == 1:  # a servo reaches 75 C mid-episode
            robot.host_state = 'cooling'
            recorder.events.update(decision='cooling', exit_early=True)
            countdown = iter(range(20))
            robot.obs_hook = lambda: next(countdown, None) is None and setattr(robot, 'host_state', 'ok')
        else:
            recorder.events.update(decision='save', exit_early=True)

    def checkpoint(ds, index, frames):
        saved.append(index)
        ds.num_episodes += 1
        return 'data/x'
    monkeypatch.setattr(session, '_record_loop_with_sent_targets', record_loop)
    monkeypatch.setattr(session, 'checkpoint', checkpoint)
    run = recorder.make(teleop, robot, statuses,
                        on_status=lambda p: p == 'READY' and teleop.joystick.axes.__setitem__(1, -1.),
                        dataset=NS(fps=200, num_episodes=1, episode_time_s=3600))
    run.opener = lambda resume: dataset
    run.run()
    assert cleared == [1] and saved == [0]  # the hot episode was discarded, the next one (same index) saved
    i = statuses.index('DISCARDED')
    assert statuses[i:i + 3] == ['DISCARDED', 'COOLING', 'COOLED'] and statuses.count('READY') == 2


def test_record_loop_ends_the_episode_when_the_host_starts_cooling(monkeypatch):
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import record

    robot = NS(host_state='ok')
    robot.send_action = lambda a: (setattr(robot, 'host_state', 'cooling'), a)[1]
    events = dict(exit_early=False, decision=None)

    def fake_loop(**kwargs):
        kwargs['robot'].send_action({'x': 1})
    monkeypatch.setattr(record, '_record_loop', fake_loop)
    record._record_loop_with_sent_targets(robot=robot, dataset=NS(), events=events)
    assert events == dict(exit_early=True, decision='cooling')


# ---------- boot pad: first move HOME, cooling exit, cool_down ----------

service = load('kit5_pad_service_phase2', 'kit5_arm_act/pi/kit5_pad_service.py')


def scripted_pad(script):
    from lerobot_robot_spiderpi.gamepad import PadState

    class ScriptPad:
        def __init__(self):
            self.state, self.stop = PadState(), threading.Event()

        def start(self):
            self.t0 = time.monotonic()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            while not self.state.snapshot()['connected']: time.sleep(.001)

        def _loop(self):
            while not self.stop.is_set():
                elapsed, total, entry = time.monotonic() - self.t0, 0., script[-1]
                for item in script:
                    total += item[0]
                    if elapsed < total:
                        entry = item
                        break
                _, axes, pressed = entry
                buttons = [0] * 13
                for b in pressed: buttons[b] = 1
                self.state.update(name='USB WirelessGamepad', axes=axes, buttons=buttons, hats=[(0, 0)])
                self.stop.wait(.005)

        def snapshot(self): return self.state.snapshot()

        def close(self): self.stop.set(); self.thread.join(1)
    return ScriptPad()


def boot_bus(pose):
    bus = hw.ArmBus(mock=True)
    bus.connect()
    bus.board.positions.update({21 + i: float(pose[j]) for i, j in enumerate(JOINTS)})
    bus.board.goals = dict(bus.board.positions)
    bus.board.buf_write = lambda *a, **k: None
    sent, original = [], bus.board.bus_servo_set_position
    bus.board.bus_servo_set_position = lambda d, p: (sent.append((d, {s: v for s, v in p})), original(d, p))
    return bus, sent


class SnapPad:
    """Deterministic pad for xyz_mode: one scripted snapshot per call (the last one holds)."""

    def __init__(self, frames, name='USB WirelessGamepad'):
        self.frames, self.i, self.name = frames, 0, name

    def snapshot(self):
        axes, pressed, presses = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        buttons = [0] * 13
        for b in pressed: buttons[b] = 1
        counts = [0] * 13
        for b, n in presses.items(): counts[b] = n
        return dict(connected=True, name=self.name, axes=list(axes), buttons=buttons, presses=counts, hats=[(0, 0)])


class FakeArm:
    def __init__(self, pose, limits):
        self.pose, self.limits, self.sends, self.moves, self.holds = dict(pose), limits, [], [], 0

    def observe(self): return dict(self.pose)
    def hold(self): self.holds += 1
    def send(self, targets): self.sends.append(dict(targets)); return targets
    def move_to(self, pose, seconds): self.moves.append((dict(pose), seconds)); self.pose = dict(pose)


def run_xyz(frames, pose, limits, ticks, **kw):
    import pad_test_kit5
    kin = pad_test_kit5.load_kinematics()
    clock, beeps = Clock(), []
    arm = FakeArm(pose, limits)
    pad = SnapPad(frames + [([0.] * 4, [], {12: 1})])  # MODE ends the run after the script
    args = NS(linear_speed=None, fps=15., transit_s=1.5, idle_rest_s=kw.pop('idle_rest_s', 0.))
    n = [0]

    def sleep(seconds):
        clock.t += 1 / 15
        n[0] += 1
    reason = service.xyz_mode(pad, arm, kin, HOME, REST, args, mode_button=12, beep_fn=beeps.append, clock=clock,
                              sleep=sleep, **kw)
    return reason, arm, beeps, kin


def test_boot_xyz_mode_gives_the_same_joint_targets_as_the_recording_teleop():
    """Practice transfers to recording: same IK, speed, pitch schedule, Y/A and stick mapping (shared code)."""
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import SpiderPiGamepad, SpiderPiGamepadConfig
    from lerobot_teleoperator_spiderpi.teleop import load_limits
    stick = [0.3, -1., 0., -0.4]  # forward, a little right and down
    # entry snapshot + one neutral tick (the mode waits for centred sticks once), then the scripted input
    frames = [([0.] * 4, [], {})] * 2 + [(stick, [], {})] * 40 + [(stick, [0], {})] * 10 + [([0.] * 4, [7], {})] * 5
    teleop = SpiderPiGamepad(SpiderPiGamepadConfig(start_pulses=HOME, button_profile='auto'))
    reason, arm, _, kin = run_xyz(frames, HOME, load_limits(teleop.config), len(frames))
    assert reason == 'mode switch' and arm.sends

    class Joy:  # the recording teleop reads the same pad values
        def __init__(self): self.axes, self.pressed = [0.] * 4, set()
        def get_axis(self, i): return self.axes[i]
        def get_button(self, i): return int(i in self.pressed)
        def get_numhats(self): return 1
        def get_hat(self, i): return (0, 0)
        def get_name(self): return 'USB WirelessGamepad'
    joy = Joy()
    teleop.joystick, teleop.pygame = joy, NS(event=NS(pump=lambda: None))
    teleop._configure_buttons()
    expected = []
    for axes, pressed, _ in frames[2:]:
        joy.axes, joy.pressed = list(axes), set(pressed)
        rates, _, slow = teleop._read()
        action = teleop.cartesian.step(rates, 1 / 15, slow=slow)
        expected.append({j: action[j + '.pos'] for j in JOINTS})
    assert len(arm.sends) == len(expected) and arm.sends == expected
    assert kin.TELEOP_DEFAULTS['linear_speed'] == teleop.config.linear_speed == 9.0


def test_boot_xyz_first_motion_from_rest_goes_home_with_a_beep_and_ignores_the_pad_meanwhile():
    frames = [([0.] * 4, [], {})] * 2 + [([0., -1., 0., 0.], [], {})] * 30
    reason, arm, beeps, _ = run_xyz(frames, REST, LIMITS, 0)
    assert reason == 'mode switch' and beeps == [1]
    assert arm.moves == [(HOME, 1.5)]
    # transit 1.5 s + settle 1 s at 15 Hz = ~38 ticks: the stick held during it sent nothing
    assert arm.sends == []


def test_boot_xyz_idle_goes_to_rest_and_cooling_or_a_pc_claim_ends_the_mode():
    frames = [([0.] * 4, [], {})] * 300  # 20 s idle at 15 Hz
    reason, arm, _, _ = run_xyz(frames, HOME, LIMITS, 0, idle_rest_s=15.)
    assert arm.moves == [(REST, 1.5)]
    import pad_test_kit5  # REST_POSE=home: idle has nothing to move
    arm = FakeArm(HOME, LIMITS)
    clock = Clock()
    service.xyz_mode(SnapPad(frames + [([0.] * 4, [], {12: 1})]), arm, pad_test_kit5.load_kinematics(), HOME, dict(HOME),
                     NS(linear_speed=None, fps=15., transit_s=1.5, idle_rest_s=15.), mode_button=12, clock=clock,
                     sleep=lambda s: setattr(clock, 't', clock.t + 1 / 15))
    assert arm.moves == []
    checks = iter([None] * 5 + ['cooling: leg6'])
    reason, arm, _, _ = run_xyz(frames, HOME, LIMITS, 0, interrupt=lambda: next(checks))
    assert reason == 'cooling: leg6' and arm.holds == 1
    reason, _, _, _ = run_xyz(frames, HOME, LIMITS, 0, interrupt=lambda: 'pc claim')
    assert reason == 'pc claim'


# ---------- PC <-> boot pad hand-off (BusClaim), both directions ----------

def other_process():
    import subprocess
    return subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])


def wait_for(condition, timeout=10.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition(): return True
        time.sleep(.02)
    return False


def test_bus_claim_without_a_boot_pad_does_not_wait_and_stale_claims_lapse(tmp_path):
    pc = hw.BusClaim(tmp_path)
    assert pc.acquire() is False  # no boot pad alive: open the port at once
    pad = hw.BusClaim(tmp_path)
    pad.pid = -1  # another process
    proc = other_process()
    pc.pid = proc.pid
    pc._write(pc.claim, dict(pid=proc.pid))
    assert pad.claimed_by() == proc.pid
    proc.kill(); proc.wait()  # the PC program crashed
    assert pad.claimed_by() is None and not pc.claim.exists()


def test_boot_pad_hands_the_bus_to_a_pc_host_and_takes_it_back_when_it_exits_or_dies(tmp_path, monkeypatch):
    """Both directions with mocks: no re-stand, arm held where it is, port closed while the PC program runs."""
    from lerobot_robot_spiderpi.home import save_home
    save_home(tmp_path, HOME)
    bus, sent = boot_bus(HOME)
    stood, beeps, stop = [], [], threading.Event()

    class IK:
        initial_pos = [[0, 0, -100]] * 6
        def stand(self, *a, **k): stood.append(1)
        def __getattr__(self, name): return lambda *a, **k: None
    bus.board.set_buzzer = lambda *a: beeps.append(a[-1])
    original_connect = bus.connect

    def connect():  # a reopened mock board must keep the buzzer probe
        original_connect()
        bus.board.set_buzzer = lambda *a: beeps.append(a[-1])
    bus.connect = connect
    modes, homes = [], []

    def xyz(pad, arm, kin, home, rest, args, mode_button, interrupt, beep_fn, **k):
        modes.append('xyz')
        homes.append(dict(home))
        while not stop.is_set():
            reason = interrupt()
            if reason: return reason
            time.sleep(.01)
        return 'Stopped by signal'
    monkeypatch.setattr(service, 'xyz_mode', xyz)
    pad_claim = hw.BusClaim(tmp_path)
    pad = scripted_pad([(60., [0.] * 4, [])])
    thread = threading.Thread(target=service.main, kwargs=dict(
        argv=['--runtime-dir', str(tmp_path), '--calibration-file', str(tmp_path / 'none.json')],
        pad_factory=lambda: pad, bus=bus, ik=IK(), agc=NS(), run_xyz=lambda *a, **k: 'Stopped by signal',
        flag=tmp_path / 'stood', should_stop=stop.is_set, claim=pad_claim, kin=NS()), daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: (pad_claim._read(pad_claim.alive) or {}).get('state') == 'driving' and modes == ['xyz'])
        assert stood == [1] and modes == ['xyz']
        # PC host starts (05_teleop / 06_record / 09_eval_trial): it claims the bus.
        host = other_process()
        pc = hw.BusClaim(tmp_path)
        pc.pid = host.pid
        assert pc.acquire() is True  # answered: the boot pad released the bus
        assert not bus.connected  # port closed for the PC program
        assert (pc._read(pc.alive) or {}).get('state') == 'released'
        n_sent = len(sent)
        time.sleep(.2)
        assert len(sent) == n_sent  # nothing commanded while the PC owns the bus
        new_home = dict(base=498, shoulder=657, elbow=75, wrist=110, gripper=307)  # 03_home.sh --set, KIT5 15/11
        save_home(tmp_path, new_home)
        # Direction 2a: the host exits normally (04_start_host.sh --stop, B, idle exit) -> boot pad resumes.
        pc.release()
        assert wait_for(lambda: bus.connected and modes == ['xyz', 'xyz'])
        assert stood == [1]  # no re-stand
        assert homes == [HOME, new_home]  # the HOME set by the PC session is used at once
        # Direction 2b: a host that crashes (or the PC cable is pulled and it is killed) also gives the bus back.
        assert pc.acquire() is True and not bus.connected
        host.kill(); host.wait()
        assert wait_for(lambda: bus.connected and modes == ['xyz', 'xyz', 'xyz'])
        assert stood == [1]
    finally:
        stop.set()
        thread.join(5)
    assert not pad_claim.alive.exists()  # withdrawn at exit: a PC program never waits for a dead boot pad


def test_vendor_mode_check_and_pause_leave_the_boot_pad_alone_without_sudo(monkeypatch, capsys):
    mode = load('kit5_vendor_mode_phase2', 'kit5_arm_act/pi/vendor_mode.py')
    calls = []
    states = {'joystick.service': dict(ActiveState='inactive', UnitFileState='disabled'),
              'spiderpi.service': dict(ActiveState='inactive', UnitFileState='disabled'),
              'kit5-pad.service': dict(ActiveState='active', UnitFileState='enabled')}
    monkeypatch.setattr(mode, 'status', lambda name: states[name])
    monkeypatch.setattr(mode.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(mode, 'STATE', Path('/nonexistent/kit5_state.json'))
    for verb in ('check', 'pause'):
        monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', verb])
        mode.main()  # no SystemExit: boot-kit5 is the normal state
    assert calls == []  # no sudo, no systemctl stop, no 90 s wait
    states['joystick.service']['ActiveState'] = 'active'  # robot booted with --boot-vendor
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'check'])
    with pytest.raises(SystemExit):
        mode.main()


def test_boot_pad_cool_down_runs_the_whole_flow_and_beeps(monkeypatch):
    temps = {sid: 40 for sid in list(range(1, 19)) + [21, 22, 23, 24, 25]}
    temps[5] = 77
    bus, clock = temps_bus(temps), Clock()
    guard = hw.ThermalGuard(65, 82, clock=clock, watch_legs=True, rest_c=75)
    for _ in range(23):
        guard.poll(bus)
        clock.t += .2
    assert guard.hot
    moves, legs, beeps = [], hw.MockLegs(), []
    arm = NS(move_to=lambda pose, s: moves.append(pose), unload=lambda: None)
    flow = hw.CoolingFlow(guard, arm, legs, REST, HOME, clock=clock)
    bus.board.set_buzzer = lambda *a: beeps.append(a[-1])

    def sleep(s):
        clock.t += s
        if flow.state == 'cooling':
            temps[5] = 50
    monkeypatch.setattr(service.time, 'sleep', sleep)
    service.cool_down(bus, flow, lambda: clock.t > 600, bus.board)
    assert moves == [REST, HOME] and legs.actions == ['sit', 'unload', 'stand'] and flow.state == 'ok'
    assert beeps == [1]


# ---------- servo_health: leg position vs standing target ----------

def test_leg_report_marks_servos_far_from_the_stand_target_and_sends_nothing():
    health = load('kit5_servo_health_phase2', 'kit5_arm_act/pi/servo_health.py')

    class FakeIK:
        initial_pos = [[0, 0, -100]] * 6

        def __init__(self, board): self.board = board

        def stand(self, pose, t=0):
            self.board.bus_servo_set_position(t / 1000, [[sid, 500] for sid in range(1, 19)])
    targets = health.stand_targets(FakeIK)
    assert targets == {sid: 500 for sid in range(1, 19)}
    lines = health.leg_report({**{sid: 500 for sid in range(1, 19)}, 5: 530, 6: 470}, targets, 15)
    assert 'carries load' in lines[4] and 'carries load' in lines[5] and 'carries load' not in lines[0]
    assert health.stand_targets(lambda board: (_ for _ in ()).throw(ImportError('no kinematics'))) == {}


# ---------- mock host process: rollout during COOLING, idle exit ----------

HOST_SCRIPT = r'''
import sys, os
sys.path.insert(0, sys.argv[1])
from lerobot_robot_spiderpi import hardware, host
hot = float(os.environ.get('KIT5_TEST_SHOULDER_C', '30'))
hardware.MockBoard.bus_servo_read_temp = lambda self, sid: [hot if sid == 22 else 30]
host.main(sys.argv[2:])
'''


def start_mock_host(tmp_path, *extra, shoulder_c=30):
    import socket
    import subprocess
    # Port reservation and subprocess bind cannot be atomic. Retry only the
    # documented EADDRINUSE race; preserve real host failures for the assertion.
    for attempt in range(3):
        sockets = [socket.socket() for _ in range(2)]
        for sock in sockets: sock.bind(('127.0.0.1', 0))
        cmd, obs = (sock.getsockname()[1] for sock in sockets)
        for sock in sockets: sock.close()
        env = dict(os.environ, KIT5_TEST_SHOULDER_C=str(shoulder_c), PYTHONUNBUFFERED='1')
        with (tmp_path / 'host.log').open('w') as log:
            proc = subprocess.Popen([sys.executable, '-c', HOST_SCRIPT, str(ROOT / 'plugins/lerobot_robot_spiderpi'),
                                     '--mock', '--no-home', '--width=160', '--height=120', '--cameras=arm=0',
                                     f'--port-zmq-cmd={cmd}', f'--port-zmq-observations={obs}', '--cooling-log',
                                     str(tmp_path / 'cooling.csv'), *extra], stdout=log, stderr=subprocess.STDOUT, env=env)
        assert wait_for(lambda: 'host ready' in (tmp_path / 'host.log').read_text() or proc.poll() is not None, 20)
        if proc.poll() is not None and 'Address already in use' in (tmp_path / 'host.log').read_text() and attempt < 2:
            continue
        return proc, cmd, obs


import os  # noqa: E402


def test_rollout_during_host_cooling_ignores_policy_actions_and_stops(tmp_path):
    pytest.importorskip('lerobot')
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.utils.errors import DeviceNotConnectedError
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    proc, cmd, obs = start_mock_host(tmp_path, '--idle-exit-s=0', '--thermal-mode=guard', shoulder_c=78)
    client = SpiderPiArmClient(SpiderPiArmClientConfig(
        remote_ip='127.0.0.1', port_zmq_cmd=cmd, port_zmq_observations=obs,
        cameras={'arm': OpenCVCameraConfig(index_or_path=0, width=160, height=120, fps=15)}))
    try:
        client.cooling_aware = True  # first watch what the host does with policy actions while cooling
        client.connect()
        assert wait_for(lambda: (client.get_observation(), client.host_state != 'ok')[1], 15)
        policy = {f'{j}.pos': 900. for j in JOINTS}  # a policy pushing every joint far away
        for _ in range(20):
            acknowledged = client.send_action(policy)
            time.sleep(.05)
        observed = client.get_observation()
        assert acknowledged['base.pos'] != 900. and abs(observed['base.pos'] - 900.) > 300  # not applied
        assert client.host_detail['trigger'].startswith('shoulder=78')
        client.cooling_aware = False  # what lr rollout (09_eval_trial.sh) gets: a clear stop, not a fight
        with pytest.raises(DeviceNotConnectedError, match='COOLING'):
            client.send_action(policy)
    finally:
        if client.is_connected: client.disconnect()
        proc.terminate(); proc.wait(10)
    assert 'COOLING #1' in (tmp_path / 'host.log').read_text()


def test_default_host_keeps_accepting_targets_without_temperature_gates(tmp_path):
    pytest.importorskip('lerobot')
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    proc, cmd, obs = start_mock_host(tmp_path, '--idle-exit-s=0', shoulder_c=95)
    client = SpiderPiArmClient(SpiderPiArmClientConfig(
        remote_ip='127.0.0.1', port_zmq_cmd=cmd, port_zmq_observations=obs,
        cameras={'arm': OpenCVCameraConfig(index_or_path=0, width=160, height=120, fps=15)}))
    try:
        client.connect()
        first = client.get_observation()
        target = {f'{j}.pos': first[f'{j}.pos'] for j in JOINTS}
        target['base.pos'] += 20
        ack = client.send_action(target)
        assert client.host_state == 'ok' and ack['base.pos'] == target['base.pos']
        assert wait_for(lambda: abs(client.get_observation()['base.pos']-target['base.pos'])<=1, 2)
    finally:
        if client.is_connected: client.disconnect()
        proc.terminate(); proc.wait(10)
    log = (tmp_path / 'host.log').read_text()
    assert 'Temperature policy: off' in log and 'COOLING #1' not in log


def test_host_exits_when_no_pc_command_arrives_so_the_boot_pad_takes_over(tmp_path):
    proc, _, _ = start_mock_host(tmp_path, '--idle-exit-s=1')
    try:
        assert proc.wait(15) == 0
    finally:
        if proc.poll() is None: proc.kill()
    assert 'No PC command for 1 s: host exits' in (tmp_path / 'host.log').read_text()


def test_home_selection_host_does_not_read_inactive_old_home_file(tmp_path):
    old_home = tmp_path / 'old_box_home.json'
    old_home.write_text('{"home": {"base": 300}}')  # deliberately incomplete and unusable for homing
    proc, _, _ = start_mock_host(tmp_path, '--idle-exit-s=1', '--home-file', str(old_home))
    try:
        assert proc.wait(15) == 0
    finally:
        if proc.poll() is None: proc.kill()
    assert 'host ready' in (tmp_path / 'host.log').read_text()


def test_home_assistant_keeps_slow_motion_alive_and_stops_without_camera(tmp_path):
    pytest.importorskip('lerobot')
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    helper=load('home_assistant_integration','kit5_arm_act/tools/manual_home_assistant.py')
    proc,cmd,obs=start_mock_host(tmp_path,'--idle-exit-s=0','--width=640','--height=480')
    client=SpiderPiArmClient(SpiderPiArmClientConfig(remote_ip='127.0.0.1',port_zmq_cmd=cmd,port_zmq_observations=obs,
        cameras={'arm':OpenCVCameraConfig(index_or_path=0,width=640,height=480,fps=30)}))
    try:
        client.connect()
        session=helper.Session(client,hw.MOCK_LIMITS,tmp_path/'camera_steps',mock=True)
        before=client.get_observation()['base.pos']
        result=session.handle({'op':'joint','joint':'base','delta':20,'seconds':1.3})
        assert result['target']['base']==before+20
        assert wait_for(lambda:abs(client.get_observation()['base.pos']-before-20)<=1,2)
        assert session.handle({'op':'stop'})['status']=='stopped'
    finally:
        if client.is_connected:client.disconnect()
        proc.terminate();proc.wait(10)
    assert 'No command for 500 ms' not in (tmp_path/'host.log').read_text()


def test_saved_candidate_return_uses_real_client_host_ack_without_watchdog_interrupt(tmp_path):
    pytest.importorskip('lerobot')
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    helper=load('home_return_integration','kit5_arm_act/tools/manual_home_assistant.py')
    proc,cmd,obs=start_mock_host(tmp_path,'--idle-exit-s=0','--width=640','--height=480')
    client=SpiderPiArmClient(SpiderPiArmClientConfig(remote_ip='127.0.0.1',port_zmq_cmd=cmd,port_zmq_observations=obs,
        cameras={'arm':OpenCVCameraConfig(index_or_path=0,width=640,height=480,fps=30)}))
    home=dict(base=500,shoulder=655,elbow=66,wrist=109,gripper=307)
    target={j+'.pos':float(v) for j,v in home.items()}
    try:
        client.connect();client.move_to(target,.25)
        deadline=time.monotonic()+5
        while True:
            client.send_action(target)
            pose=client.get_observation()
            if max(abs(pose[j+'.pos']-home[j]) for j in JOINTS)<=1:break
            assert time.monotonic()<deadline
            time.sleep(.05)
        client.hold()
        session=helper.Session(client,hw.MOCK_LIMITS,tmp_path/'return_steps',mock=True)
        saved=session.handle({'op':'candidate','gripper_open_confirmed':True})
        session.handle({'op':'joint','joint':'base','delta':20})
        result=session.handle({'op':'goto','candidate':saved['index']})
        assert max(abs(result['pose'][j]-saved['pose'][j]) for j in JOINTS)<=2
    finally:
        if client.is_connected:client.disconnect()
        proc.terminate();proc.wait(10)
    assert 'No command for 500 ms' not in (tmp_path/'host.log').read_text()


def test_homing_after_select_is_one_slow_coordinated_move(recorder):
    """KIT5 15/11: the arm ran back to HOME very hard after SELECT (40-pulse steps per frame, joints out of step)."""
    statuses, teleop = [], Teleop()
    robot = Robot()
    robot.pos = dict(HOME, base=200, elbow=500)  # where an episode ended: base 289, elbow 219 pulses from HOME
    timed = []
    original = robot.move_to
    robot.move_to = lambda action, seconds: (timed.append(seconds), original(action, seconds))[1]
    run = recorder.make(teleop, robot, statuses,
                        on_status=lambda p: p == 'READY' and teleop.joystick.axes.__setitem__(1, -.8))
    run.home_and_ready(1)
    assert robot.moves[0] == HOME and timed[0] == pytest.approx(289 / 150)  # largest joint at 150 pulses/s


def test_heat_beeps_one_long_at_cooling_start_one_short_when_done_none_at_warn():
    """KIT5 15/11: hear overheating without a screen; no 2/3-beep patterns (they mean pad modes)."""
    temps = {21: 40, 22: 40, 23: 40, 24: 40, 25: 40}
    bus, clock = temps_bus(temps), Clock()
    beeps = []
    bus.board.set_buzzer = lambda freq, on, off, repeat: beeps.append((on, repeat))
    tones = hw.heat_beeper(bus.board)
    guard = hw.ThermalGuard(65, 82, clock=clock, rest_c=75, on_warn=tones['warn'])
    arm = NS(move_to=lambda pose, s: None, unload=lambda: None)
    flow = hw.CoolingFlow(guard, arm, None, REST, HOME, clock=clock, beep_start=tones['cooling'],
                          beep_done=tones['done'])

    def run(seconds):
        end = clock.t + seconds
        while clock.t < end:
            flow.update(bus)
            clock.t += .05
    temps[23] = 70
    run(2)
    assert beeps == []  # 65 C: no beep
    temps[23] = 76
    run(4)
    assert beeps[-1] == (1.5, 1) and flow.state == 'cooling'
    temps[23] = 45
    run(5)
    assert flow.state == 'ok' and beeps == [(1.5, 1), (0.1, 1)]
