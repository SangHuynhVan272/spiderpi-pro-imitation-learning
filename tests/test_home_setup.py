"""Operator HOME persistence, arm-only torque and cancellation with a software board."""
import importlib.util
import json
from pathlib import Path
import pytest
from lerobot_robot_spiderpi.hardware import ArmBus, JOINTS
from lerobot_robot_spiderpi.home import save_home, validate_home

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('kit5_setup_home',ROOT/'kit5_arm_act/pi/setup_home.py')
setup=importlib.util.module_from_spec(spec);spec.loader.exec_module(setup)
spec=importlib.util.spec_from_file_location('kit5_apply_home',ROOT/'kit5_arm_act/tools/apply_home.py')
apply=importlib.util.module_from_spec(spec);spec.loader.exec_module(apply)
HOME=dict(zip(JOINTS,(492,429,186,190,666)))


class Preview:
    error=None
    def update(self,**kw): self.state=kw


def bus_at_home():
    bus=ArmBus(mock=True);bus.connect()
    bus.board.positions.update({21+i:float(HOME[j]) for i,j in enumerate(JOINTS)})
    bus.board.goals=dict(bus.board.positions)
    return bus


def test_set_home_releases_only_four_arm_joints_preserves_gripper_and_never_addresses_legs(tmp_path):
    bus=bus_at_home();calls=[]
    torque=bus.board.bus_servo_enable_torque
    bus.board.bus_servo_enable_torque=lambda sid,on:(calls.append((sid,on)),torque(sid,on))
    record=setup.set_pose(bus,Preview(),tmp_path,enter_ready=lambda:True,confirm=lambda _:None)
    assert {sid for sid,sdk_flag in calls if sdk_flag}=={21,22,23,24}  # SDK flag True = torque off
    assert all(21<=sid<=25 for sid,_ in calls)
    assert record['home']==HOME and record['home']['gripper']==666
    assert record['source']=='software_mock' and not record['operator_selected']
    assert all(bus.board.torque[i] for i in range(21,26))
    assert json.loads((tmp_path/'task_home.json').read_text())==json.loads((tmp_path/'temporary_home.json').read_text())


def test_cancel_reholds_current_pose_and_does_not_replace_home(tmp_path):
    save_home(tmp_path,HOME)
    original=(tmp_path/'task_home.json').read_bytes()
    bus=bus_at_home()
    def cancel(): raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        setup.set_pose(bus,Preview(),tmp_path,enter_ready=cancel,confirm=lambda _:None)
    assert (tmp_path/'task_home.json').read_bytes()==original
    assert all(bus.board.torque[i] for i in range(21,26))


def test_capture_held_pose_sends_no_torque_off_and_stale_feedback_never_saves(tmp_path):
    bus=bus_at_home();calls=[]
    bus.board.bus_servo_enable_torque=lambda sid,on:calls.append((sid,on))
    setup.set_pose(bus,Preview(),tmp_path,release=False,enter_ready=lambda:True)
    assert not any(sdk_flag for _,sdk_flag in calls)  # SDK flag True = torque off
    bus.board.bus_servo_read_position=lambda sid:None
    with pytest.raises(ConnectionError): setup.set_pose(bus,Preview(),tmp_path/'stale',release=False,enter_ready=lambda:True)
    assert not (tmp_path/'stale/task_home.json').exists()


def test_home_validation_sync_and_mock_cannot_mark_real_setup_verified(tmp_path):
    for bad in ({**HOME,'base':float('nan')},{**HOME,'base':1001},{**HOME,'leg':1}):
        with pytest.raises(ValueError): validate_home(bad)
    kit=tmp_path/'kit';kit.mkdir();(kit/'config.env').write_text('OTHER="keep"\nHOME_PULSES="old"\nHOME_VERIFIED="false"\n')
    source=tmp_path/'pi';save_home(source,HOME,mock=True)
    with pytest.raises(ValueError):apply.apply_home(source/'task_home.json',kit)
    save_home(source,HOME)
    assert apply.apply_home(source/'task_home.json',kit)==HOME
    text=(kit/'config.env').read_text()
    assert 'HOME_PULSES="492,429,186,190,666"' in text and 'HOME_VERIFIED="true"' in text
    assert 'OTHER="keep"' in text
    assert json.loads((kit/'calibration/task_home.json').read_text())['home']==HOME


def test_torque_api_rejects_non_arm_joint_without_any_write():
    bus=bus_at_home()
    with pytest.raises(ValueError):bus.torque(False,joints=('leg1',))
    assert all(bus.board.torque.values())


def test_home_sync_accepts_open_gripper_below_legacy_200_when_calibrated(tmp_path):
    kit=tmp_path/'kit';(kit/'calibration').mkdir(parents=True)
    (kit/'config.env').write_text('ROBOT_ID="kit"\nHOME_VERIFIED="false"\nHOME_PULSES="old"\n')
    from lerobot_robot_spiderpi.hardware import save_limits
    limits={j:(0,1000) for j in JOINTS};limits['gripper']=(99,655)
    save_limits(kit/'calibration/kit.json',limits)
    pose=dict(HOME,gripper=120)
    save_home(tmp_path/'capture',pose,limits=limits)
    assert apply.apply_home(tmp_path/'capture/task_home.json',kit)['gripper']==120


def test_home_from_box_cannot_verify_standing_setup(tmp_path):
    kit=tmp_path/'kit';kit.mkdir()
    (kit/'config.env').write_text('LEGS_MODE="stand"\nSETUP_ID="standing_new"\nHOME_VERIFIED="false"\n')
    save_home(tmp_path/'capture',HOME,setup_context={'legs_mode':'box','setup_id':'old'})
    with pytest.raises(ValueError,match='another stance/setup'):apply.apply_home(tmp_path/'capture/task_home.json',kit)
    assert 'HOME_VERIFIED="false"' in (kit/'config.env').read_text()


def test_host_refuses_different_pc_and_pi_home_before_connecting_bus(tmp_path,monkeypatch):
    from lerobot_robot_spiderpi import host
    save_home(tmp_path,HOME)
    calls=[]
    monkeypatch.setattr(host.ArmBus,'connect',lambda _:calls.append('opened'))
    with pytest.raises(ValueError,match='differs from PC HOME'):
        host.main(['--mock','--home-file',str(tmp_path/'task_home.json'),'--home','500,705,90,330,700'])
    assert not calls


def test_missed_reply_while_moving_by_hand_does_not_abort_or_save_it(tmp_path):
    """Transient incomplete scans were seen on the kit: the free-move loop retries, and the saved HOME is complete."""
    bus=bus_at_home()
    read=bus.board.bus_servo_read_position
    calls={'n':0}
    def flaky(sid,*a):
        calls['n']+=1
        return None if 6<=calls['n']<=20 and sid==22 else read(sid,*a)
    bus.board.bus_servo_read_position=flaky
    record=setup.set_pose(bus,Preview(),tmp_path,enter_ready=lambda:True,confirm=lambda _:None)
    assert record['home']==HOME
    assert all(bus.board.torque[i] for i in range(21,26))


def test_cancel_retries_feedback_before_reenabling_torque(tmp_path):
    bus=bus_at_home()
    read=bus.board.bus_servo_read_position
    state={'cancelled':False,'misses':0}
    def flaky(sid,*a):
        if state['cancelled'] and state['misses']<4:
            state['misses']+=1;return None
        return read(sid,*a)
    bus.board.bus_servo_read_position=flaky
    def cancel():
        state['cancelled']=True;raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        setup.set_pose(bus,Preview(),tmp_path,enter_ready=cancel,confirm=lambda _:None)
    assert all(bus.board.torque[i] for i in range(21,26))


def test_out_of_range_feedback_never_crashes_the_live_loop_and_cancel_reholds_torque(tmp_path):
    # KIT5 2026-11-15: a back-driven gripper read 90 (below the HOME range) and elbow -13; the live loop
    # crashed and the re-hold refused to restore torque, leaving the arm limp.
    bus=bus_at_home()
    bus.board.positions.update({23:-13.0,25:90.0});bus.board.goals.update({23:-13.0,25:90.0})
    answers=iter([True])
    def ready():
        try: return next(answers)  # first Enter: save is refused (gripper out of range), loop continues
        except StopIteration: raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        setup.set_pose(bus,Preview(),tmp_path,release_gripper=True,enter_ready=ready,confirm=lambda _:None)
    assert not (tmp_path/'task_home.json').exists()
    assert all(bus.board.torque[i] for i in range(21,26))


GOAL=dict(zip(JOINTS,(499,470,60,240,111)))
LIMITS={**{j:(0,1000) for j in JOINTS},'gripper':(99,655)}  # calibrated: the open gripper 111 is valid


def test_fixed_home_goto_moves_to_the_goal_and_saves_it_without_releasing_torque(tmp_path):
    bus=bus_at_home();calls=[];prompts=[]
    torque=bus.board.bus_servo_enable_torque
    bus.board.bus_servo_enable_torque=lambda sid,on:(calls.append((sid,on)),torque(sid,on))
    record=setup.goto_pose(bus,Preview(),tmp_path,GOAL,limits=LIMITS,confirm=prompts.append,move_s=0,settle_s=.2)
    assert record['home']==GOAL and record['observed_feedback']==GOAL
    assert record['candidate_reference']['chosen_by'].startswith('fixed default HOME')
    assert not any(sdk_flag for _,sdk_flag in calls)  # SDK flag True = torque off: never sent
    assert len(prompts)==2  # Enter before the move, Enter after checking the camera
    assert json.loads((tmp_path/'task_home.json').read_text())['home']==GOAL


def test_fixed_home_goto_refuses_a_sagging_arm_and_keeps_the_old_home(tmp_path):
    save_home(tmp_path,HOME)
    original=(tmp_path/'task_home.json').read_bytes()
    bus=bus_at_home()
    write=bus.board.bus_servo_set_position
    def sagging(seconds,targets):  # the shoulder ends 30 pulses below its goal
        write(seconds,targets)
        bus.board.goals[22]-=30
    bus.board.bus_servo_set_position=sagging
    with pytest.raises(ValueError,match='not saved'):
        setup.goto_pose(bus,Preview(),tmp_path,GOAL,limits=LIMITS,confirm=lambda _:None,move_s=0,settle_s=.2)
    assert (tmp_path/'task_home.json').read_bytes()==original
