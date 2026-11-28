"""Default-off policy, read-only monitoring, and preserved explicit historical guard. No robot or sockets."""
import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugins/lerobot_robot_spiderpi'))
sys.path.insert(0, str(ROOT / 'kit5_arm_act/pi'))
from lerobot_robot_spiderpi.hardware import ThermalGuard
from lerobot_robot_spiderpi import host
import kit5_pad_service
import vendor_mode


def test_off_never_reads_or_triggers_even_when_all_servos_are_hot():
    calls = []
    bus = SimpleNamespace(board=SimpleNamespace(bus_servo_read_temp=lambda sid: calls.append(sid) or [95]))
    guard = ThermalGuard(warn_c=1, rest_c=2, stop_c=3, watch_legs=True,
                         on_warn=lambda *args: pytest.fail('off must not beep'), mode='off')
    for _ in range(100):
        assert guard.poll(bus) is None
    assert not calls and guard.fault is None and guard.hot is None
    assert guard.hottest() is None and guard.temps == {}


def test_monitor_reads_all_23_without_threshold_actions():
    now, reads = [0.], []
    bus = SimpleNamespace(board=SimpleNamespace(bus_servo_read_temp=lambda sid: reads.append(sid) or [95]))
    guard = ThermalGuard(warn_c=1, rest_c=2, stop_c=3, watch_legs=True, clock=lambda: now[0],
                         on_warn=lambda *args: pytest.fail('monitor must not beep'), mode='monitor')
    for _ in range(23):
        assert guard.poll(bus) is None
        now[0] += .25
    assert set(reads) == set(range(1,19)) | set(range(21,26))
    assert len(guard.temps) == 23 and guard.fault is None and guard.hot is None


def test_guard_is_still_explicitly_available_for_archived_experiments():
    bus = SimpleNamespace(board=SimpleNamespace(bus_servo_read_temp=lambda sid: [95]))
    guard = ThermalGuard(mode='guard')
    assert guard.poll(bus) and guard.fault is not None


@pytest.mark.parametrize('module', [host, kit5_pad_service])
@pytest.mark.parametrize('flags,expected', [([], 'off'), (['--thermal-mode','monitor'], 'monitor'),
                                         (['--thermal-mode','guard'], 'guard')])
def test_both_entry_points_parse_default_off_and_explicit_modes(monkeypatch, module, flags, expected):
    original = argparse.ArgumentParser.parse_args
    observed = []
    class Parsed(Exception):
        pass
    def stop_after_parse(parser, argv=None, *args, **kwargs):
        values = original(parser, flags, *args, **kwargs)
        observed.append(values.thermal_mode)
        raise Parsed
    monkeypatch.setattr(argparse.ArgumentParser, 'parse_args', stop_after_parse)
    with pytest.raises(Parsed):
        module.main([])
    assert observed == [expected]


def test_installed_unit_has_explicit_off_and_factory_standing(monkeypatch):
    calls=[]
    monkeypatch.setattr(vendor_mode.subprocess,'run',lambda argv, **kw: calls.append((argv,kw)))
    vendor_mode.install_unit('12','stand','unload')
    text=calls[0][1]['input']
    assert '--thermal-mode off' in text and '--legs stand' in text


def test_install_rejects_invalid_thermal_mode_before_writing(monkeypatch):
    monkeypatch.setattr(vendor_mode.subprocess,'run',lambda *a, **k: pytest.fail('must not write invalid unit'))
    with pytest.raises(SystemExit):
        vendor_mode.install_unit(thermal_mode='off; reboot')


def test_box_to_stand_restarts_the_process_and_clears_only_the_stance_flag(tmp_path,monkeypatch):
    import sys
    marker=tmp_path/'stood';marker.write_text('previous stand before box mode')
    monkeypatch.setattr(vendor_mode,'STOOD',marker)
    monkeypatch.setattr(vendor_mode,'STATE',tmp_path/'paused_state')
    monkeypatch.setattr(vendor_mode,'kit5_running',lambda:False)
    monkeypatch.setattr(vendor_mode,'status',lambda name:dict(ActiveState='active',RunningCommand='python kit5_pad_service.py --legs box'))
    changes=[]
    monkeypatch.setattr(vendor_mode,'install_unit',lambda *args:changes.append(('install',args)))
    monkeypatch.setattr(vendor_mode,'change',lambda verb,name:changes.append((verb,name)))
    monkeypatch.setattr(sys,'argv',['vendor_mode.py','boot-kit5','--legs','stand','--thermal-mode','off'])
    vendor_mode.main()
    assert ('restart',vendor_mode.KIT5) in changes and ('start',vendor_mode.KIT5) not in changes
    assert not marker.exists()


@pytest.mark.parametrize('flags,temperature,code',[
    ([],95,0),(['--thermal-mode','monitor'],95,0),(['--thermal-mode','guard'],95,2),
    ([],None,0),(['--thermal-mode','guard'],None,1),
])
def test_session_health_does_not_gate_off_by_temperature_or_missing_telemetry(monkeypatch,capsys,flags,temperature,code):
    import types
    import servo_health
    from lerobot_robot_spiderpi import hardware
    common=types.ModuleType('common');common.__path__=[]
    sdk=types.ModuleType('common.ros_robot_controller_sdk')
    board=SimpleNamespace(enable_reception=lambda flag=True:None,get_battery=lambda:12000,
        bus_servo_read_temp=lambda sid:[temperature] if temperature is not None else [],
        bus_servo_read_vin=lambda sid:[12000],bus_servo_read_position=lambda sid:[500],
        bus_servo_read_torque_state=lambda sid:[1],
        bus_servo_enable_torque=lambda *args:pytest.fail('health must not change torque'),
        port=SimpleNamespace(close=lambda:None))
    sdk.Board=lambda **kwargs:board
    monkeypatch.setitem(sys.modules,'common',common)
    monkeypatch.setitem(sys.modules,'common.ros_robot_controller_sdk',sdk)
    monkeypatch.setattr(hardware,'BusClaim',lambda:SimpleNamespace(acquire=lambda:None,release=lambda:None))
    monkeypatch.setattr(servo_health.time,'sleep',lambda seconds:None)
    assert servo_health.main(['--no-leg-positions',*flags])==code
    output=capsys.readouterr().out
    if code==0:assert 'READY:' in output and 'WAIT:' not in output
