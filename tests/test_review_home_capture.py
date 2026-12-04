"""Candidate capture and boot-pad pause ordering. Every Pi/SSH endpoint here is a local fake."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import pytest
from lerobot_robot_spiderpi.hardware import ArmBus,JOINTS,load_limits
from lerobot_robot_spiderpi.home import save_home
from lerobot_robot_spiderpi.setup_contract import digest

ROOT=Path(__file__).resolve().parents[1]
HOME=dict(base=500,shoulder=655,elbow=66,wrist=109,gripper=307)
spec=importlib.util.spec_from_file_location('capture_review',ROOT/'kit5_arm_act/pi/setup_home.py')
setup=importlib.util.module_from_spec(spec);spec.loader.exec_module(setup)


def test_candidate_mismatch_cannot_replace_existing_home_or_issue_a_capture_move(tmp_path):
    save_home(tmp_path,HOME,mock=True);before=(tmp_path/'task_home.json').read_bytes()
    bus=ArmBus(mock=True);bus.connect();pose=dict(HOME,base=HOME['base']+30)
    bus.board.positions.update({21+i:float(pose[j]) for i,j in enumerate(JOINTS)})
    bus.board.goals=dict(bus.board.positions);writes=[];bus.write=lambda *a:writes.append(a)
    attempts=[0]
    def enter():
        attempts[0]+=1
        if attempts[0]>1:raise KeyboardInterrupt
        return True
    preview=type('Preview',(),dict(error=None,update=lambda *a,**k:None))()
    with pytest.raises(KeyboardInterrupt):
        setup.set_pose(bus,preview,tmp_path,release=False,enter_ready=enter,expected_pose=HOME)
    assert not writes and (tmp_path/'task_home.json').read_bytes()==before


def test_matching_capture_saves_actual_feedback_and_the_candidate_reference(tmp_path):
    bus=ArmBus(mock=True);bus.connect();pose=dict(HOME,base=HOME['base']+4)
    bus.board.positions.update({21+i:float(pose[j]) for i,j in enumerate(JOINTS)})
    bus.board.goals=dict(bus.board.positions)
    preview=type('Preview',(),dict(error=None,update=lambda *a,**k:None))()
    record=setup.set_pose(bus,preview,tmp_path,release=False,enter_ready=lambda:True,expected_pose=HOME)
    assert record['home']==pose and record['candidate_reference']['pose']==HOME


FAKE_SSH=r'''#!/usr/bin/env python3
import os,sys,shutil
from pathlib import Path
cmd=sys.argv[-1]
with open(os.environ['EVENT_LOG'],'a') as f:f.write(cmd+'\n')
if 'setup_home.py' in cmd:
    if os.environ.get('FAIL_CAPTURE')=='1':sys.exit(73)
    shutil.copy(os.environ['SOURCE_HOME'],Path(os.environ['FAKE_PI'])/'task_home.json')
if 'resume-kitpad' in cmd:
    assert 'HOME_VERIFIED="true"' in Path(os.environ['KIT_CONFIG']).read_text()
'''
FAKE_SCP=r'''#!/usr/bin/env python3
import os,sys,shutil
from pathlib import Path
source,target=sys.argv[-2:]
if source.startswith('fake:'):source=str(Path(os.environ['FAKE_PI'])/'task_home.json')
if target.startswith('fake:'):target=str(Path(os.environ['FAKE_PI'])/'home_candidate_capture.json')
shutil.copy(source,target)
'''


@pytest.mark.parametrize('failure',['none','capture','wrong_pose'])
def test_capture_script_pauses_pad_before_stopping_host_and_resumes_only_after_verified_sync(tmp_path,failure):
    kit=tmp_path/'kit';scripts=kit/'scripts';scripts.mkdir(parents=True);(kit/'tools').mkdir()
    for name in ('03_home.sh','01_vendor_mode.sh'):shutil.copy(ROOT/'kit5_arm_act/scripts'/name,scripts/name)
    shutil.copy(ROOT/'kit5_arm_act/tools/apply_home.py',kit/'tools/apply_home.py')
    events=tmp_path/'events.log';events.write_text('');fake_pi=tmp_path/'pi';fake_pi.mkdir()
    (scripts/'04_start_host.sh').write_text('printf "STOP_HOST\\n" >> "$EVENT_LOG"\n')
    (scripts/'_common.sh').write_text('set -euo pipefail\n'+
        f'KIT_DIR={shlex.quote(str(kit))}\nPI_HOST=fake\nPI_DIR=kit5\nPI_PYTHON=python3\n'+
        'SDK_PATH=/unused\nSERIAL_PORT=/unused\nCAMERA_INDEX=0\nROBOT_ID=fixture\nLEGS_MODE=stand\nSETUP_ID=factory_stand_v1\n'+
        'CALIB_FILE="$KIT_DIR/calibration/fixture.json"\nhost_running() { return 0; }\n')
    (kit/'calibration').mkdir();cal=tmp_path/'fixture_calibration.json'
    cal.write_text(json.dumps({j:dict(id=21+i,range_min=0,range_max=1000) for i,j in enumerate(JOINTS)}))
    shutil.copy(cal,kit/'calibration/fixture.json');limits=load_limits(cal)
    context=dict(legs_mode='stand',setup_id='factory_stand_v1',camera_source='0',calibration_sha256=digest(json.loads(cal.read_text())))
    (kit/'config.env').write_text('ROBOT_ID="fixture"\nLEGS_MODE="stand"\nSETUP_ID="factory_stand_v1"\nHOME_VERIFIED="false"\nHOME_PULSES="old"\n')
    candidate=tmp_path/'candidate.json';candidate.write_text(json.dumps(dict(status='candidate_only_not_standard',mock=False,
        gripper_open_confirmed=True,pose=HOME,joint_limits={j:list(limits[j]) for j in JOINTS},calibration_sha256=context['calibration_sha256'])))
    result_home=dict(HOME,base=HOME['base']+30) if failure=='wrong_pose' else HOME
    save_home(tmp_path/'source',result_home,limits=limits,setup_context=context,observed_feedback=result_home)
    binaries=tmp_path/'bin';binaries.mkdir()
    for name,source in [('ssh',FAKE_SSH),('scp',FAKE_SCP)]:
        p=binaries/name;p.write_text(source);p.chmod(0o755)
    env=dict(os.environ,PATH=str(binaries)+os.pathsep+os.environ['PATH'],EVENT_LOG=str(events),FAKE_PI=str(fake_pi),
             SOURCE_HOME=str(tmp_path/'source/task_home.json'),KIT_CONFIG=str(kit/'config.env'),
             KIT5_HOME_OPEN_VIEW='0',FAIL_CAPTURE='1' if failure=='capture' else '0',LEROBOT_PY=sys.executable)
    # The fake common supplies PY; keep the real Python for candidate/PC validation.
    with (scripts/'_common.sh').open('a') as f:f.write('PY='+shlex.quote(sys.executable)+'\n')
    run=subprocess.run(['bash',str(scripts/'03_home.sh'),'--capture','--candidate',str(candidate)],
                       env=env,text=True,capture_output=True,timeout=15)
    log=events.read_text();assert log.index('pause-kitpad')<log.index('STOP_HOST')<log.index('setup_home.py')
    if failure=='none':
        assert run.returncode==0,run.stdout+run.stderr
        assert 'resume-kitpad' in log and 'HOME_VERIFIED="true"' in (kit/'config.env').read_text()
        assert json.loads((kit/'calibration/task_home.json').read_text())['home']==HOME
    else:
        assert run.returncode!=0 and 'resume-kitpad' not in log
        assert 'HOME_VERIFIED="false"' in (kit/'config.env').read_text()
        if failure=='wrong_pose':assert 'differs from the selected candidate' in run.stderr


def test_pause_keeps_original_service_state_and_resume_never_restands(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('vendor_review',ROOT/'kit5_arm_act/pi/vendor_mode.py')
    vendor=importlib.util.module_from_spec(spec);spec.loader.exec_module(vendor)
    marker=tmp_path/'pause.json';stood=tmp_path/'stood';stood.write_text('already standing')
    monkeypatch.setattr(vendor,'PAD_PAUSE',marker);monkeypatch.setattr(vendor,'STOOD',stood)
    active=[True];calls=[]
    monkeypatch.setattr(vendor,'status',lambda name:dict(ActiveState='active' if name==vendor.KIT5 and active[0] else 'inactive'))
    monkeypatch.setattr(vendor,'change',lambda verb,name:calls.append((verb,name)))
    monkeypatch.setattr(vendor,'kit5_running',lambda:True)  # pause is allowed while the old host owns the bus
    monkeypatch.setattr(sys,'argv',['vendor_mode.py','pause-kitpad']);vendor.main()
    assert json.loads(marker.read_text())['was_active'] and calls==[('stop',vendor.KIT5)]
    active[0]=False;vendor.main()  # retry must not overwrite the original active state
    assert json.loads(marker.read_text())['was_active']
    monkeypatch.setattr(sys,'argv',['vendor_mode.py','resume-kitpad'])
    with pytest.raises(SystemExit,match='Finish'):vendor.main()
    assert marker.exists()
    monkeypatch.setattr(vendor,'kit5_running',lambda:False);vendor.main()
    assert calls[-1]==('start',vendor.KIT5) and not marker.exists() and stood.exists()


def test_camera_telemetry_reads_without_changing_exposure_or_white_balance():
    import cv2
    from lerobot_robot_spiderpi.hardware import camera_telemetry
    class Capture:
        def set(self,*args):pytest.fail('Telemetry must not write camera settings')
        def get(self,key):return .75 if key==cv2.CAP_PROP_AUTO_EXPOSURE else float('nan')
    result=camera_telemetry(Capture())
    assert result['raw_driver_properties']['auto_exposure']==.75
    assert result['raw_driver_properties']['exposure'] is None
    assert 'No exposure/WB lock applied' in result['note']
