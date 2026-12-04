"""Import operator-selected real HOME into PC config and local controller copies."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.home import JOINTS, atomic_json, validate_home, candidate_pose, candidate_goal
from lerobot_robot_spiderpi.hardware import load_limits
from lerobot_robot_spiderpi.setup_contract import digest


def apply_home(source, kit, candidate=None):
    record = json.loads(Path(source).read_text())
    if record.get('source')!='real_servo_feedback_operator_selected' or not record.get('operator_selected'):
        raise ValueError('HOME must come from real feedback confirmed in setup_home')
    config = Path(kit)/'config.env'
    text = config.read_text()
    limits = record.get('joint_limits')
    robot = re.search(r'^ROBOT_ID=["\']?([A-Za-z0-9_-]+)', text, re.MULTILINE)
    if robot:
        calibration = Path(kit)/'calibration'/(robot.group(1)+'.json')
        if not calibration.is_file():
            raise ValueError('Measured joint calibration is missing: '+str(calibration))
        limits = load_limits(calibration)
    context=record.get('setup_context') or {}
    legs=re.search(r'^LEGS_MODE=["\']?([A-Za-z]+)',text,re.MULTILINE)
    tag=re.search(r'^SETUP_ID=["\']?([A-Za-z0-9_.-]+)',text,re.MULTILINE)
    if legs:
        if context.get('legs_mode')!=legs.group(1) or context.get('setup_id')!=(tag.group(1) if tag else 'factory_stand_v1'):
            raise ValueError('Captured HOME belongs to another stance/setup; capture again in the new standing setup')
        if robot and context.get('calibration_sha256')!=digest(json.loads(calibration.read_text())):
            raise ValueError('HOME was captured with another joint calibration')
    home = validate_home(record['home'], limits)
    if candidate is not None:
        if not robot:raise ValueError('Candidate import requires ROBOT_ID/calibration')
        chosen=json.loads(Path(candidate).read_text())
        expected=candidate_pose(chosen,limits,calibration_sha256=digest(json.loads(calibration.read_text())))
        # `home` is the commanded goal; the camera view is defined by the feedback it produced after loading.
        observed=record.get('observed_feedback')
        if observed is None:
            raise ValueError('Captured HOME has no post-load feedback check; capture again with the updated setup_home')
        if max(abs(observed[j]-expected[j]) for j in JOINTS)>5:
            raise ValueError('Captured HOME feedback differs from the selected candidate; PC HOME not changed')
        if home!=candidate_goal(chosen,limits,expected):
            raise ValueError('Captured HOME goal differs from the candidate goal; PC HOME not changed')
    for key,value in [('HOME_PULSES',','.join(str(home[j]) for j in JOINTS)),('HOME_VERIFIED','true')]:
        line = f'{key}="{value}"'
        text = re.sub(r'^'+key+r'=.*$',lambda _:line,text,flags=re.MULTILINE) if re.search(r'^'+key+r'=',text,re.MULTILINE) else text+'\n'+line+'\n'
    # Write the measured record before marking config verified. A partial failure remains a detectable mismatch.
    atomic_json(Path(kit)/'calibration/task_home.json',record)
    temp = config.with_suffix('.env.tmp')
    temp.write_text(text); temp.chmod(0o600); temp.replace(config)
    return home


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--kit',type=Path,default=ROOT/'kit5_arm_act')
    parser.add_argument('--candidate',type=Path)
    args=parser.parse_args()
    print('[HOME SYNCED] '+json.dumps(apply_home(args.source,args.kit,args.candidate)))
