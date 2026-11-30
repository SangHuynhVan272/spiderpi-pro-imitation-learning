"""Trial log for the walk evaluation (scripts/09_eval_walk.sh). Pure Python + OpenCV, no LeRobot import.

    walk_trial_log.py next    TRIALS_CSV LAYOUTS_CSV           next layout id still to run (exit 1 when all done)
    walk_trial_log.py stop    TRACE_DIR [F_HOME_JPG]           walk/arm phases and stop pose from a trial trace
    walk_trial_log.py add     TRIALS_CSV --layout W01 ...      append one row (timing JSON + trace + operator label)
    walk_trial_log.py summary TRIALS_CSV                       success count and one line per trial
    walk_trial_log.py tally   TRIALS_CSV [--planned N] [--out FILE]  demo SUMMARY (dated table and totals)
    walk_trial_log.py progress TRIALS_CSV LAYOUT               one line after a demo trial, with the running total

Stop pose: the trace (kit5_arm_act/eval/trial_trace.py) keeps every command and an RGB frame every few
observations. The stop frame is the last saved frame after the final gait command and before the arm leaves HOME;
it is aligned to the arm task's HOME view (ORB + partial affine, as tools/review_walk_episodes.py) and converted with
1 cell (5 cm) = 95 px. Target (walk task plan): lateral +-1 cm, fore-aft +-1 cm, yaw +-5 deg.
"""
import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]
F_HOME_JPG = KIT / 'evidence/01_offset/home_O00_r1.jpg'
HOME = np.array([499, 470, 60, 240, 111.])
JOINTS = ('base.pos', 'shoulder.pos', 'elbow.pos', 'wrist.pos', 'gripper.pos')
GAIT = ('gait.vx', 'gait.vy', 'gait.wz')
PX_PER_CM = 95 / 5
MIN_INLIERS = 30  # fewer ORB inliers vs the arm task's HOME view = not at the station, pose not reported
ARM_MOVED = 15  # pulses off HOME = the arm phase began (the policy's HOME output wobbles 2-5 pulses)
TARGET = dict(dx_cm=1.0, dy_cm=1.0, deg=5.0)
FIELDS = ['trial_id', 'layout', 'start', 'heading', 'cell', 'block', 'color', 'checkpoint', 'sha256', 'overrides',
          'exit_code', 'active_s', 'task_done', 'success', 'failure', 'grasp_attempts', 'intervention',
          'walk_s', 'pause_s', 'arm_s', 'gait_after_arm', 'stop_dx_cm', 'stop_dy_cm', 'stop_deg', 'stop_inliers',
          'stop_in_target', 'stop_frame', 'stop_ruler_cm', 'reached', 'grasp_held', 'grip_closed_walking', 'trace_dir', 'timing', 'notes']
FAILURES = {
    '1': 'did_not_stop',      # walked past / bumped the cup / left the tape
    '2': 'stopped_off',       # stopped but too far off to grasp
    '3': 'no_arm',            # stood still, never started the arm
    '4': 'missed_grasp',      # gripper closed without the block
    '5': 'dropped',           # block slipped while lifting / carrying
    '6': 'release_outside',   # released outside the cup / never released
    '7': 'other',
}


def read_rows(path):
    if not Path(path).is_file():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def stop_pose(trace_dir, ref_path=F_HOME_JPG):
    """Phases and stop pose from ticks.jsonl; None values when the trial never walked or never moved the arm."""
    trace_dir = Path(trace_dir)
    commands, frames = [], []
    with open(trace_dir / 'ticks.jsonl') as f:
        for line in f:
            e = json.loads(line)
            if e.get('phase') != 'policy':
                continue
            if e['kind'] == 'command' and not e.get('options'):
                commands.append(e)
            elif e['kind'] == 'observation' and e.get('rgb_image'):
                frames.append(e)
    out = dict(grip_closed_walking=0, walk_s=None, pause_s=None, arm_s=None, gait_after_arm=0, stop_dx_cm=None, stop_dy_cm=None,
               stop_deg=None, stop_inliers=None, stop_in_target=None, stop_frame=None)
    if not commands:
        return out
    t = np.array([c['unix_s'] for c in commands])
    t0 = t[0]
    req = [c['requested'] for c in commands]
    arm = np.array([[r.get(j, h) for j, h in zip(JOINTS, HOME)] for r in req])
    gait = np.array([[r.get(k, 0.0) for k in GAIT] for r in req])
    walking = np.abs(gait).max(1) >= 0.25
    arm_moving = np.nonzero(np.abs(arm - HOME).max(1) > ARM_MOVED)[0]
    arm0 = int(arm_moving[0]) if len(arm_moving) else len(commands)
    walked = np.nonzero(walking[:arm0])[0]
    out['gait_after_arm'] = int(walking[arm0:].sum())
    # gripper commanded closed (>= 550, task_done.py) while still walking toward the station: a real close, not a twitch
    closed = arm[:, 4] >= 550
    out['grip_closed_walking'] = int((closed[:arm0] & walking[:arm0]).sum())
    if len(arm_moving):
        out['arm_s'] = round(float(t[-1] - t[arm0]), 1)
    if not len(walked):
        return out
    last_walk = t[walked[-1]]
    out['walk_s'] = round(float(last_walk - t0), 1)
    arm_t = t[arm0] if arm0 < len(t) else t[-1] + 1
    out['pause_s'] = round(float(arm_t - last_walk), 1) if arm0 < len(t) else None
    # a frame after the legs settled (stand 0.5 s) and before the arm moves; else the last one before the arm
    pick = [fr for fr in frames if last_walk + 1.0 <= fr['unix_s'] < arm_t] or \
           [fr for fr in frames if fr['unix_s'] < arm_t]
    if not pick:
        return out
    frame = pick[-1]
    import cv2
    orb, bf = cv2.ORB_create(4000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = cv2.imread(str(ref_path), 0)
    kr, dr = orb.detectAndCompute(ref, None)
    img = cv2.imread(str(trace_dir / frame['rgb_image']), 0)
    k, d = orb.detectAndCompute(img, None)
    out['stop_frame'] = frame['rgb_image']
    if d is None:
        return out
    m = sorted(bf.match(d, dr), key=lambda x: x.distance)[:500]
    if len(m) < 10:
        return out
    a = np.float32([k[x.queryIdx].pt for x in m])
    b = np.float32([kr[x.trainIdx].pt for x in m])
    T, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3)
    if T is None:
        return out
    if int(inl.sum()) < MIN_INLIERS:  # view too far from the station view (e.g. stopped short): no pose
        out['stop_inliers'] = int(inl.sum())
        return out
    c = T @ [320, 240, 1]
    dx, dy = (c[0] - 320) / PX_PER_CM, (c[1] - 240) / PX_PER_CM
    deg = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    out.update(stop_dx_cm=round(dx, 1), stop_dy_cm=round(dy, 1), stop_deg=round(deg, 1), stop_inliers=int(inl.sum()),
               stop_in_target=int(abs(dx) <= TARGET['dx_cm'] and abs(dy) <= TARGET['dy_cm']
                                  and abs(deg) <= TARGET['deg']))
    return out


def cmd_next(a):
    done = {r['layout'] for r in read_rows(a.trials)}
    with open(a.layouts, newline='') as f:
        for row in csv.DictReader(f):
            if row['layout'] not in done:
                print(row['layout'])
                return 0
    return 1


def cmd_add(a):
    with open(a.layouts, newline='') as f:
        lay = {r['layout']: r for r in csv.DictReader(f)}[a.layout]
    timing = json.loads(Path(a.timing).read_text()) if a.timing and Path(a.timing).is_file() else {}
    pose = {}
    guard = timing.get('carry_guard')
    if a.trace and (Path(a.trace) / 'ticks.jsonl').is_file():
        if a.carry:
            pose = carry_motion(Path(a.trace) / 'ticks.jsonl')
        else:
            pose = stop_pose(a.trace)
    rows = read_rows(a.trials)
    row = {k: '' for k in FIELDS}
    row.update({k: lay[k] for k in ('layout', 'start', 'heading', 'cell', 'block', 'color')})
    if a.color:
        row['color'] = a.color  # the colour the operator actually used (layout colour 'any')
    row.update(trial_id=f'{a.layout}_{len(rows) + 1:02d}', checkpoint=a.checkpoint, sha256=a.sha,
               overrides=a.overrides, exit_code=a.exit_code,
               active_s=(timing.get('summary') or {}).get('active_s', a.active_s),
               task_done=int(guard['phase'] == 'done') if guard else (
                   int((timing.get('task_done') or {}).get('done_at') is not None) if timing else ''
               ),
               success=a.success, failure=FAILURES.get(a.failure, '') if a.success == '0' else 'none',
               grasp_attempts=a.grasp_attempts, intervention=a.intervention, trace_dir=a.trace or '',
               timing=a.timing or '', notes=a.notes, stop_ruler_cm=a.stop_ruler_cm, reached=a.reached,
               grasp_held=a.grasp_held)
    row.update({k: ('' if v is None else v) for k, v in pose.items()})
    new = not Path(a.trials).is_file()
    Path(a.trials).parent.mkdir(parents=True, exist_ok=True)
    with open(a.trials, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"{row['trial_id']}: success={row['success']} failure={row['failure']} walk={row['walk_s']} s "
          f"stop=({row['stop_dx_cm']}, {row['stop_dy_cm']}) cm {row['stop_deg']} deg in_target={row['stop_in_target']}")
    return 0


def carry_motion(ticks):
    """Carry walks after grasping, with the arm in H3. Measure gait from host feedback."""
    moving = []
    holding = 0
    with ticks.open() as lines:
        for line in lines:
            event = json.loads(line)
            if event['phase'] != 'policy' or event['kind'] != 'host_ack':
                continue
            state = event['state']
            if any(abs(state.get(key, 0)) >= .25 for key in GAIT):
                moving.append(event['monotonic_s'])
                holding += int(340 <= state['gripper.pos'] <= 475)
    return dict(
        walk_s=round(moving[-1] - moving[0], 2) if moving else None,
        grip_closed_walking=holding,
    )


def cmd_stop(a):
    print(json.dumps(stop_pose(a.trace, a.ref), indent=1))
    return 0


def cmd_summary(a):
    rows = read_rows(a.trials)
    if not rows:
        print('No trials yet.')
        return 0
    ok = sum(r['success'] == '1' for r in rows)
    print(f'Success {ok}/{len(rows)}')
    print(' trial        start      heading            block       colour  result   active_s')
    for r in rows:
        result = 'success' if r['success'] == '1' else 'fail'
        print(f" {r['trial_id']:<12} {r['start']:<10} {r['heading']:<18} {r['block']:<11} {r.get('color', ''):<7} "
              f"{result:<8} {r['active_s']}")
    return 0


def fmt_time(value):
    try:
        return f'{float(value):.1f}'
    except (TypeError, ValueError):
        return '-'


def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else '0/0'


def last_rows(path):
    """Last logged row per layout (a demo trial id), in logging order."""
    return list({r['layout']: r for r in read_rows(path)}.values())


def cmd_progress(a):
    """Demo: one line after a trial. Exit 1 when the trial was not logged (q)."""
    rows = last_rows(a.trials)
    row = next((r for r in rows if r['layout'] == a.layout), None)
    if row is None:
        return 1
    ok = sum(r['success'] == '1' for r in rows)
    result = 'TRUE ' if row['success'] == '1' else 'FALSE'
    print(f"\u2192 {a.layout}  {result}  {row.get('color', ''):<5}  {fmt_time(row['active_s']):>5} s"
          f"   Running total: {ok}/{len(rows)}")
    return 0


def tally_lines(rows, planned=0, day=None):
    """Demo SUMMARY, every line at most 64 columns (the screen is often recorded beside the robot video)."""
    day = day or datetime.date.today()
    lines = ['', f'SUMMARY  {day:%Y-%m-%d}', '']
    if not rows:
        return lines + ['No trials logged.']
    lines += [f"{'#':<5} {'Colour':<6}  {'Result':<6} {'Time (s)':>8}", '-' * 29]
    for r in rows:
        result = 'true' if r['success'] == '1' else 'false'
        lines.append(f"{r['layout']:<5} {r.get('color', ''):<6}  {result:<6} {fmt_time(r['active_s']):>8}")
    ok = [r for r in rows if r['success'] == '1']
    lines += ['', f"{'Total:':<11}{pct(len(ok), len(rows))}"]
    colours = []
    for colour in ('red', 'green'):
        part = [r for r in rows if r.get('color') == colour]
        if part:
            colours.append(f"{colour} {pct(sum(r['success'] == '1' for r in part), len(part))}")
    if colours:
        lines.append(f"{'By colour:':<11}" + ',  '.join(colours))
    times = []
    for r in ok:
        try:
            times.append(float(r['active_s']))
        except (TypeError, ValueError):
            pass
    if times:
        lines.append(f'Mean time of successful trials: {sum(times) / len(times):.1f} s')
    if planned and len(rows) < planned:
        lines.append(f'Stopped after {len(rows)} of {planned} planned trials.')
    return lines


def cmd_tally(a):
    """Demo session SUMMARY: one line per trial (block colour from the operator's answer) and the totals."""
    text = '\n'.join(tally_lines(last_rows(a.trials), a.planned))
    print(text)
    if a.out:
        Path(a.out).write_text(text.lstrip('\n') + '\n')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    n = s.add_parser('next'); n.add_argument('trials'); n.add_argument('layouts')
    st = s.add_parser('stop'); st.add_argument('trace'); st.add_argument('ref', nargs='?', default=F_HOME_JPG)
    su = s.add_parser('summary'); su.add_argument('trials')
    ta = s.add_parser('tally'); ta.add_argument('trials'); ta.add_argument('--planned', type=int, default=0)
    ta.add_argument('--out', help='also write the summary to this file')
    pr = s.add_parser('progress'); pr.add_argument('trials'); pr.add_argument('layout')
    ad = s.add_parser('add'); ad.add_argument('trials')
    ad.add_argument('--layouts', default=str(KIT / 'eval/layouts_walk.csv'))
    ad.add_argument('--layout', required=True); ad.add_argument('--checkpoint', default='')
    ad.add_argument('--carry', action='store_true', help='measure physical gait for the carry sequence')
    ad.add_argument('--sha', default=''); ad.add_argument('--overrides', default='')
    ad.add_argument('--exit-code', default=''); ad.add_argument('--timing'); ad.add_argument('--trace')
    ad.add_argument('--success', choices=('0', '1'), required=True)
    ad.add_argument('--failure', default='', help='1-7, see FAILURES')
    ad.add_argument('--grasp-attempts', default=''); ad.add_argument('--intervention', choices=('0', '1'), default='0')
    ad.add_argument('--notes', default='')
    ad.add_argument('--color', default='', help='block colour used, overrides the layout colour (demo: any)')
    ad.add_argument('--stop-ruler-cm', default='', help='stop error measured with a ruler from the marked stop')
    ad.add_argument('--reached', choices=('', '0', '1'), default='')
    ad.add_argument('--grasp-held', choices=('', '0', '1'), default='')
    ad.add_argument('--active-s', default='', help='trial time when there is no timing file (demo --dry)')
    a = p.parse_args(argv)
    return dict(next=cmd_next, stop=cmd_stop, summary=cmd_summary, tally=cmd_tally, progress=cmd_progress,
                add=cmd_add)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
