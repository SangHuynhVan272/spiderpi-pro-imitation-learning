"""tools/relabel_carry.py on a synthetic carry episode: phases found, waits cut to 1 s, walk gaps filled (intent)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kit5_walk_act/tools'))
import relabel_carry as rc  # noqa: E402

HOME = np.array([500, 615, 80, 200, 111.])


def episode():
    rows = []  # (arm 5, gait action 3, gait state 3)
    arm = HOME.copy()
    def add(n, gait=(0, 0, 0), state=(0, 0, 0)):
        for _ in range(n): rows.append((arm.copy(), gait, state))
    add(5)                                   # 0-4 START frame + reaction
    for _ in range(20):                      # 5-24 grasp: arm moves down, gripper closes
        arm[1] += 5; arm[4] = min(655, arm[4] + 30); add(1)
    add(45)                                  # 25-69 operator waits 3 s before START
    for _ in range(5):                       # 70-74 ramp back to HOME, gripper kept
        arm[:4] += (HOME[:4] - arm[:4]) / max(1, 5 - _); add(1)
    arm[:4] = HOME[:4]
    add(30)                                  # 75-104 waits 2 s at HOME
    add(15, (1, 0, 0), (1, 0, 0))            # 105-119 walk
    add(20, (0, 0, 0), (1, 0, 0))            # 120-139 tapped gap (legs finish the step)
    add(15, (1, 0, 0), (1, 0, 0))            # 140-154 walk
    add(45)                                  # 155-199 stopped, waits 3 s
    for _ in range(12):                      # 200-211 release (latched open)
        arm[4] = max(99, arm[4] - 50); add(1)
    add(60)                                  # 212-271 tail 4 s
    A = np.array([np.r_[a, g] for a, g, _ in rows], dtype=float)
    S = np.array([np.r_[a, s] for a, _, s in rows], dtype=float)
    return A, S


def test_phases_and_cuts():
    A, S = episode()
    p = rc.phases(A, S, HOME)
    assert p['first'] == 105 and p['last'] == 154 and p['release'] == 200
    assert 70 <= p['ramp'] <= 71 and p['idle'] == 24 and 74 <= p['reach'] <= 75
    gait, frames, info = rc.plan(A, S, HOME, keep_wait_s=1.0)
    assert (gait[120:140, 0] == 1).all() and info['filled'] == 20  # intent: the gap keeps walking
    kept = set(frames)
    assert set(range(25, 40)) <= kept and not set(range(41, p['ramp'])) & kept  # 3 s wait -> 1 s
    assert set(range(p['reach'], p['reach'] + 15)) <= kept and not set(range(p['reach'] + 15, 105)) & kept
    assert set(range(105, 155)) <= kept and set(range(200, 212)) <= kept  # walk and release kept whole
    assert max(frames) < len(A) - 30  # tail trimmed
    assert gait[200:, :].max() == 0  # nothing walks after the stop


def test_no_walk_episode_is_copied_whole():
    A, S = episode()
    A[:, 5:] = 0
    gait, frames, info = rc.plan(A, S, HOME)
    assert frames == list(range(len(A))) and info == dict(no_walk=1)


def test_offline_carry_gate_passes_a_perfect_copy_and_fails_a_stand_still_policy():
    import offline_carry_probe as probe
    A, S = episode()
    gait, frames, _ = rc.plan(A, S, HOME)
    A = A.copy(); A[:, 5:] = gait
    assert probe.gate(A, A.copy(), HOME)['gate_pass']
    still = A.copy(); still[:, 5:] = 0
    out = probe.gate(A, still, HOME)
    assert not out['gate_pass'] and out['walk_frac'] == 0
    early = A.copy(); early[110:, 4] = 99  # opens while walking
    assert probe.gate(A, early, HOME)['released_while_walking']


def test_approach_pauses_cut_to_keep_but_motion_and_close_kept():
    A, S = episode()  # the arm leaves HOME at frame 5, the gripper passes 200 at frame 8
    A = np.insert(A, [6] * 40, A[5], axis=0)  # 40 frames (2.7 s) hovering mid-approach, command unchanged
    S = np.insert(S, [6] * 40, S[5], axis=0)
    gait, frames, info = rc.plan(A, S, HOME, keep_wait_s=1.0, keep_approach_pause_s=0.5)
    kept = set(frames)
    assert info['approach_cut'] == 40 - 8  # round(0.5 s * 15) = 8 frames of the hover stay
    assert set(range(5, 14)) <= kept and not set(range(14, 46)) & kept
    close = int(np.nonzero(A[:, 4] > 200)[0][0])
    assert set(range(46, close + 1)) <= kept  # the moving approach frames and the close itself
    _, frames_off, info_off = rc.plan(A, S, HOME, keep_wait_s=1.0)
    assert info_off['approach_cut'] == 0 and set(range(5, 46)) <= set(frames_off)
