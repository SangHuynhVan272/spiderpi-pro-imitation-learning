"""Carry v1 recording plan (20/11): 50 episodes, block always on the 6x6 cm black pad at the start.

    python tools/make_carry_plan.py [OUT_CSV]   (default eval/recording_plan_carry_v1.csv)
Varied per episode: block colour (3, cycled), block yaw (0 along the line on 3/10, else +-10/15/30, 45), block offset
inside the pad (4 cm block in 6 cm pad: up to ~1 cm; centre when |yaw| >= 30, no room), robot start (centre / 3 cm
left / right, nose +-10 deg). The 'prompt' column is shown by the recorder at the start of each episode.
"""
import collections
import csv
import sys

COLORS = ['do', 'xanh duong', 'xanh la']
YAWS = [0, 15, 0, -15, 30, 0, -30, 45, 10, -10]
OFFSETS = ['giua', 'xa', 'trai', 'gan', 'phai']
STARTS = [(0, 0), (-3, 0), (3, 0), (0, -10), (0, 10)]
OFFSET_TEXT = {'giua': 'giua o den', 'xa': 'sat mep xa', 'gan': 'sat mep gan', 'trai': 'sat mep trai',
               'phai': 'sat mep phai'}


def plan(n=50):
    rows, k = [], 0
    for i in range(n):
        color, yaw = COLORS[i % 3], YAWS[i % 10]
        if abs(yaw) < 30:
            off, k = OFFSETS[k % 5], k + 1
        else:
            off = 'giua'
        lat, syaw = STARTS[(i + i // 10) % 5]
        yt = 'thang theo line' if yaw == 0 else f"xoay {abs(yaw)} do {'phai' if yaw > 0 else 'trai'}"
        st = ('robot giua line' if lat == 0 else f"robot lech {'trai' if lat < 0 else 'phai'} {abs(lat)} cm") + ', ' + \
             ('mui thang' if syaw == 0 else f"mui xoay {'trai' if syaw < 0 else 'phai'} {abs(syaw)} do")
        rows.append(dict(episode=i, color=color, block_yaw_deg=yaw, block_offset=off, start_lateral_cm=lat,
                         start_yaw_deg=syaw, prompt=f'Khoi {color.upper()}, {yt}, {OFFSET_TEXT[off]}; {st}'))
    return rows


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'eval/recording_plan_carry_v1.csv'
    rows = plan()
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in ('color', 'block_yaw_deg', 'block_offset'):
        print(key, dict(collections.Counter(r[key] for r in rows)))
    print('start', dict(collections.Counter((r['start_lateral_cm'], r['start_yaw_deg']) for r in rows)))
