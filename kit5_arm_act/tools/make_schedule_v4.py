#!/usr/bin/env python3
"""Draft recording schedule for spiderpi_stand_v4 (= copy of v2 episodes 0-47 + these corrections).

    make_schedule_v4.py > evidence/03_recording/recording_schedule_v4.csv

Groups (see PLAN_V4_20261118.vi.md):
  P  free placement anywhere in B4-E5 with natural rotation, stratified so every 2.3 x 4 cm strip gets one
  R  right side rotated 20-30 deg and two 45 deg diamonds (where B failed 0/4)
  Q  recovery: block already spun ~45 deg where failed grasps leave it (row 5/6 and E/F edges); reach check first
Held out for evaluation: D4 centre and the C5/D5 boundary (no point within 1.5 cm).
paper_xy_cm: origin at the near-left corner of the black frame, x toward column F, y toward row 6.
rot_deg: + = counter-clockwise seen from above.
"""
import csv
import random
import sys

SEED = 20261118
HELD_OUT = [(17.5, 17.5), (15.0, 22.5)]
COLOURS = ["xanh_la", "xanh_duong", "do"]


def cell(x, y):
    return f"{'ABCDEF'[min(5, int(x // 5))]}{min(6, int(y // 5) + 1)}"


def far_from_held_out(x, y):
    return all((x - hx) ** 2 + (y - hy) ** 2 >= 1.5 ** 2 for hx, hy in HELD_OUT)


def main():
    rng = random.Random(SEED)
    rows = []
    xs = [7.0 + i * 16.0 / 7 for i in range(8)]  # 7 strips across B..E centres (x 7-23)
    for y_low, y_high in ((16.0, 20.0), (20.0, 24.0)):  # row 4 half and row 5 half incl. the 4/5 boundary
        for x_low, x_high in zip(xs, xs[1:]):
            while True:
                x, y = rng.uniform(x_low, x_high), rng.uniform(y_low, y_high)
                if far_from_held_out(x, y):
                    break
            rows.append(("P", x, y, rng.choice([-1, 1]) * rng.uniform(0, 30), "dat tu do; can giua hai ngon roi moi kep"))
    for x, y, rot in ((17.5, 22.5, 25), (17.5, 22.5, -25), (22.5, 22.5, 20), (22.5, 22.5, -30),
                      (22.5, 17.5, 25), (20.0, 17.5, -20), (17.5, 22.5, 45), (22.5, 22.5, 45)):
        rows.append(("R", x, y, rot, "ben phai xoay; xoay base cho ngon song song mat khoi neu duoc"))
    for x, y in ((12.0, 25.5), (17.0, 25.5), (21.0, 25.5), (24.5, 18.0), (24.5, 22.0), (6.0, 21.0)):
        rows.append(("Q", x, y, 45, "khoi da xoay ~45 do o mep (cho lan gap hong de lai); thu tam voi truoc"))
    seen = {}
    for i, row in enumerate(rows):  # colours cycle inside each group, green first (weakest colour on 18/11)
        seen[row[0]] = seen.get(row[0], -1) + 1
        rows[i] = (*row, COLOURS[seen[row[0]] % 3])
    order = list(range(len(rows)))
    rng.shuffle(order)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["episode_index", "group", "paper_xy_cm", "near_cell", "rot_deg", "color", "note"])
    for k, i in enumerate(order):
        group, x, y, rot, note, colour = rows[i]
        out.writerow([48 + k, group, f"{x:.1f};{y:.1f}", cell(x, y), f"{rot:+.0f}", colour, note])


if __name__ == "__main__":
    main()
