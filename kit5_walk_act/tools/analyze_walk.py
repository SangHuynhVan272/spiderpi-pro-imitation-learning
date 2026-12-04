"""Frame-by-frame review of a walk filmed with kit5_walk_act/pi/cam_stream.py and marked with mark_start.sh.

    python analyze_walk.py FRAMES_DIR   (a local copy of ~/kit5walk/frames/<stamp>/, rsync -a keeps the mtimes)

Each saved JPEG's mtime is the Pi time it was written; marks.txt holds "N <Pi epoch>" per Enter. For every run
(from one mark to the next) it prints the pad presses as segments (boot-pad legs mapping: left stick / D-pad =
forward, back, side steps; L2/R2 = turn) and, per frame, where the floor tape and the AprilTag are in the image:
  line_x  : x (px) of the dark tape at image row 240, 320 = image centre (lateral offset of the robot)
  line_deg: tape angle from vertical (deg; + = tape leans right going up = robot heading left of the tape)
  tag     : AprilTag id, centre (px) and edge angle when visible
Writes run_<N>.csv and run_<N>_sheet.jpg (key frames) into FRAMES_DIR.
"""
import csv
import math
import os
import sys
from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np

L2, R2 = 6, 7  # "USB WirelessGamepad" uses the vendor default map (kit5_pad_service.VENDOR_DEFAULT)
DICTS = [cv2.aruco.DICT_APRILTAG_36h11, cv2.aruco.DICT_APRILTAG_25h9, cv2.aruco.DICT_APRILTAG_16h5]
DETECTORS = [cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(d), cv2.aruco.DetectorParameters())
             for d in DICTS]


def command(axes, buttons, hat):
    lx, ly = (list(axes) + [0.0, 0.0])[:2]
    hat = tuple(hat[0]) if hat else (0, 0)
    out = []
    if ly < -.5 or hat == (0, 1):
        out.append("TIEN")
    elif ly > .5 or hat == (0, -1):
        out.append("LUI")
    if lx < -.5 or hat == (-1, 0):
        out.append("TRAI")
    elif lx > .5 or hat == (1, 0):
        out.append("PHAI")
    if L2 in buttons:
        out.append("QUAY_TRAI")
    if R2 in buttons:
        out.append("QUAY_PHAI")
    return "+".join(out)


def tape(gray):
    """Dark tape centre x at rows 160 and 320 (centroid of dark pixels in the row band) -> (x at 240, angle)."""
    xs = []
    for row in (160, 320):
        band = gray[row - 6:row + 6, 60:580]
        dark = band < max(60, np.percentile(band, 5) + 10)
        cols = np.nonzero(dark.any(axis=0))[0]
        if len(cols) < 5 or len(cols) > 120:  # nothing, or a shadow/leg instead of a ~40 px tape
            return None, None
        xs.append(60 + float(np.median(cols)))
    x_top, x_bottom = xs
    angle = math.degrees(math.atan2(x_top - x_bottom, 160))
    return round((x_top + x_bottom) / 2, 1), round(angle, 1)


def tag(gray):
    for det in DETECTORS:
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None and len(ids):
            c = corners[0][0]
            centre = c.mean(axis=0)
            edge = c[1] - c[0]
            return int(ids[0][0]), round(float(centre[0]), 1), round(float(centre[1]), 1), \
                round(math.degrees(math.atan2(edge[1], edge[0])), 1)
    return None


def main(folder):
    folder = Path(folder)
    rows = [r for r in csv.DictReader((folder / "frames.csv").open()) if (folder / r["file"]).exists()]
    for r in rows:
        r["epoch"] = os.path.getmtime(folder / r["file"])
    marks = [float(line.split()[1]) for line in (folder / "marks.txt").read_text().split("\n") if line.strip()]
    for n, start in enumerate(marks, 1):
        end = marks[n] if n < len(marks) else float("inf")
        run = [r for r in rows if start <= r["epoch"] < end]
        print(f"\n=== Lan {n}: {len(run)} khung, {run[-1]['epoch'] - start:.1f} s sau Enter ===" if run else
              f"\n=== Lan {n}: khong co khung ===")
        if not run:
            continue
        table, segments, current = [], [], None
        for r in run:
            t = r["epoch"] - start
            cmd = command(literal_eval(r["axes"]), literal_eval(r["buttons_down"]), literal_eval(r["hat"]))
            gray = cv2.cvtColor(cv2.imread(str(folder / r["file"])), cv2.COLOR_BGR2GRAY)
            lx, la = tape(gray)
            tg = tag(gray)
            table.append(dict(t=round(t, 2), file=r["file"], cmd=cmd, line_x=lx, line_deg=la,
                              tag=None if tg is None else tg[0], tag_x=None if tg is None else tg[1],
                              tag_y=None if tg is None else tg[2], tag_deg=None if tg is None else tg[3]))
            if current is None or cmd != current["cmd"]:
                current = dict(cmd=cmd, t0=t, t1=t, first=len(table) - 1, last=len(table) - 1)
                segments.append(current)
            current["t1"], current["last"] = t, len(table) - 1
        with (folder / f"run_{n}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)

        def where(i):
            row = table[i]
            parts = []
            if row["line_x"] is not None:
                parts.append(f"bang x={row['line_x']:.0f} ({row['line_x'] - 320:+.0f}px) goc={row['line_deg']:+.1f}")
            if row["tag"] is not None:
                parts.append(f"tag{row['tag']} ({row['tag_x']:.0f},{row['tag_y']:.0f}) {row['tag_deg']:+.0f}deg")
            return "; ".join(parts) or "khong thay bang/tag"

        presses = [s for s in segments if s["cmd"]]
        print(f"So lan nhan: {len(presses)}; bat dau nhan dau tien sau Enter: "
              f"{presses[0]['t0']:.1f} s" if presses else "Khong nhan nut nao")
        print(f"  Luc Enter: {where(0)}")
        keys = [0]
        for s in segments:
            if not s["cmd"]:
                continue
            print(f"  {s['t0']:6.1f}-{s['t1']:6.1f} s  {s['cmd']:<12} truoc: {where(s['first'])}")
            print(f"  {'':15}{'':12} sau : {where(min(s['last'] + 3, len(table) - 1))}")
            keys.append(min(s["last"] + 3, len(table) - 1))
        print(f"  Cuoi lan: {where(len(table) - 1)}")
        keys.append(len(table) - 1)
        keys = sorted(set(keys))[:24]
        tiles = []
        for i in keys:
            im = cv2.resize(cv2.imread(str(folder / table[i]["file"])), (240, 180))
            cv2.putText(im, f"{table[i]['t']:.1f}s {table[i]['cmd']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (0, 0, 255), 1)
            tiles.append(im)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)])
        cv2.imwrite(str(folder / f"run_{n}_sheet.jpg"), sheet)


if __name__ == "__main__":
    main(sys.argv[1])
