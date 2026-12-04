"""Grasp style pilot (22/11): compare the grasp phase of pilot datasets, one per style.

    python tools/compare_grasp_styles.py OUT_DIR data/spiderpi_carry_v3_pilotA data/spiderpi_carry_v3_pilotB [...]

Per episode, from HOME (arm leaves it) to the first gripper close, on the recorded actions:
  approach_s, still_frac (frames the arm command did not change), longest_pause_s, closes (R2 presses; >1 = regrasp),
  hold_fb (gripper feedback 1 s after the close; ~425 = block held, >= 590 = empty), pitch_deg at the close (arm_ik),
  block_visible (share of approach frames where a coloured block is seen in the arm camera, saturation mask).
Writes OUT_DIR/grasp_styles.csv and OUT_DIR/grasp_styles.jpg (camera frames at 0 %, 50 %, 90 % of the approach and
at the close, one row per episode). F's data (82 episodes, all pitch -35..-77 deg) is the reference.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HOME = np.array([499, 470, 60, 240], dtype=float)
JOINTS = ("base", "shoulder", "elbow", "wrist", "gripper")
FPS = 15


def pitch(arm):
    from lerobot_teleoperator_spiderpi.arm_ik import forward
    return float(forward(dict(zip(JOINTS, arm)))[3])


def block_seen(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 110, 60), (179, 255, 255))
    return mask.mean() / 255 > 0.01


def episode_rows(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(f"local/{Path(root).name}", root=root, video_backend="pyav")
    hf = ds.hf_dataset.with_format("numpy")
    key = next(k for k in ds.meta.features if k.startswith("observation.images"))
    for ep in range(ds.meta.total_episodes):
        s, e = int(ds.meta.episodes["dataset_from_index"][ep]), int(ds.meta.episodes["dataset_to_index"][ep])
        A = np.stack(hf[s:e]["action"]).astype(float)
        S = np.stack(hf[s:e]["observation.state"]).astype(float)
        closed = A[:, 4] > 200
        if not closed.any():
            yield dict(dataset=Path(root).name, episode=ep, note="no close"), []
            continue
        c = int(np.argmax(closed))
        away = np.nonzero(np.abs(A[:c, :4] - HOME).max(1) >= 5)[0]
        a0 = int(away[0]) if len(away) else 0
        d = np.abs(np.diff(A[a0:c + 1, :4], axis=0)).max(1)
        run = longest = 0
        for still in d < 0.5:
            run = run + 1 if still else 0
            longest = max(longest, run)
        picks = sorted({a0, a0 + (c - a0) // 2, a0 + int(0.9 * (c - a0)), c})
        frames = [(ds[s + i][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for i in picks]
        step = max(1, (c - a0) // 20)
        seen = [block_seen((ds[s + i][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
                for i in range(a0, c + 1, step)]
        presses = int(np.sum(np.diff(closed.astype(int)) == 1) + closed[0])
        yield dict(dataset=Path(root).name, episode=ep, approach_s=round((c - a0) / FPS, 1),
                   still_frac=round(float((d < 0.5).mean()), 2), longest_pause_s=round(longest / FPS, 1),
                   closes=presses, hold_fb=round(float(S[min(c + FPS, len(S) - 1), 4])),
                   pitch_deg=round(pitch(A[c, :5])), block_visible=round(float(np.mean(seen)), 2),
                   episode_s=round(len(A) / FPS, 1)), frames


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, strips = [], []
    for root in sys.argv[2:]:
        for row, frames in episode_rows(root):
            rows.append(row)
            if frames:
                tiles = [Image.fromarray(f).resize((240, 180)) for f in frames]
                strip = Image.new("RGB", (240 * 4, 200), "white")
                for i, t in enumerate(tiles):
                    strip.paste(t, (240 * i, 20))
                ImageDraw.Draw(strip).text((4, 4), f"{row['dataset']} ep{row['episode']}  pitch {row['pitch_deg']} deg  "
                                           f"approach {row['approach_s']} s  hold fb {row['hold_fb']}", fill="black")
                strips.append(strip)
    table = pd.DataFrame(rows)
    table.to_csv(out / "grasp_styles.csv", index=False)
    print(table.to_string(index=False))
    if strips:
        sheet = Image.new("RGB", (960, 200 * len(strips)), "white")
        for i, strip in enumerate(strips):
            sheet.paste(strip, (0, 200 * i))
        sheet.save(out / "grasp_styles.jpg", quality=85)


if __name__ == "__main__":
    main()
