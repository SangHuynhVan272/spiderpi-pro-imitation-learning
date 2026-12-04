"""One clip per trial of a recorded `video` session, for editing the report video.

    python tools/cut_trial_clips.py SESSION_DIR VIDEO [--label terminal|phone] [--no-arm] [--out DIR] [--tail S]

OUT (default SESSION_DIR/clips):
  <ID>_<label>.mp4   the recording (OBS terminal, or the phone) from 1 s before the START beep to --tail s (default 20) after the trial
                     ends (answers typed), cut before the next beep; 30 fps, audio kept
  <ID>_armcam.mp4    the arm camera of the trial at real speed (trace PNGs, ~3.75 fps held to 15 fps), labelled
                     with the trial, condition and the time since the first policy command
  clips_<label>.csv  per trial: result, time, where each clip starts in the OBS file, and where the arm clip
                     starts inside the terminal clip (to lay the two side by side)
The OBS file is aligned with the logged START beeps (tools/phase_stills.py, Video).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_stills as ps  # noqa: E402

FPS = 15


def mmss(t):
    return f'{int(t // 60)}:{t % 60:05.2f}'


def cut_terminal(video, t0, t1, out):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t0:.3f}', '-i', str(video.path), '-t', f'{t1 - t0:.3f}',
                    '-r', '30', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(out)], check=True)


def arm_clip(frames, base, label, out):
    """frames: [(unix_s, png)]; frame k of the clip shows the last PNG at or before base + k / FPS."""
    t_end = frames[-1][0] - base + 0.5
    first = Image.open(frames[0][1])
    w, h = first.size
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    big, small = ps.font(26), ps.font(22)
    j, cache = 0, {}
    for k in range(int(t_end * FPS) + 1):
        t = k / FPS
        while j + 1 < len(frames) and frames[j + 1][0] - base <= t:
            j += 1
        if j not in cache:
            cache.clear()
            cache[j] = Image.open(frames[j][1]).convert('RGB')
        im = cache[j].copy()
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, w, 38), fill=ps.NAVY)
        d.text((10, 5), label, fill='white', font=big)
        d.rectangle((w - 120, h - 40, w, h), fill=ps.NAVY)
        d.text((w - 110, h - 35), f'{t:5.1f} s', fill='white', font=small)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f'ffmpeg failed for {out}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('session')
    p.add_argument('video')
    p.add_argument('--out')
    p.add_argument('--tail', type=float, default=20.0)
    p.add_argument('--label', default='terminal', help='clip name suffix: terminal (OBS) or phone')
    p.add_argument('--no-arm', action='store_true', help='do not (re)make the arm-camera clips')
    a = p.parse_args(argv)
    session = Path(a.session)
    out = Path(a.out) if a.out else session / 'clips'
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(session / 'trials.csv')))
    cases = {c['id']: c for c in csv.DictReader(open(session / 'cases.csv'))} if (session / 'cases.csv').is_file() else {}
    beeps = [ps.beep_epoch(r) for r in rows]
    log = []
    video = ps.Video(a.video, [b for b in beeps if b[0] is not None], 0.0, log)
    print(log[0])
    table = []
    for i, (r, (beep, _)) in enumerate(zip(rows, beeps)):
        tid = r['layout']
        base = ps.first_command_unix(r['trace_dir'])
        end = dict(ps.phases(ps.guard_events(r), r['active_s']))['end']
        t0 = max(0.0, beep - 1.0 - video.start)
        t1 = base + end + a.tail - video.start
        if i + 1 < len(rows) and beeps[i + 1][0] is not None:
            t1 = min(t1, beeps[i + 1][0] - 1.5 - video.start)
        t1 = min(t1, video.duration)
        result = 'success' if r['success'] == '1' else 'failure'
        cond = cases.get(tid, {}).get('condition') or r.get('block', '')
        cut_terminal(video, t0, t1, out / f'{tid}_{a.label}.mp4')
        frames = ps.observation_frames(r['trace_dir'])
        if not a.no_arm:
            arm_clip(frames, base, f'{tid}  {cond}  ·  {result}', out / f'{tid}_armcam.mp4')
        table.append([tid, cond, r['color'], result, r['active_s'], mmss(t0), mmss(t1),
                      f'{base - video.start - t0:.2f}', mmss(base - video.start)])
        print(f'{tid}: {a.label} {mmss(t0)}-{mmss(t1)}, arm clip starts {base - video.start - t0:.1f} s into it')
    with open(out / f'clips_{a.label}.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['trial', 'condition', 'color', 'result', 'time_s', 'clip_from', 'clip_to',
                    'armcam_starts_in_clip_s', 'robot_starts_in_video'])
        w.writerows(table)
    return 0


if __name__ == '__main__':
    sys.exit(main())
