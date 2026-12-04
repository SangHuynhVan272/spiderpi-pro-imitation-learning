"""Key frames of each phase for every trial of a recorded `video` session, for cutting into the report later.

    python tools/phase_stills.py SESSION_DIR [--video OBS.mp4 ...] [--video-offset S] [--crop W:H:X:Y] [--out DIR]
                                 [--p03 ID [--p03-out FILE]]

Per trial (folder OUT/<ID>/, default OUT = SESSION_DIR/stills):
  arm_<n>_<phase>.jpg    arm-camera frame (observation PNGs of the trace) nearest to the phase time
  phone_<n>_<phase>.jpg  frame cut with ffmpeg from the OBS recording at the same wall-clock moment (with --video)
  events.csv             phase, seconds from the first policy command, wall clock, files
  sheet.jpg              contact sheet: arm row, phone row, labelled
OUT/index.csv lists every still; OUT/sync.txt says how each video was aligned.

Phases (carry guard events in the trial's timing JSON, seconds from the first command):
  start · grasp (closing on the block that is then held) · home (arm at HOME, holding) · walk (half way to the stop)
  · release (gripper opening at the cup) · end (done, or failed)
  failed trials: start · grasp (first close) · retry (closed without the block) · end

Video alignment: OBS names files by their local start time (2026-11-30 16-30-12.mkv), an iPhone file carries its
start in creation_time; that is the first guess (both clocks NTP-synced).
Each trial logs the epoch of its START beep (notes `beep=`; older sessions only `start=HH:MM:SS`), and the beep
is in the recording's audio (desktop audio). The beeps found near their expected times fix the offset (median),
used only when they agree within 0.6 s (a phone mic far from the PC speaker picks up room noise instead).
--video-offset S adds S seconds by hand, e.g. for the phone stream lag in DroidCam.
--crop W:H:X:Y keeps only the phone part of a composite OBS frame (ffmpeg crop), e.g. 960:540:0:270.
--p03 ID: p03_rollout_sequence.jpg for the report, 4 phone frames of trial ID (grasp · HOME · walking · drop)
side by side; arm-camera frames when no video covers it.
"""
import argparse
import csv
import datetime
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_H = 240
NAVY = (27, 49, 82)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


# ---------------------------------------------------------------- trial timing

def first_command_unix(trace_dir):
    with open(Path(trace_dir) / 'ticks.jsonl') as f:
        for line in f:
            d = json.loads(line)
            if d.get('kind') == 'command':
                return d['unix_s']
    raise SystemExit(f'{trace_dir}: no command in ticks.jsonl')


def observation_frames(trace_dir):
    """[(unix_s, png path)] for the observations saved as PNG."""
    out = []
    with open(Path(trace_dir) / 'ticks.jsonl') as f:
        for line in f:
            if '"rgb_image"' not in line:
                continue
            d = json.loads(line)
            png = Path(trace_dir) / f"observation-{d['observation_index']:06d}.png"
            if png.is_file():
                out.append((d['unix_s'], png))
    return out


def guard_events(row):
    timing = row.get('timing', '')
    if timing and Path(timing).is_file():
        return (json.load(open(timing)).get('carry_guard') or {}).get('events', [])
    return []


def phases(events, active_s):
    """[(name, t)] key moments of one trial, seconds from the first command."""
    ev = [(e['t'], e['phase'], e['reason']) for e in events]
    first = lambda pred: next((t for t, p, r in ev if pred(p, r)), None)  # noqa: E731
    home = first(lambda p, r: p == 'walk')
    stop = first(lambda p, r: p == 'stop')
    rel = first(lambda p, r: p == 'release')
    done = first(lambda p, r: p == 'done')
    failed = first(lambda p, r: p == 'failed')
    closes = [t for t, p, r in ev if 'close commanded' in r or r.startswith('latch after align')]
    out = [('start', 0.0)]
    if home is not None:
        held = [t for t in closes if t <= home]
        if held:
            out.append(('grasp', held[-1] + 0.4))  # fingers closed on the block
        out.append(('home', home))
        if stop is not None:
            out.append(('walk', (home + stop) / 2))
        if rel is not None:
            out.append(('release', (rel + done) / 2 if done is not None else rel + 1.0))
        end = done
    else:
        if closes:
            out.append(('grasp', closes[0] + 0.4))
        retry = first(lambda p, r: p == 'retry_home')
        if retry is not None:
            out.append(('retry', retry))
        end = failed
    if end is None:
        try:
            end = float(active_s)
        except (TypeError, ValueError):
            end = None
    if end is not None:
        out.append(('end', end))
    return out


def beep_epoch(row):
    """Epoch of the START beep from the notes; None when only the second is known (then flagged coarse)."""
    notes = row.get('notes', '')
    m = re.search(r'beep=([0-9.]+)', notes)
    if m:
        return float(m.group(1)), False
    m = re.search(r'start=(\d\d):(\d\d):(\d\d)', notes)
    stamp = re.search(r'(\d{8})_\d{6}', Path(row['trace_dir']).name)
    if m and stamp:
        day = datetime.datetime.strptime(stamp.group(1), '%Y%m%d')
        t = day.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)))
        return t.timestamp() + 0.5, True
    return None, True


# ---------------------------------------------------------------- video alignment

def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:format_tags=creation_time',
                          '-of', 'json', str(path)], capture_output=True, text=True, check=True).stdout
    fmt = json.loads(out)['format']
    return float(fmt['duration']), fmt.get('tags', {}).get('creation_time')


def name_start(path):
    m = re.search(r'(\d{4})-(\d\d)-(\d\d)[ _T](\d\d)-(\d\d)-(\d\d)', Path(path).name)
    if not m:
        return None
    return datetime.datetime(*map(int, m.groups())).timestamp()


def audio_rms(path, rate=8000):
    """RMS of the audio in 10 ms windows (index i = i / 100 s into the file); empty when there is no audio."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vn', '-ac', '1', '-ar', str(rate),
                          '-af', 'highpass=f=500', '-f', 's16le', '-'], capture_output=True, check=False).stdout
    if not raw:
        return np.zeros(0)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    win = rate // 100
    n = len(x) // win
    return np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(axis=1)) + 1.0


def find_beep(rms, expected, reach):
    """Onset (s) of the sound burst nearest to `expected` within +-reach s: a 10 ms window at least 3x the local
    median whose previous window is below 2x; None when nothing stands out (room noise, talking)."""
    lo, hi = max(1, int((expected - reach) * 100)), min(len(rms), int((expected + reach) * 100))
    if hi - lo < 20:
        return None
    seg = rms[max(0, lo - 300):min(len(rms), hi + 300)]
    m = float(np.median(seg))
    hits = [i for i in range(lo, hi) if rms[i] > 3 * m and rms[i - 1] < 2 * m]
    if not hits:
        return None
    return min(hits, key=lambda i: abs(i / 100 - expected)) / 100


class Video:
    def __init__(self, path, beeps, manual_offset, log, crop=None):
        self.path = Path(path)
        self.crop = crop
        self.duration, created = probe(path)
        guess = name_start(path)
        how = 'file name'
        if guess is None and created:
            guess = datetime.datetime.fromisoformat(created.replace('Z', '+00:00')).timestamp()
            how = 'creation_time tag'
        if guess is None:
            guess = self.path.stat().st_mtime - self.duration
            how = 'file time minus duration'
        rms = audio_rms(path)
        diffs = []
        for epoch, coarse in beeps:
            expected = epoch - guess
            if not -3 <= expected <= self.duration + 3:
                continue
            onset = find_beep(rms, expected, 1.6 if coarse else 2.5)
            if onset is not None:
                diffs.append(onset - expected)
        consistent = len(diffs) >= 2 and max(diffs) - min(diffs) <= 0.6 or len(diffs) == 1
        shift = statistics.median(diffs) if diffs and consistent else 0.0
        self.start = guess - shift - manual_offset  # wall clock of video time 0
        log.append(f'{self.path.name}: start guess from {how} {fmt_clock(guess)}, {"audio" if len(rms) else "no audio"}, '
                   f'{len(diffs)} START beeps matched'
                   + (f', shift {shift:+.2f} s (spread {max(diffs) - min(diffs):.2f} s)' if diffs and consistent else
                      f', beeps not consistent (spread {max(diffs) - min(diffs):.2f} s): {how} time used' if diffs else
                      f', no beep matched: {how} time used')
                   + (f', manual offset {manual_offset:+.2f} s' if manual_offset else '')
                   + f'; covers {fmt_clock(self.start)}-{fmt_clock(self.start + self.duration)}')

    def at(self, wall):
        t = wall - self.start
        return t if 0 <= t <= self.duration - 0.05 else None

    def cut(self, t, out):
        crop = ['-vf', f'crop={self.crop}'] if self.crop else []
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.3f}', '-i', str(self.path), *crop, '-frames:v', '1',
                        '-q:v', '2', str(out)], check=True)
        return out.is_file()


def fmt_clock(epoch):
    return datetime.datetime.fromtimestamp(epoch).strftime('%H:%M:%S.%f')[:-4]


# ---------------------------------------------------------------- images

def tile(img, label, h=TILE_H):
    img = img.convert('RGB')
    img = img.resize((round(img.width * h / img.height), h))
    d = ImageDraw.Draw(img)
    size = max(18, h // 22)
    d.rectangle((0, 0, img.width, size + 8), fill=NAVY)
    d.text((size // 2, 3), label, fill='white', font=font(size))
    return img


def sheet(title, rows, out):
    rows = [r for r in rows if r]
    if not rows:
        return
    gap, head = 6, 40
    width = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    img = Image.new('RGB', (width, head + len(rows) * (TILE_H + gap)), 'white')
    ImageDraw.Draw(img).text((8, 8), title, fill=NAVY, font=font(22))
    y = head
    for r in rows:
        x = 0
        for t in r:
            img.paste(t, (x, y))
            x += t.width + gap
        y += TILE_H + gap
    img.save(out, quality=88)


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('session')
    p.add_argument('--video', nargs='*', default=[], help='OBS recording(s) of the session')
    p.add_argument('--video-offset', type=float, default=0.0, help='seconds added to the video time (stream lag)')
    p.add_argument('--crop', help='W:H:X:Y phone region of the OBS frame (default: whole frame)')
    p.add_argument('--out', help='default SESSION/stills')
    p.add_argument('--p03', help='trial id for p03_rollout_sequence.jpg')
    p.add_argument('--p03-out', help='default OUT/p03_rollout_sequence.jpg')
    a = p.parse_args(argv)

    session = Path(a.session)
    out_root = Path(a.out) if a.out else session / 'stills'
    out_root.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(session / 'trials.csv')))
    cases = {}
    if (session / 'cases.csv').is_file():
        cases = {c['id']: c for c in csv.DictReader(open(session / 'cases.csv'))}

    sync_log = []
    beeps = [b for b in (beep_epoch(r) for r in rows) if b[0] is not None]
    videos = [Video(v, beeps, a.video_offset, sync_log, a.crop) for v in a.video]

    index = []
    picked = {}
    for r in rows:
        tid = r['layout']
        trace = r['trace_dir']
        if not Path(trace, 'ticks.jsonl').is_file():
            print(f'{tid}: no trace, skipped', file=sys.stderr)
            continue
        base = first_command_unix(trace)
        frames = observation_frames(trace)
        folder = out_root / tid
        folder.mkdir(exist_ok=True)
        arm_row, phone_row, ev_rows = [], [], []
        for n, (name, t) in enumerate(phases(guard_events(r), r.get('active_s')), 1):
            wall = base + t
            arm_file = phone_file = ''
            if frames:
                u, png = min(frames, key=lambda f: abs(f[0] - wall))
                arm_file = folder / f'arm_{n}_{name}.jpg'
                Image.open(png).convert('RGB').save(arm_file, quality=92)
                arm_row.append(tile(Image.open(arm_file), f'{name}  {t:.1f} s'))
            for v in videos:
                vt = v.at(wall)
                if vt is not None:
                    phone_file = folder / f'phone_{n}_{name}.jpg'
                    if v.cut(vt, phone_file):
                        phone_row.append(tile(Image.open(phone_file), f'{name}  {t:.1f} s'))
                    else:
                        phone_file = ''
                    break
            ev_rows.append([name, f'{t:.2f}', fmt_clock(wall), Path(arm_file).name if arm_file else '',
                            Path(phone_file).name if phone_file else ''])
            index.append([tid, name, f'{t:.2f}', fmt_clock(wall), str(arm_file), str(phone_file)])
            picked[(tid, name)] = (arm_file, phone_file)
        with open(folder / 'events.csv', 'w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['phase', 't_s', 'wall_clock', 'arm', 'phone'])
            w.writerows(ev_rows)
        result = 'success' if r.get('success') == '1' else 'failure'
        cond = cases.get(tid, {}).get('condition') or r.get('block', '')
        sheet(f"{tid}  {cond}  {r.get('color', '')}  {result}  {r.get('active_s', '')} s", [arm_row, phone_row],
              folder / 'sheet.jpg')
        print(f'{tid}: {len(ev_rows)} phases, {len(arm_row)} arm, {len(phone_row)} phone -> {folder}')

    with open(out_root / 'index.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['trial', 'phase', 't_s', 'wall_clock', 'arm', 'phone'])
        w.writerows(index)
    (out_root / 'sync.txt').write_text('\n'.join(sync_log or ['no video given: arm-camera stills only']) + '\n')
    for line in sync_log:
        print(line)

    if a.p03:
        names = ['grasp', 'home', 'walk', 'release']
        labels = ['Grasp', 'Arm at HOME', 'Walking', 'Drop']
        files = [picked.get((a.p03, n), ('', '')) for n in names]
        use_phone = all(ph for _, ph in files)
        if not use_phone:
            print(f'p03: no phone frame for every phase of {a.p03}: arm-camera frames used', file=sys.stderr)
        tiles = []
        for (arm, ph), label in zip(files, labels):
            src = ph if use_phone else arm
            if not src:
                raise SystemExit(f'p03: {a.p03} has no {label} frame')
            tiles.append(tile(Image.open(src), label, h=900))
        gap = 10
        img = Image.new('RGB', (sum(t.width for t in tiles) + gap * 3, tiles[0].height), 'white')
        x = 0
        for t in tiles:
            img.paste(t, (x, 0))
            x += t.width + gap
        dest = Path(a.p03_out) if a.p03_out else out_root / 'p03_rollout_sequence.jpg'
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, quality=90)
        print('saved', dest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
