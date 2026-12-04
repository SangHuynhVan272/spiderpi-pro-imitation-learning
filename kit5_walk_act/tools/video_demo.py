"""CSV helpers for the recorded carry demo session (scripts/15_eval_carry_v4.sh video). Pure Python, no LeRobot.

    video_demo.py list     CASES_CSV TRIALS_CSV          cases not logged yet: id, group, colour, condition (tab-separated)
    video_demo.py layouts  CASES_CSV OUT_CSV             layouts file for 09_eval_walk.sh (one layout per case)
    video_demo.py progress TRIALS_CSV ID                 one line after a trial, with the running total
    video_demo.py summary  CASES_CSV TRIALS_CSV [--out]  final table and rates (English, for the recording)
    video_demo.py append-demo TRIALS_CSV ID CUMULATIVE SESSION   copy a demo trial to demo_trials.csv (next DEMOnn)

CASES_CSV columns: id,group,color,condition (group standard|variation, color red|green, no commas inside fields).
TRIALS_CSV is the walk_trial_log.py file: the case id is its `layout` column.
"""
import argparse
import csv
import datetime
import sys
from pathlib import Path

GROUPS = ('standard', 'variation', 'demo')  # demo: free trials (15_eval_carry_v4.sh demo --N), color any, condition -
COLORS = ('red', 'green')


def read_cases(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['id', 'group', 'color', 'condition']:
            raise SystemExit(f'{path}: expected columns id,group,color,condition')
        rows = list(reader)
    seen = set()
    for r in rows:
        if not r['id'] or r['id'] in seen:
            raise SystemExit(f'{path}: empty or repeated id {r["id"]!r}')
        if r['group'] not in GROUPS or r['color'] not in COLORS + ('any',) or not r['condition']:
            raise SystemExit(f'{path}: bad row {r}')
        if any('\t' in v for v in r.values()):
            raise SystemExit(f'{path}: tab inside a field')
        seen.add(r['id'])
    if not rows:
        raise SystemExit(f'{path}: no cases')
    return rows


def read_trials(path):
    """Last logged row per case id."""
    if not Path(path).is_file():
        return {}
    with open(path, newline='') as f:
        return {r['layout']: r for r in csv.DictReader(f)}


def fmt_time(value):
    try:
        return f'{float(value):.1f}'
    except (TypeError, ValueError):
        return '-'


def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else '0/0'


def cmd_list(a):
    done = read_trials(a.trials)
    for r in read_cases(a.cases):
        if r['id'] not in done:
            print('\t'.join((r['id'], r['group'], r['color'], r['condition'])))
    return 0


def cmd_layouts(a):
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(['layout', 'start', 'heading', 'cell', 'block', 'color'])
        for r in read_cases(a.cases):
            w.writerow([r['id'], r['group'], '-', '-', r['condition'], r['color']])
    return 0


def cmd_progress(a):
    rows = read_trials(a.trials)
    r = rows.get(a.id)
    if r is None:
        return 1
    ok = sum(x['success'] == '1' for x in rows.values())
    result = 'TRUE ' if r['success'] == '1' else 'FALSE'
    print(f"→ {a.id}  {result}  {r['color']:<5}  {fmt_time(r['active_s']):>5} s   Running total: {ok}/{len(rows)}")
    return 0


MAX_COLUMNS = 64  # the terminal is recorded at half of a 1080p frame
CONDITION_MAX = MAX_COLUMNS - (4 + 1 + 9 + 2 + 2 + 6 + 2 + 6 + 1 + 8)  # 23


def short(text, width):
    return text if len(text) <= width else text[:width - 1] + '…'


def summary_lines(cases, trials):
    run = [(i, c, trials[c['id']]) for i, c in enumerate(cases, 1) if c['id'] in trials]
    if all(c['group'] == 'demo' for c in cases):  # free demo: no plan, so no group or condition columns
        lines = ['', f'SUMMARY  {datetime.date.today():%Y-%m-%d}', '', f"{'#':<4} {'Colour':<6}  {'Result':<6} {'Time (s)':>8}", '-' * 27]
        for _, c, t in run:
            lines.append(f"{c['id']:<4} {t['color']:<6}  {'true' if t['success'] == '1' else 'false':<6} "
                         f"{fmt_time(t['active_s']):>8}")
        lines.append('')
        return lines + totals_lines(cases, run)
    width = min(CONDITION_MAX, max([len('Condition')] + [len(c['condition']) for _, c, _ in run]))
    lines = ['', f'SUMMARY  {datetime.date.today():%Y-%m-%d}', '',
             f"{'#':<4} {'Group':<9}  {'Condition':<{width}}  {'Colour':<6}  {'Result':<6} {'Time (s)':>8}",
             '-' * (4 + 1 + 9 + 2 + width + 2 + 6 + 2 + 6 + 1 + 8)]
    for _, c, t in run:
        result = 'true' if t['success'] == '1' else 'false'
        lines.append(f"{c['id']:<4} {c['group']:<9}  {short(c['condition'], width):<{width}}  {t['color']:<6}  "
                     f"{result:<6} {fmt_time(t['active_s']):>8}")
    lines.append('')
    return lines + totals_lines(cases, run)


def totals_lines(cases, run):
    lines = []

    def rate(rows):
        return pct(sum(t['success'] == '1' for _, _, t in rows), len(rows))

    for group in GROUPS[:2]:
        part = [x for x in run if x[1]['group'] == group]
        if part:
            lines.append(f'{group.capitalize() + ":":<11}{rate(part)}')
    lines.append(f"{'Total:':<11}{rate(run)}")
    colours = []
    for colour in COLORS:
        part = [x for x in run if x[2]['color'] == colour]
        if part:
            colours.append(f'{colour} {rate(part)}')
    if colours:
        lines.append(f"{'By colour:':<11}" + ',  '.join(colours))
    times = []
    for _, _, t in run:
        try:
            if t['success'] == '1':
                times.append(float(t['active_s']))
        except (TypeError, ValueError):
            pass
    if times:
        lines.append(f'Mean time of successful trials: {sum(times) / len(times):.1f} s')
    if len(run) < len(cases):
        lines.append(f'Stopped after {len(run)} of {len(cases)} planned trials.')
    return lines


def cmd_append_demo(a):
    """Copy one demo trial to the cumulative demo_trials.csv as the next DEMOnn (session name in the notes)."""
    row = read_trials(a.trials).get(a.id)
    if row is None:
        return 1
    path = Path(a.cumulative)
    old, fields = [], list(row)
    if path.is_file():
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            old, fields = list(reader), reader.fieldnames or fields
    layout = f"DEMO{1 + sum(r.get('layout', '').startswith('DEMO') for r in old):02d}"
    row = dict(row, layout=layout, trial_id=f'{layout}_01', notes=f"{row.get('notes', '')} session={a.session} {a.id};")
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if not old and path.stat().st_size == 0:
            w.writeheader()
        w.writerow(row)
    return 0


def cmd_summary(a):
    text = '\n'.join(summary_lines(read_cases(a.cases), read_trials(a.trials)))
    print(text)
    if a.out:
        Path(a.out).write_text(text.lstrip('\n') + '\n')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('list'); x.add_argument('cases'); x.add_argument('trials')
    x = s.add_parser('layouts'); x.add_argument('cases'); x.add_argument('out')
    x = s.add_parser('progress'); x.add_argument('trials'); x.add_argument('id')
    x = s.add_parser('summary'); x.add_argument('cases'); x.add_argument('trials'); x.add_argument('--out')
    x = s.add_parser('append-demo'); x.add_argument('trials'); x.add_argument('id'); x.add_argument('cumulative')
    x.add_argument('session')
    a = p.parse_args(argv)
    return {'list': cmd_list, 'layouts': cmd_layouts, 'progress': cmd_progress, 'summary': cmd_summary,
            'append-demo': cmd_append_demo}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
