"""Copy a walk dataset with the 3 gait channels of observation.state set to 0 (walk v2, 19/11/2026).

    python tools/mask_gait_state.py SRC_ROOT OUT_ROOT

Why: walk v1 copied its own leg state (P(walk | legs walking) 0.82, P(walk | legs standing) 0.022 in the 40 walk
episodes); on the robot it stopped one beat near the station and never moved again (evidence/06_eval). With the
gait state constant 0 the policy must decide walk / stop / arm from the camera. `action` keeps all 8 channels, so the
policy still drives the legs; the setup contract, features and videos are unchanged (videos are copied as files).
Stats of the masked channels: mean 0, std 1, min/max/quantiles 0, so the normalised input is exactly 0 and the
inference side (tools/walk_rollout.py --zero-gait-state) feeds the same 0. The source dataset is only read.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GAIT = slice(5, 8)


def main(src, out):
    src, out = Path(src), Path(out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new name')
    info = json.loads((src / 'meta/info.json').read_text())
    names = info['features']['observation.state']['names']
    assert names[5:8] == ['gait.vx', 'gait.vy', 'gait.wz'], names
    shutil.copytree(src, out)
    for f in sorted((out / 'data').rglob('*.parquet')):
        d = pd.read_parquet(f)
        s = np.stack(d['observation.state'].values).astype(np.float32)
        s[:, GAIT] = 0.0
        d['observation.state'] = list(s)
        d.to_parquet(f, index=False)
    stats_path = out / 'meta/stats.json'
    stats = json.loads(stats_path.read_text())
    st = stats['observation.state']
    for key, values in st.items():
        if key == 'count' or not isinstance(values, list) or len(values) != len(names):
            continue
        for i in range(5, 8):
            values[i] = 1.0 if key == 'std' else 0.0
    stats_path.write_text(json.dumps(stats, indent=4))
    for f in sorted((out / 'meta/episodes').rglob('*.parquet')):
        e = pd.read_parquet(f)
        for col in [c for c in e.columns if c.startswith('stats/observation.state/') and not c.endswith('/count')]:
            fill = 1.0 if col.endswith('/std') else 0.0
            e[col] = [np.concatenate([np.asarray(v, dtype=np.float64)[:5], np.full(3, fill)]) for v in e[col]]
        e.to_parquet(f, index=False)
    (out / 'KIT5_STATE_MASK.json').write_text(json.dumps(dict(
        source=str(src), masked=names[5:8], value=0.0,
        reason='walk v1 copied its leg state and froze on the robot (evidence/06_eval, 19/11/2026)'), indent=1))
    print(f'{out}: observation.state {names[5:8]} = 0 in {info["total_frames"]} frames')


if __name__ == '__main__':
    main(*sys.argv[1:3])
