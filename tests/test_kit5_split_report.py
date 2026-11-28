"""kit5_arm_act/tools/split_report.py: same split rule as LeRobot 0.6.2, and a fixed hold-out set for a second run.

No LeRobot needed: a dataset folder with only meta/info.json falls back to one task, unknown lengths.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "kit5_arm_act" / "tools" / "split_report.py"


def fake_dataset(tmp_path, n):
    (tmp_path / "ds" / "meta").mkdir(parents=True)
    (tmp_path / "ds" / "meta" / "info.json").write_text(json.dumps({"total_episodes": n, "fps": 15}))
    return tmp_path / "ds"


def run(*args):
    out = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)
    return out.returncode, out.stdout, out.stderr


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_default_split_holds_out_last_episodes(tmp_path):
    root = fake_dataset(tmp_path, 10)
    code, out, _ = run(root, "--eval-split", "0.2", "--csv", tmp_path / "run1.csv")
    assert code == 0
    rows = read(tmp_path / "run1.csv")
    assert [r["episode_index"] for r in rows if r["split"] == "val"] == ["8", "9"]  # ceil(10 * 0.2) = 2, the last ones
    assert "8 train / 2 val" in out


def test_hold_out_keeps_first_validation_set_when_corrections_are_appended(tmp_path):
    root = fake_dataset(tmp_path, 10)
    run(root, "--eval-split", "0.2", "--csv", tmp_path / "run1.csv")  # val = 8, 9
    root = fake_dataset(tmp_path / "run2", 14)  # 4 correction episodes recorded after run 1
    code, out, err = run(root, "--hold-out", tmp_path / "run1.csv", "--csv", tmp_path / "run2.csv", "--bash")
    assert code == 0, err
    env = dict(line.split("=", 1) for line in out.strip().splitlines())
    order = json.loads(env["EPISODES_ARG"].strip("'"))
    assert order[-2:] == [8, 9] and sorted(order) == list(range(14))
    import math
    assert math.ceil(len(order) * float(env["EVAL_SPLIT_USED"])) == 2  # LeRobot holds out exactly 8 and 9
    rows = read(tmp_path / "run2.csv")
    assert [r["episode_index"] for r in rows if r["split"] == "val"] == ["8", "9"]
    assert all(r["split"] == "train" for r in rows[10:])  # corrections are trained on


def test_hold_out_rejects_missing_episodes(tmp_path):
    root = fake_dataset(tmp_path, 5)
    code, _, err = run(root, "--hold-out", "3,7", "--bash")
    assert code != 0 and "not in the dataset" in err


def test_exclude_leaves_failed_episodes_out_of_train_and_val(tmp_path):
    root = fake_dataset(tmp_path, 5)
    code, out, err = run(root, "--exclude", "2", "--csv", tmp_path / "s.csv", "--bash")
    assert code == 0, err
    env = dict(line.split("=", 1) for line in out.strip().splitlines())
    assert json.loads(env["EPISODES_ARG"].strip("'")) == [0, 1, 3, 4]
    assert [r["split"] for r in read(tmp_path / "s.csv")] == ["train", "train", "excluded", "train", "val"]


def test_exclude_with_hold_out(tmp_path):
    root = fake_dataset(tmp_path, 8)
    code, out, err = run(root, "--exclude", "3", "--hold-out", "1", "--csv", tmp_path / "s.csv", "--bash")
    assert code == 0, err
    env = dict(line.split("=", 1) for line in out.strip().splitlines())
    order = json.loads(env["EPISODES_ARG"].strip("'"))
    assert 3 not in order and order[-1] == 1 and len(order) == 7
    import math
    assert math.ceil(len(order) * float(env["EVAL_SPLIT_USED"])) == 1
    assert run(root, "--exclude", "9")[0] != 0
