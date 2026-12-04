"""kit5_walk_act/scripts/10_carry_pipeline.sh and 11_carry_eval.sh without a robot, GPU or LeRobot run.

The real scripts run in a temporary copy of the checkout. A fake Python records the tool calls (relabel, mask) and a
stub 08_train.sh prints the settings the pipeline hands to training, so the documented commands are checked as written.
"""
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = "spiderpi_carry_team1"

FAKE_PY = r"""#!/usr/bin/env bash
# Records each call; makes the output dataset folders the real tools would create.
printf '%s\n' "$*" >> "$FAKE_CALLS"
case "$1" in
  */relabel_carry.py) mkdir -p "$3/meta"; echo '{"total_episodes": 39}' > "$3/meta/info.json" ;;
  */mask_gait_state.py) mkdir -p "$3/meta"; echo '{"total_episodes": 39}' > "$3/meta/info.json" ;;
esac
exit 0
"""

TRAIN_STUB = r"""#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
echo "ROOT=$KIT5_DATASET_ROOT"
echo "POLICY=$POLICY_NAME"
echo "VAL=$VAL_HOLD_OUT"
echo "STEPS=$TRAIN_STEPS"
echo "BATCH=$TRAIN_BATCH"
echo "CHUNK=${ACT_CHUNK_SIZE:-100} NSTEPS=${ACT_ACTION_STEPS:-20}"
echo "WHERE=$1"
echo "DEVICE=${KIT5_TRAIN_DEVICE:-cuda}"
echo "EXTRA=${*:2}"
"""


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    arm, walk = repo / "kit5_arm_act", repo / "kit5_walk_act"
    (arm / "scripts").mkdir(parents=True)
    (repo / "tools").mkdir()
    shutil.copy(ROOT / "tools/pi_test_target.sh", repo / "tools")
    shutil.copy(ROOT / "kit5_arm_act/scripts/_lerobot.sh", arm / "scripts")
    fake = tmp_path / "bin" / "python"
    fake.parent.mkdir()
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    (arm / "config.env").write_text((ROOT / "kit5_arm_act/config.env.example").read_text() + f'\nLEROBOT_PY="{fake}"\n')
    shutil.copytree(ROOT / "kit5_walk_act/scripts", walk / "scripts")
    for name in ("walk.env", "carry.env"):
        shutil.copy(ROOT / "kit5_walk_act" / name, walk / name)
    (walk / "scripts/08_train.sh").write_text(TRAIN_STUB)
    return repo, walk


def run(walk, tmp_path, *args, **env):
    full = {**os.environ, "FAKE_CALLS": str(tmp_path / "calls.txt"), **env}
    for key in ("KIT5_CARRY_RAW", "KIT5_CARRY_TRAIN_NAME", "KIT5_VAL_HOLD_OUT", "KIT5_POLICY_NAME",
                "KIT5_MAIN_KIT_DIR", "LEROBOT_PY", "KIT5_TRAIN_STEPS", "KIT5_TRAIN_DEVICE"):
        if key not in env:
            full.pop(key, None)
    return subprocess.run(["bash", str(walk / "scripts" / args[0]), *args[1:]], capture_output=True, text=True,
                          env=full)


def raw_dataset(walk, name=RAW):
    root = walk / "data" / name
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text('{"total_episodes": 50}')
    (root / "KIT5_SETUP.json").write_text("{}")
    return root


def test_build_relabels_all_episodes_then_masks_the_gait_state(tmp_path):
    _, walk = make_repo(tmp_path)
    raw = raw_dataset(walk)
    out = run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW)
    assert out.returncode == 0, out.stderr + out.stdout
    relabel, mask = (tmp_path / "calls.txt").read_text().splitlines()
    intent = walk / f"data/{RAW}_intent"
    assert relabel.split() == [str(walk / "tools/relabel_carry.py"), str(raw), str(intent), str(raw / "KIT5_SETUP.json"),
                               "--keep-wait-s", "1.0"]
    assert mask.split() == [str(walk / "tools/mask_gait_state.py"), str(intent), str(walk / f"data/{RAW}_intent_nogaitstate")]
    again = run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW)
    assert again.returncode == 1 and "exists" in again.stderr


def test_operator_reviewed_episode_subset_is_passed_to_original_relabeler(tmp_path):
    _, walk = make_repo(tmp_path)
    raw_dataset(walk)
    out = run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW, KIT5_CARRY_KEEP="0,2,4")
    assert out.returncode == 0, out.stderr
    first = (tmp_path / "calls.txt").read_text().splitlines()[0]
    assert first.endswith('--keep-wait-s 1.0 --episodes 0,2,4')


def test_bad_reviewed_episode_list_is_rejected_before_build(tmp_path):
    _, walk = make_repo(tmp_path)
    raw_dataset(walk)
    out = run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW, KIT5_CARRY_KEEP="0;false")
    assert out.returncode == 2
    assert not (tmp_path / "calls.txt").exists()


def test_train_uses_the_default_split_or_the_listed_validation(tmp_path):
    _, walk = make_repo(tmp_path)
    raw_dataset(walk)
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW).returncode == 0
    out = run(walk, tmp_path, "10_carry_pipeline.sh", "train", KIT5_CARRY_RAW=RAW)
    assert out.returncode == 0, out.stderr + out.stdout
    lines = dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line and " " not in line)
    assert lines["ROOT"] == str(walk / f"data/{RAW}_intent_nogaitstate")
    assert re.fullmatch(r"act_spiderpi_carry_\d{8}_\d{4}", lines["POLICY"]) and lines["VAL"] == ""
    assert (walk / "outputs/train/latest_carry_run.txt").read_text().strip() == lines["POLICY"]
    assert lines["STEPS"] == "40000" and lines["BATCH"] == "8" and lines["WHERE"] == "local"
    assert lines["DEVICE"] == "cuda" and "40000 steps on cuda" in out.stdout
    assert "CHUNK=100 NSTEPS=20" in out.stdout
    held = run(walk, tmp_path, "10_carry_pipeline.sh", "train", "act_spiderpi_team1",
               KIT5_CARRY_RAW=RAW, KIT5_VAL_HOLD_OUT="6,14,24,31,35")
    assert held.returncode == 0 and "VAL=6,14,24,31,35" in held.stdout and "POLICY=act_spiderpi_team1" in held.stdout
    (walk / "outputs/train/act_spiderpi_team1").mkdir(parents=True)
    taken = run(walk, tmp_path, "10_carry_pipeline.sh", "train", "act_spiderpi_team1", KIT5_CARRY_RAW=RAW)
    assert taken.returncode == 1 and "exists" in taken.stderr
    short = run(walk, tmp_path, "10_carry_pipeline.sh", "train", "--steps=2000", "--policy.device=cpu",
                "--batch_size=4", KIT5_CARRY_RAW=RAW)
    assert short.returncode == 0, short.stderr + short.stdout
    assert "STEPS=2000" in short.stdout and "DEVICE=cpu" in short.stdout and "EXTRA=--batch_size=4" in short.stdout
    for bad in ("--steps=0", "--steps=abc", "--policy.device=gpu"):
        assert run(walk, tmp_path, "10_carry_pipeline.sh", "train", bad, KIT5_CARRY_RAW=RAW).returncode == 2


def test_bad_or_missing_names_are_refused(tmp_path):
    _, walk = make_repo(tmp_path)
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "build").returncode == 2
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW="my_data").returncode == 2
    missing = run(walk, tmp_path, "10_carry_pipeline.sh", "train", KIT5_CARRY_RAW=RAW)
    assert missing.returncode == 1 and "Run build first" in missing.stderr
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "train", "my_policy", KIT5_CARRY_RAW=RAW).returncode == 2
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "train", "act_spiderpi_a", "act_spiderpi_b",
               KIT5_CARRY_RAW=RAW).returncode == 2
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW,
               KIT5_CARRY_TRAIN_NAME="spiderpi_carry_x").returncode == 2
    assert run(walk, tmp_path, "10_carry_pipeline.sh", "build", KIT5_CARRY_RAW=RAW, KIT5_VAL_HOLD_OUT="1;rm").returncode == 2


def test_select_and_robot_eval_need_a_trained_run(tmp_path):
    _, walk = make_repo(tmp_path)
    select = run(walk, tmp_path, "10_carry_pipeline.sh", "select", KIT5_CARRY_RAW=RAW)
    assert select.returncode == 1 and "No carry run yet" in select.stderr
    (walk / "outputs/train").mkdir(parents=True)
    (walk / "outputs/train/latest_carry_run.txt").write_text("act_spiderpi_carry_20260101_0900\n")
    select = run(walk, tmp_path, "10_carry_pipeline.sh", "select", KIT5_CARRY_RAW=RAW)
    assert select.returncode == 1 and "Missing" in select.stderr and "act_spiderpi_carry_20260101_0900" in select.stderr
    help_text = run(walk, tmp_path, "11_carry_eval.sh", "--help")
    assert help_text.returncode == 0 and "tegrasp5" in help_text.stdout
    verify = run(walk, tmp_path, "11_carry_eval.sh", "verify")
    assert verify.returncode == 1 and "latest_carry_selection.txt" in verify.stderr
    assert run(walk, tmp_path, "11_carry_eval.sh", "dance").returncode == 2


def test_carry_env_uses_the_generic_defaults():
    text = (ROOT / "kit5_walk_act/carry.env").read_text()
    for expected in ('VAL_HOLD_OUT="${KIT5_VAL_HOLD_OUT:-}"', 'RECORDING_PLAN="eval/recording_plan_carry.csv"',
                     'TRAIN_STEPS="40000"', 'TASK_FLOW="carry"'):
        assert expected in text
    assert (ROOT / "kit5_walk_act/eval/recording_plan_carry.csv").read_text().count("\n") == 51


def test_demo_log_keeps_the_answered_colour_and_tallies_the_session(tmp_path):
    tool = ROOT / "kit5_walk_act/tools/walk_trial_log.py"
    layouts, trials = tmp_path / "layouts.csv", tmp_path / "trials.csv"
    layouts.write_text("layout,start,heading,cell,block,color\n" +
                       "".join(f"D0{i},centre,straight,centre of 5x5 cell,straight,any\n" for i in (1, 2, 3)))
    for layout, success, colour, seconds in (("D01", "1", "red", "28.1"), ("D02", "0", "green", "40"),
                                             ("D03", "1", "green", "30.3")):
        add = subprocess.run([sys.executable, str(tool), "add", str(trials), "--carry", "--layouts", str(layouts),
                              "--layout", layout, "--success", success, "--color", colour, "--active-s", seconds],
                             capture_output=True, text=True)
        assert add.returncode == 0, add.stderr
    assert [r["color"] for r in csv.DictReader(trials.open())] == ["red", "green", "green"]
    progress = subprocess.run([sys.executable, str(tool), "progress", str(trials), "D02"], capture_output=True, text=True)
    assert progress.stdout.strip() == "\u2192 D02  FALSE  green   40.0 s   Running total: 2/3"
    missing = subprocess.run([sys.executable, str(tool), "progress", str(trials), "D04"], capture_output=True, text=True)
    assert missing.returncode == 1  # q before the trial: the session loop stops
    summary = tmp_path / "summary.txt"
    tally = subprocess.run([sys.executable, str(tool), "tally", str(trials), "--planned", "5", "--out", str(summary)],
                           capture_output=True, text=True)
    assert tally.returncode == 0, tally.stderr
    lines = tally.stdout.splitlines()
    assert any(line.startswith("SUMMARY  20") and len(line) == 19 for line in lines)  # real date, YYYY-MM-DD
    assert "D02   green   false      40.0" in lines
    assert "Total:     2/3 (67%)" in lines and "By colour: red 1/1 (100%),  green 1/2 (50%)" in lines
    assert "Mean time of successful trials: 29.2 s" in lines and "Stopped after 3 of 5 planned trials." in lines
    assert max(len(line) for line in lines) <= 64 and summary.read_text().startswith("SUMMARY  ")


def test_demo_screen_lines_fit_64_columns():
    for name in ("kit5_walk_act/scripts/_demo_ui.sh",):
        for line in (ROOT / name).read_text().splitlines():
            for text in re.findall(r"(?:echo|read -rp|printf) +['\"]([^'\"]*)['\"]", line):
                assert len(text.replace("%02d", "00").replace("\\n", "")) <= 64, text
