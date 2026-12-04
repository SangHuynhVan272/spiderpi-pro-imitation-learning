"""kit5_arm_act/scripts/08_train.sh local: dataset override, extra flags, and training off the NTFS disk.

A fake Python stands in for LeRobot: it records the lerobot-train arguments and writes a run folder whose
checkpoints/last is a symlink, as LeRobot 0.6.2 does. No GPU or LeRobot needed.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "kit5_arm_act"

FAKE_PY = r"""#!/usr/bin/env bash
if [[ "$1" == -c && "$2" == "import accelerate" ]]; then exit 0; fi
if [[ "$1" == -m && "$2" == lerobot.scripts.lerobot_train ]]; then
  shift 2
  printf '%s\n' "$@" > "$FAKE_ARGS"
  out=""; for a in "$@"; do [[ "$a" == --output_dir=* ]] && out="${a#--output_dir=}"; done
  [[ ! -e "$out" ]] || { echo "output_dir exists" >&2; exit 1; }
  mkdir -p "$out/checkpoints/000002/pretrained_model"
  echo '{}' > "$out/checkpoints/000002/pretrained_model/config.json"
  ln -s 000002 "$out/checkpoints/last"
  echo "step:2 smpl:16 loss:1.5 grdn:1.0"
  exit 0
fi
exec "$REAL_PY" "$@"
"""


def make_kit(tmp_path):
    kit = tmp_path / "kit"
    shutil.copytree(KIT / "scripts", kit / "scripts")
    (tmp_path / "tools").mkdir()
    shutil.copy(KIT.parent / "tools/pi_test_target.sh", tmp_path / "tools")
    (kit / "tools").mkdir()
    for tool in ("split_report.py", "plot_training.py"):
        shutil.copy(KIT / "tools" / tool, kit / "tools" / tool)
    fake = tmp_path / "bin" / "python"
    fake.parent.mkdir()
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    (kit / "config.env").write_text((KIT / "config.env.example").read_text() + f'\nLEROBOT_PY="{fake}"\n')
    return kit


def fake_dataset(path, n=5):
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text(json.dumps({"total_episodes": n, "fps": 15}))
    return path


def run(kit, tmp_path, *args, **env):
    full_env = {**os.environ, "REAL_PY": sys.executable, "FAKE_ARGS": str(tmp_path / "args.txt"),
                "KIT5_TRAIN_LOCAL_DIR": str(tmp_path / "work"), "KIT5_ALLOW_LEGACY_DATASET":"1", **env}
    return subprocess.run(["bash", str(kit / "scripts" / "08_train.sh"), *args], capture_output=True, text=True,
                          env=full_env)


def test_local_trains_on_override_dataset_and_copies_run_without_symlinks(tmp_path):
    kit = make_kit(tmp_path)
    ds = fake_dataset(tmp_path / "mock_ds")
    out = run(kit, tmp_path, "local", "--log_freq=5", KIT5_DATASET_ROOT=str(ds),
              KIT5_POLICY_NAME="act_mock_pipeline", KIT5_TRAIN_STEPS="2")
    assert out.returncode == 0, out.stderr + out.stdout
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert f"--dataset.root={ds}" in args and "--dataset.repo_id=local/mock_ds" in args
    assert "--steps=2" in args and "--log_freq=5" in args and "--job_name=act_mock_pipeline" in args
    assert '--policy.chunk_size=100' in args and '--policy.n_action_steps=20' in args
    assert f"--output_dir={tmp_path / 'work' / 'act_mock_pipeline'}" in args  # not on the repo disk
    last = kit / "outputs/train/act_mock_pipeline/checkpoints/last"
    assert last.is_dir() and not last.is_symlink()
    assert (last / "pretrained_model/config.json").exists()
    assert "loss:1.5" in (kit / "outputs/train/act_mock_pipeline/train.log").read_text()
    split = (kit / "evidence/04_dataset/split_act_mock_pipeline.csv").read_text().splitlines()
    assert len(split) == 6 and split[-1].startswith("4,val")  # 5 episodes: the last one is validation
    assert not (kit / "data" / "spiderpi_pick_place").exists()  # config.env DATASET_NAME untouched


def test_local_refuses_existing_run(tmp_path):
    kit = make_kit(tmp_path)
    ds = fake_dataset(tmp_path / "mock_ds")
    (kit / "outputs/train/act_mock_pipeline").mkdir(parents=True)
    out = run(kit, tmp_path, "local", KIT5_DATASET_ROOT=str(ds), KIT5_POLICY_NAME="act_mock_pipeline")
    assert out.returncode != 0 and "exists" in out.stderr
    assert not (tmp_path / "args.txt").exists()


def test_local_needs_a_dataset(tmp_path):
    kit = make_kit(tmp_path)
    (tmp_path / "empty").mkdir()
    out = run(kit, tmp_path, "local", KIT5_DATASET_ROOT=str(tmp_path / "empty"), KIT5_POLICY_NAME="x")
    assert out.returncode != 0 and "No LeRobot dataset" in out.stderr


def test_new_pipeline_refuses_unbound_dataset_without_explicit_legacy_mode(tmp_path):
    kit=make_kit(tmp_path);ds=fake_dataset(tmp_path/'unbound')
    out=run(kit,tmp_path,'local',KIT5_DATASET_ROOT=str(ds),KIT5_POLICY_NAME='unbound',KIT5_ALLOW_LEGACY_DATASET='0')
    assert out.returncode!=0 and 'no KIT5_SETUP.json' in out.stderr
    assert not (tmp_path/'args.txt').exists()


def test_fetch_resolves_checkpoint_symlinks():
    text = (KIT / "scripts" / "08_train.sh").read_text()
    assert 'rsync -avL "$TRAIN_HOST:$TRAIN_DIR/$RUN/"' in text


def test_local_passes_excluded_episodes_to_lerobot(tmp_path):
    kit = make_kit(tmp_path)
    ds = fake_dataset(tmp_path / "mock_ds")
    out = run(kit, tmp_path, "local", KIT5_DATASET_ROOT=str(ds), KIT5_POLICY_NAME="act_mock_ex",
              KIT5_EXCLUDE_EPISODES="2")
    assert out.returncode == 0, out.stderr + out.stdout
    assert "--dataset.episodes=[0,1,3,4]" in (tmp_path / "args.txt").read_text().splitlines()
    split = (kit / "evidence/04_dataset/split_act_mock_ex.csv").read_text()
    assert "2,excluded" in split and "4,val" in split


def test_plot_training_recovers_steps_lerobot_rounds_to_k(tmp_path):
    sys.path.insert(0, str(KIT / "tools"))
    from plot_training import parse
    lines = [f"step:{s} smpl:1K loss:{1 / s}" for s in (900, 950)]
    lines += ["step:1K smpl:8K loss:0.1"] * 10 + ["step:2K smpl:12K loss:0.1"] * 11  # 1000..1450, 1500..2000
    lines.insert(3, "step 1000: eval_loss=0.6")
    (tmp_path / "log").write_text("\n".join(lines))
    train, evals = parse(tmp_path / "log")
    assert [s for s, _ in train] == list(range(900, 2001, 50))
    assert evals == [(1000, 0.6)]
