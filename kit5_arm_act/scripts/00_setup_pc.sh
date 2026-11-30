#!/usr/bin/env bash
# PC environment for this checkout: LeRobot 0.6.2 (pinned commit), PyTorch and both plugins (editable), then the
# plugin tests. Two ways (docs/CARRY_GUIDE.md, section 1):
#   conda create -y -n spiderpi -c conda-forge --override-channels python=3.12 && conda activate spiderpi
#   bash kit5_arm_act/scripts/00_setup_pc.sh      installs into the active conda env (not base)
#   bash kit5_arm_act/scripts/00_setup_pc.sh      without an active conda env: a uv venv in ~/.local/share/kit5/lerobot
# TORCH_BACKEND=cpu on a PC without an NVIDIA GPU (default cu128). Creates kit5_arm_act/config.env from the example
# if it is missing and sets LEROBOT_PY there to the Python it installed into.
set -euo pipefail
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$KIT_DIR/.." && pwd)"
TORCH_BACKEND="${TORCH_BACKEND:-cu128}"
[[ "$TORCH_BACKEND" =~ ^(cpu|cu[0-9]+)$ ]] || { echo 'TORCH_BACKEND: cpu or cuNNN (e.g. cu128).' >&2; exit 2; }
PLUGINS=(-e "$REPO_DIR/plugins/lerobot_robot_spiderpi" -e "$REPO_DIR/plugins/lerobot_teleoperator_spiderpi")
command -v git >/dev/null || { echo 'Install git first (sudo apt install git).' >&2; exit 1; }

if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != base ]]; then
  PYTHON="$CONDA_PREFIX/bin/python"
  echo "Installing into the conda env $CONDA_DEFAULT_ENV ($PYTHON)"
  "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || {
    echo 'Use Python 3.12: conda create -y -n spiderpi -c conda-forge --override-channels python=3.12' >&2; exit 1; }
  # PyTorch from its own index first (the CUDA or CPU build), then the rest; pip keeps that torch.
  "$PYTHON" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "https://download.pytorch.org/whl/$TORCH_BACKEND"
  "$PYTHON" -m pip install -r "$KIT_DIR/requirements-pc.txt"
  "$PYTHON" -m pip install --no-deps "${PLUGINS[@]}"
else
  [[ -z "${CONDA_PREFIX:-}" ]] || echo 'conda base is active: using a separate uv venv (activate your own env to use conda).'
  VENV_DIR="${KIT5_VENV_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/kit5/lerobot}"
  command -v uv >/dev/null || {
    echo 'Activate a conda env (see above) or install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then uv venv --python "${KIT5_PYTHON:-python3.12}" "$VENV_DIR"; fi
  PYTHON="$VENV_DIR/bin/python"
  uv pip install --python "$PYTHON" --torch-backend "$TORCH_BACKEND" -r "$KIT_DIR/requirements-pc.txt"
  uv pip install --python "$PYTHON" --no-deps --no-build-isolation "${PLUGINS[@]}"
fi

"$PYTHON" - <<'PY'
import shutil, sys
from pathlib import Path
import imageio_ffmpeg
destination = Path(sys.executable).parent / 'ffmpeg'
if not destination.exists(): shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), destination)
import torch, lerobot, lerobot_robot_spiderpi, lerobot_teleoperator_spiderpi
print('Imports OK. Python:', sys.executable, '| torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
PY
HF_LEROBOT_HOME="$KIT_DIR/outputs/lerobot_test_cache" CUDA_VISIBLE_DEVICES="" "$PYTHON" -m pytest -q \
  "$REPO_DIR/tests/test_spiderpi_arm_plugin.py" "$REPO_DIR/tests/test_spiderpi_arm_ik.py" \
  "$REPO_DIR/tests/test_spiderpi_teleop_plugin.py" "$REPO_DIR/tests/test_spiderpi_pi_pad.py"

CONFIG="$KIT_DIR/config.env"
[[ -f "$CONFIG" ]] || { cp "$KIT_DIR/config.env.example" "$CONFIG"; echo "Created $CONFIG from the example."; }
"$PYTHON" - "$CONFIG" "$PYTHON" <<'PY'
import re, sys
from pathlib import Path
path, python = Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
line = f'LEROBOT_PY="{python}"  # set by 00_setup_pc.sh'
text, n = re.subn(r'^LEROBOT_PY=.*$', lambda _: line, text, flags=re.M)
path.write_text(text if n else text.rstrip('\n') + '\n' + line + '\n')
PY
echo "LEROBOT_PY=$PYTHON set in $CONFIG. Next: bash kit5_arm_act/scripts/00_doctor.sh; on the robot hotspot, bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1 sets PI_HOST and CAMERA_INDEX (README section 2)."
