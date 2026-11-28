"""Hardware-free tests use this checkout's plugins, also when no editable install exists."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PLUGINS = [str(ROOT / 'plugins/lerobot_robot_spiderpi'), str(ROOT / 'plugins/lerobot_teleoperator_spiderpi')]
for path in reversed(PLUGINS):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ['PYTHONPATH'] = os.pathsep.join(PLUGINS + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])
os.environ.setdefault('HF_LEROBOT_HOME', str(ROOT / '.cache' / 'lerobot_test'))
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
