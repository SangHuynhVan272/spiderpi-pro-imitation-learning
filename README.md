# SpiderPi Pro Learning

[Tiếng Việt](README.vi.md) · [Carry guide](docs/CARRY_GUIDE.md)

Imitation learning on the Hiwonder SpiderPi Pro with [LeRobot](https://github.com/huggingface/lerobot) 0.6.2. One ACT policy, learned from 39 demonstrations, grasps a block while the robot stands, walks about 60 cm along a line and drops the block into a cup. The reference model scored 10/10 trials on the course robot (26/11/2026).

This repository has the code, configuration templates and a step-by-step guide. You record your own demonstrations and train your own model. Datasets, checkpoints and measured calibration are not included.

## Workflow

| Step | Command (details in the guide) |
|---|---|
| Get the code | `git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git && cd spiderpi-pro-imitation-learning` |
| PC setup | `conda create -y -n spiderpi python=3.12`, `conda activate spiderpi`, `bash kit5_arm_act/scripts/00_setup_pc.sh`, then edit `kit5_arm_act/config.env` |
| Robot setup | `kit5_arm_act/scripts/01_deploy_pi.sh`, `03_calibrate.sh`, `03_home.sh --set` |
| Carry HOME, boot pad | `kit5_walk_act/tools/carry_set_home.py`, `KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk` |
| Record | `KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_<name> bash scripts/06_record.sh 10` |
| Build dataset | `KIT5_CARRY_RAW=spiderpi_carry_<name> bash scripts/10_carry_pipeline.sh build` (relabel intent, cut waits, mask gait state) |
| Train | `bash scripts/10_carry_pipeline.sh train local act_spiderpi_carry` |
| Choose checkpoint | `bash scripts/10_carry_pipeline.sh select act_spiderpi_carry` |
| Robot trial | `bash scripts/11_carry_eval.sh demo` |

Follow [docs/CARRY_GUIDE.md](docs/CARRY_GUIDE.md) from start to end. It explains each command, the operator rules, the expected numbers and the limits of the result.

## Layout

| Folder | Content |
|---|---|
| `plugins/lerobot_robot_spiderpi` | LeRobot robot plugin: PC client, Pi host (arm servos, gait channels, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Gamepad teleoperator with arm IK and the carry pad flow; recorder with READY/SAVE/discard states |
| `kit5_arm_act/` | Shared setup: PC venv, `config.env.example`, Pi deploy, calibration, HOME, host; Pi programs in `pi/` |
| `kit5_walk_act/` | Carry task: `carry.env`, record / train / select / robot-eval scripts, carry guard, relabel and mask tools, walk boot pad |
| `tests/`, `kit5_walk_act/tests/` | Tests without hardware (no robot, GPU or network) |
| `tools/check_public.py` | Audit before sharing: machine paths, addresses, secrets, bundled assets |

## Checks without hardware

```bash
conda activate spiderpi
python tools/check_public.py
python -m pytest -q
```

## Scope

This code was built and tested on one course robot with the vendor image. Read the safety notes in the guide before running it on your robot: support the arm when torque is released, and clear space around the legs. Code is [MIT licensed](LICENSE); see [third-party notices](THIRD_PARTY_NOTICES.md). This is not an official Hiwonder package.
