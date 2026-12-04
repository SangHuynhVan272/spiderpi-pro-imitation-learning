# Carry: reproduce the pick, carry and drop policy

[Tiếng Việt](CARRY_GUIDE.vi.md) · [README](../README.md)

This guide takes you from a fresh clone to a robot trial of the carry task. These are the commands that produced the reference model (checkpoint `025000`). On 26/11/2026 it scored 10/10 on the course robot.

**Task.** The robot stands on a start line. It grasps a 4 cm block (red or green) placed straight in the centre of a 5 × 5 cm square. It brings the arm to its carry pose (HOME), walks along a black tape line and drops the block into a cup about 60 cm away. Success means the block is in the cup within 120 s with no human intervention.

**What the policy sees and does.** One ACT policy runs the whole episode at 15 Hz.

- Input: the arm camera (640×480 RGB) and an 8-D state: 5 arm joint positions plus 3 gait channels, which are always set to 0.
- Output: 5 arm joint targets in servo pulses, plus 3 gait commands (vx, vy, wz). The host turns the gait commands into vendor gait steps.

Datasets and checkpoints are not part of this repository. You record your own demonstrations and train your own model. The reference numbers below show what to expect.

## Contents

0. [What you need](#0-what-you-need)
1. [PC setup](#1-pc-setup)
2. [Network and SSH](#2-network-and-ssh)
3. [Robot setup: deploy, calibrate, HOME](#3-robot-setup-deploy-calibrate-home)
4. [Carry HOME and boot pad](#4-carry-home-and-boot-pad)
5. [Teleoperation](#5-teleoperation)
6. [Record demonstrations](#6-record-demonstrations)
7. [Review the episodes](#7-review-the-episodes)
8. [Build the training dataset](#8-build-the-training-dataset)
9. [Train ACT](#9-train-act)
10. [Choose a checkpoint offline](#10-choose-a-checkpoint-offline)
11. [Robot evaluation](#11-robot-evaluation)
12. [What is learned and what is a rule](#12-what-is-learned-and-what-is-a-rule)
13. [Reference results and honest notes](#13-reference-results-and-honest-notes)
14. [Troubleshooting](#14-troubleshooting)

## 0. What you need

- **Robot.** A SpiderPi Pro hexapod (18 leg servos and a 5-DoF arm on servos 21–25) running the vendor Raspberry Pi image and SDK. Default user `pi`; SDK in `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. You also need the arm camera and the vendor USB gamepad receiver plugged into the Pi.
- **PC.** Ubuntu with an NVIDIA GPU for training. The course used an RTX 5070 Ti: 40 000 steps took about 40 minutes. CPU works for the tests and slowly for inference. Connect the PC to the Pi with an Ethernet cable (a USB–Ethernet adapter is fine), or over Wi-Fi through the Pi's hotspot (section 2).
- **Track.** A flat floor, a black tape line about 60 cm long, a start line, a 5 × 5 cm square marked at the start for the block, and a cup at the end of the line. Keep the lighting and the cup position the same throughout.

## 1. PC setup

**Get the code.** Install the system tools, then clone this repository:

```bash
sudo apt install git openssh-client rsync network-manager iproute2 ffmpeg iw
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Run the commands of sections 1–3 from this folder. From section 4 on, the carry commands run in `kit5_walk_act` (each section says so).

**Python environment (conda).** Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) if you do not have it. Then create one environment for this course and run the setup script inside it:

```bash
conda create -y -n spiderpi -c conda-forge --override-channels python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh            # TORCH_BACKEND=cpu bash ... on a PC without an NVIDIA GPU
```

The script installs, in this order:

1. PyTorch 2.11 and torchvision 0.26 (CUDA 12.8 build, or the CPU build);
2. LeRobot 0.6.2 from a pinned commit, plus pyzmq, pygame, accelerate and pytest (`kit5_arm_act/requirements-pc.txt`);
3. the two plugins of this repository in editable mode (`plugins/`), so your code changes apply at once.

It then runs the plugin tests, creates `kit5_arm_act/config.env` from `config.env.example` and sets `LEROBOT_PY` there to this environment's Python. It needs about 6 GB of disk space and 5–15 minutes. Check the GPU:

```bash
python -c "import torch, lerobot; print(torch.__version__, torch.cuda.is_available())"   # True on a GPU PC
```

Run `conda activate spiderpi` in every new terminal before the scripts.

Without conda: install [uv](https://docs.astral.sh/uv/getting-started/installation/), run `conda deactivate` if a conda env is active, then run the same script. It creates a venv in `~/.local/share/kit5/lerobot` instead (`source ~/.local/share/kit5/lerobot/bin/activate` in each terminal).

`kit5_arm_act/config.env` already points at this robot's Wi-Fi hotspot (`PI_HOST="pi@192.168.149.1"`); for the cable, set `PI_MAC` (step 2). Step 2 also checks `CAMERA_INDEX`. Keep `TRAIN_BATCH="8"`. Then check the PC side; this works with the robot switched off:

```bash
bash kit5_arm_act/scripts/00_doctor.sh
```

All scripts read `kit5_arm_act/config.env`. The walk/carry scripts add `kit5_walk_act/walk.env` and, with `KIT5_TASK=carry`, `kit5_walk_act/carry.env`.

## 2. Network and SSH

The PC talks to the Pi over a cable (LAN) or over the Pi's own Wi-Fi hotspot. Both carry the same ZeroMQ data, so recording, training data and evaluation work the same way; no ROS or rosbridge is needed. Pick one.

**Option A: LAN cable.** Plug an Ethernet cable from the Pi to the PC (a USB Ethernet adapter on the PC is fine). Create the PC profile once (adapter name from `ip -br link`, it starts with `enx`):

```bash
nmcli connection add type ethernet ifname <enx...> con-name kit5-pi-direct \
  ipv4.method shared ipv4.addresses 10.42.1.1/24 ipv4.never-default yes \
  ipv6.method ignore connection.autoconnect yes
```

Each session: plug the cable, power the robot, wait about 40 s, then find the Pi by `PI_MAC` on the cable:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh
```

**Option B: Wi-Fi.** The PC needs a Wi-Fi card or USB dongle. Once per robot, fix the Pi's hotspot (over the cable, or over the hotspot as it is). The vendor `wifi.service` rebuilds the hotspot at every boot and sometimes brings it up open, on another channel or with another IP; this keeps one fixed hotspot instead:

In an SSH session on the Pi (`ssh pi@192.168.149.1`, or the cable address; password `raspberrypi`):

```bash
sudo systemctl disable wifi.service
C=HW-54001210
sudo nmcli -s -g 802-11-wireless-security.psk con show "$C"
sudo nmcli con modify "$C" 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes
sudo nmcli con up "$C"
```

`C` is this robot's hotspot profile (SSID). If the `show` line prints nothing, add `wifi-sec.psk '<password>'` to the `modify` command. The last command restarts the hotspot: Wi-Fi drops for about 10 s and the SSH session stops answering. Leave the Pi (press Enter, then `~.` if the terminal does not respond), because the next commands run on the PC:

```bash
exit
```

Once per PC, join the hotspot `HW-54001210` with power saving off, then reconnect (the setting applies only to a new connection; `00_find_pi.sh` warns if power saving is still on):

```bash
nmcli --ask dev wifi connect HW-54001210
nmcli con modify HW-54001210 802-11-wireless.powersave 2 connection.autoconnect-priority 10
nmcli con up HW-54001210
```

Each session: power the robot, wait about 40 s until the PC is on the hotspot, then:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

**Both options, first time on a PC:** install your SSH key (Pi user `pi`, default password `raspberrypi`; on the cable use the address `00_find_pi.sh` found).

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id pi@192.168.149.1
ssh -o BatchMode=yes pi@192.168.149.1 true
```

`00_find_pi.sh` updates `PI_HOST` and `CAMERA_INDEX` in `config.env`, and reports the Pi clock offset without changing its system clock. Run it again whenever you switch between cable and Wi-Fi.

Wi-Fi notes:

- With several robots in one room, give each robot its own 2.4 GHz channel (1, 6 or 11). Avoid channel 36, the vendor default of every Hiwonder robot.
- Turn off autoconnect for other Wi-Fi networks on the PC's card so that it stays on the robot's network.
- To return to the vendor setup: `sudo systemctl enable wifi.service`, then reboot the Pi.

On the course robot, after the hotspot fix, 25 minutes of a 15 Hz stream of 60 KB frames ran with no dropout. A real carry trial over Wi-Fi succeeded with the same 15 Hz control loop and camera frame ages as on the cable (median 19 ms, max 50 ms). In a busy 2.4 GHz band the gap between frames reached about 210 ms (p99), against under 50 ms on the cable, so the cable remains the lowest-latency link.

## 3. Robot setup: deploy, calibrate, HOME

Deployment uses separate Pi folders `~/kit5_clone` and `~/kit5walk_clone`, each with its own `.venv` and `calibration/`. It does not overwrite the original runtime, calibration cache or startup unit files. Controller sessions temporarily pause an existing boot pad and restore its previous activity when they finish. Keep only one controller session open.

The carry task reuses the arm task's measured calibration and HOME, with a separate Pi environment, so do these steps first. Run them from the repository root.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh           # code to ~/kit5_clone on the Pi, venv with pyzmq + pygame
bash kit5_arm_act/scripts/02_kit_check.sh           # SDK, vendor services, servos 21-25, camera, battery (no motion)
bash kit5_arm_act/scripts/03_calibrate.sh           # SUPPORT THE ARM: torque is released, move each joint through its range
bash kit5_arm_act/scripts/03_home.sh --default      # arm moves to the fixed HOME 499,470,60,240,111, Enter saves it
```

- `03_calibrate.sh` writes `kit5_arm_act/calibration/<ROBOT_ID>.json`, then fails if HOME `499,470,60,240,111` lies outside a measured range (most often: gripper not opened fully, MIN above 111). Calibrate again and move the named joint to its end.
- `03_home.sh --default` moves the arm to the fixed HOME `499,470,60,240,111` (the pose of the reference data; no hand placement), checks the sag (at most 20 pulses) and the camera view, then writes `kit5_arm_act/calibration/task_home.json` and sets `HOME_PULSES` and `HOME_VERIFIED="true"` in `config.env`.

## 4. Carry HOME and boot pad

All commands from here run in `kit5_walk_act/`.

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh                        # walk/carry code to ~/kit5walk_clone (~/kit5_clone is not touched)
```

**Carry HOME.** The carry task keeps its own HOME file with the same fixed pose `499,470,60,240,111`: the start pose of every episode, and the pose the arm returns to when START is pressed after the grasp (gripper still closed on the block). Start a host with the arm task's HOME. Then let `carry_set_home.py` move the arm to a goal, average one second of servo feedback and save it. It refuses a goal that sags more than 20 pulses or is not a stable XYZ start. It also saves one camera frame to `evidence/carry/`.

```bash
bash scripts/04_start_host.sh --bg
python tools/carry_set_home.py --ip 192.168.149.1 --goal 499,470,60,240,111   # course pose: base,shoulder,elbow,wrist,gripper
bash scripts/04_start_host.sh --stop
```

Look at the saved frame. The block square must be visible and the gripper open. `HOME_PULSES` in `carry.env` is already `499,470,60,240,111`; the scripts refuse a mismatch with the saved file. Copy the carry code and HOME to the private Pi runtime and open the interactive pad test:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh        # also copies calibration/carry_home.json
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk  # foreground test: keep terminal open
```

### Required: check the gamepad before recording

**Test the gamepad while the second command is running; keep this terminal open.** In another terminal, run `bash scripts/02_boot_pad.sh --status` from `kit5_walk_act/`: `clone_pad_pids` should contain a PID. This test does not install an autostart service. After checking, press **Ctrl+C**, wait for the previous boot pad to resume, then continue to step 6.

1. Put the robot at the start of the line, facing along it. The carry boot pad opens in XYZ arm mode (2 beeps). Gently test the sticks and R2: check that the arm and gripper respond as described in section 5.
2. Press **START**. Check that the arm returns to HOME, keeps the current grip, and switches to WALK mode (1 beep).
3. Hold **D-pad up for 9 forward steps**, then release it. Watch whether the robot follows the line without manual steering. The brief right turns after forward steps 2, 5 and 8 are automatic drift correction; do not count them as forward steps.
4. Press **R1** in WALK mode and check that the gripper opens.

**To control the arm again:** from WALK, press **MODE once** to return to XYZ (2 beeps), release the button and centre the sticks, then move the arm. START is not a toggle: in carry XYZ it returns the arm to HOME and switches to WALK. In WALK the sticks do not move the arm.

**Continue to recording only after these controls work and the robot follows the line.** If a control does not respond or the robot drifts off course, stop and resolve it before recording.

**Gait settings.** Every carry dataset (`spiderpi_carry_<name>`) uses the calibrated gait from the course robot:

- forward step 51 mm, turn 10°;
- a 2.5° right turn after forward steps 2, 5 and 8, to cancel a left drift of about 1.1° per step.

If the stride or drift differs, adjust `KIT5_GAIT_STRIDE_MM` or `KIT5_GAIT_FORWARD_TRIM_DEG` (and `..._EVERY`, `..._FIRST`), stop and reopen the interactive pad test with the command above to apply the settings, and repeat the check. Keep the same settings for recording **and** evaluation. The gait is stored in the dataset and the checkpoint (setup contract). A mismatch stops the run.

## 5. Teleoperation

Practise in the interactive pad test first; keep its PC terminal open. Recording uses the same buttons.

| Mode | Button | Effect |
|---|---|---|
| READY | START | Check the arm is at HOME, start recording in ARM mode |
| ARM | Sticks, D-pad, R2 | Reach the block and close the gripper (hold L1 = slow) |
| ARM | START | Arm returns to HOME keeping the grip, switch to LEGS (1 beep) |
| LEGS | D-pad up (hold) | Walk forward, 51 mm per step |
| LEGS | Right stick left / right | Turn 10° (hold L1: quarter-size step) |
| LEGS | R1 | Open the gripper: the block drops |
| Any | SELECT / X / hold B 0.5 s | Save the episode / record it again / stop the session |

START and R1 are short scripted arm motions. The rollout guard runs the same motions (section 12).

## 6. Record demonstrations

**Before running the recorder, complete the gamepad and 9-step walking check in section 4.**

Choose a dataset name of the form `spiderpi_carry_<name>`, for example `spiderpi_carry_team1`, and use it for every session:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

- Each run records 10 episodes and appends them to the same dataset. The course model retained 39 of 50 raw recordings: 34 train and 5 validation.
- READY shows the row of `eval/recording_plan_carry.csv` for the next episode: red and green blocks in turn, straight, in the centre of the square.
- After each session the script checks the new episodes (`tools/check_walk_dataset.py`) and appends a line to `evidence/03_recording/sessions.csv`.

**Operator rules.** They keep the demonstrations consistent:

- Hold D-pad up without pausing.
- Final correction: at most one 10° turn and one extra step. No side steps, no fine (L1) buttons.
- Press R1 as soon as the block is over the cup, then SELECT.
- Reset: robot on the start line, block in the centre of the square, arm at HOME, cup at the end of the line.
- Build uses every saved episode by default. Review quality first; optionally select raw indices with `KIT5_CARRY_KEEP` before building. Do not apply reference indices to a new recording.

**Between sessions** (battery, servo heat), support the body and arm, then:

```bash
bash scripts/00_rest.sh rest      # all 23 servos limp; later: bash scripts/00_rest.sh wake
```

After a rest or a knock, check that every leg matches its mirror leg before recording again. A slipped leg servo changes the walk.

## 7. Review the episodes

After each session, look at the new episodes in LeRobot's viewer and read the output of the automatic check:

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

Check that the arm camera sees the block during the approach, that the robot walks without long pauses, and that the release happens over the cup. The course dataset for reference: 39 episodes, 16 356 frames at 15 fps, 22.6–35.9 s each, 19 red and 20 green blocks, every start on the line heading straight.

## 8. Build the training dataset

Set the dataset name once in the terminal; `build`, `train` and `select` all read it:

```bash
export KIT5_CARRY_RAW=spiderpi_carry_team1
bash scripts/10_carry_pipeline.sh build
# -> data/spiderpi_carry_team1_intent_nogaitstate (LeRobot v3.0, all recorded episodes)
```

This runs two tools on all recorded episodes:

1. `tools/relabel_carry.py --keep-wait-s 1.0`:
   - while walking, frames without a button get the operator's next command (intent label);
   - waits (grasp → START, HOME → first step, stop → R1) are cut to 1 s;
   - the tail is cut 1 s after the gripper opens.

   Arm actions, state and images are not changed. Why: ACT's L1 loss follows the median, so idle frames teach "stand still".
2. `tools/mask_gait_state.py` sets the 3 gait state channels to 0. Evaluation also feeds 0 (`--zero-gait-state`). Why: a policy that saw them copied its own leg state and froze.

**Validation split.** By default LeRobot holds out the last 20 % of the episodes (`EVAL_SPLIT` in `config.env`). To choose them yourself, list about 5 episodes spread over the sessions before `train`:

```bash
export KIT5_VAL_HOLD_OUT=1,7,12     # example: use valid indices in your filtered dataset
```

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train --steps=40000 --policy.device=cuda   # KIT5_CARRY_RAW still set
```

Both flags show the defaults: change `--steps` for a shorter run (e.g. `--steps=10000` to try the pipeline) and use `--policy.device=cpu` on a PC without an NVIDIA GPU (much slower). Other `lerobot-train` flags are passed on, e.g. `--batch_size=4` if the GPU runs out of memory.

Each run is named with the date and time, e.g. `act_spiderpi_carry_20261129_1430`, so runs on the same day never collide; the latest name is kept in `outputs/train/latest_carry_run.txt` and `select` uses it unless you give a name. Your own name: `train act_spiderpi_<name> --steps=...`.

**Settings.** ACT in LeRobot 0.6.2:

- ResNet18 (ImageNet), dim 512, 4 encoder / 1 decoder layers, VAE latent 32, KL weight 10;
- chunk 100, `n_action_steps` 20;
- 40 000 steps, batch 8, lr 1e-5, weight decay 1e-4, seed 1000;
- a checkpoint every 5 000 steps (8 checkpoints).

**Output.**

- `outputs/train/<run>/`: checkpoints, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<run>.csv`: which episodes are train and which are validation;
- `evidence/05_training/<run>_input.json`: the dataset and setup the run is bound to.

The course split was 34 train episodes (14 242 frames) and 5 validation episodes (2 114 frames). At step 25 000: train loss 0.058, validation loss 0.123, flat after about 15 000 steps.

## 10. Choose a checkpoint offline

```bash
bash scripts/10_carry_pipeline.sh select           # latest run; KIT5_CARRY_RAW still set; KIT5_SELECT_DEVICE=cpu without a GPU
```

Every checkpoint is tested in 6 inference modes on the validation episodes:

- `te`: temporal ensembling;
- `chunk1`, `chunk5`, `chunk10`, `chunk20`: action queues of that length;
- `tegrasp5`: temporal ensembling while grasping, then a 5-step queue.

The gates check:

- grasp pose;
- close timing;
- walk direction;
- no unsafe command.

Results go to `evidence/07_offline/<run>_select/`, e.g. `carry_20261129_1430_select/` (`ranking.csv`, `selection.json` with the checkpoint's sha256); the latest selection becomes the default of `11_carry_eval.sh`. In the course run, `025000` with `chunk10` was the only candidate to pass 5/5; all others passed 4/5.

## 11. Robot evaluation

Set up the track as in recording. Check the selection and the HOME first; this does not move the robot:

```bash
bash scripts/11_carry_eval.sh verify
bash scripts/11_carry_eval.sh demo --10          # 10 trials; demo alone = 1 trial
```

The policy only sees the camera, so the block colour is your choice for each trial.

- Each trial opens with `TRIAL 01 / 10   DEMO` and waits for Enter (q ends the session); `▶ START` shows the date and time. Hold B for 0.5 s to stop the robot; the trial then counts as a fail. `demo --dry` rehearses the screen without the robot.
- After each trial, answer `t` = success (the block is in the cup and nobody touched the robot or the block) or `f` = fail, then the block colour used (`r` / `g`); a progress line with the running total follows.
- At the end the terminal prints `SUMMARY  YYYY-MM-DD`: one line per trial (colour, true/false, time), total and per-colour success, mean time of the successful trials (at most 64 columns per line).
- Each session has its own folder `evidence/06_eval/demo_YYYYMMDD_HHMMSS/`: `trials.csv`, `summary.txt` and a trace folder per trial.
- Another model: `KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json bash scripts/11_carry_eval.sh demo --10`.
- `robot RED` / `robot GREEN` run the fixed red / green layouts of `eval/layouts_carry.csv`, if you want to repeat exactly the same scene.

**Evaluated settings** (defaults of `11_carry_eval.sh`; change them only as a named ablation):

| Setting | Value | Variable |
|---|---|---|
| Inference mode | `tegrasp5` (TE coefficient 0.01 while grasping, then a 5-step queue) | second argument |
| Grasp latch | on: once ACT asks to close, hold the arm still and close fully | `KIT5_CARRY_GRASP_LATCH=1` |
| Release fallback | open the gripper if the policy stands still 4 s after walking | `KIT5_CARRY_RELEASE_FALLBACK_S=4` |
| Final turn | a turn requested during a step is still executed, at the policy's 10° | `KIT5_CARRY_RETAIN_FINAL_TURN=1`, `KIT5_CARRY_FINAL_TURN_FINE=0` |
| Arm write deadband | hold arm commands until they move 2 pulses | `KIT5_CARRY_WRITE_DEADBAND=2` |
| Host writes | only servos whose goal changed (`--write-changed-joints`) | `KIT5_HOST_WRITE_CHANGED=1` |
| Grasp align | off (ablation only) | `KIT5_CARRY_GRASP_ALIGN=0` |
| Max frame age | 1.5 s | `KIT5_MAX_OBS_AGE_S` |

Recording always uses full servo writes. `06_record.sh` stops a rollout host that writes only changed joints before it records.

## 12. What is learned and what is a rule

| Decided by ACT (learned) | Decided by a rule or the low level |
|---|---|
| Reach trajectory and the moment to close | Grasp latch: close fully once ACT asks to close |
| Walk forward, turn, stop | Arm to HOME after a confirmed grasp, open at release (same motions as START / R1) |
| Release in 5/10 trials | Legs locked until the arm is at HOME and holding |
| | A turn requested during a step is still executed (used in 8/10 trials) |
| | Release fallback after 4 s still (5/10 trials) |
| | Vendor gait: 51 mm steps, 10° turns, 2.5° trim after steps 2, 5, 8 |
| | Host writes only servos whose target changed (2-pulse deadband) |

## 13. Reference results and honest notes

Course robot, 26/11/2026, checkpoint `025000`, `tegrasp5`:

| Trial | Variation | Final turn | Release by | Result |
|---|---|---|---|---|
| 1–3 | Standard: red, green, red | 10°, 10°, none | fallback, policy, policy | 3 success |
| 4–6 | Standard: green, red, green | 10° × 3 | fallback × 3 | 3 success |
| 7 | Block far in the cell | 10° | policy | success |
| 8 | Bright light | none | policy | success, near cup wall |
| 9 | Robot 1 cm left of the line | 10° | policy | success |
| 10 | Cup handle on the right | 10° | fallback | success |

Total: 10/10, every grasp on the first try.

How the rollout settings were reached with the same checkpoint:

| Step (checkpoint 025000) | Change | Robot result |
|---|---|---|
| Baseline (25/11) | Guard: grasp latch, legs locked during grasp, 4 s release fallback | 4/5: one missed grasp; the shoulder sagged at the close |
| + host fix (26/11) | Host writes only the servos whose target changed | 8/8 grasps; drops short of the cup centre |
| + turn fix (26/11) | Final turn executed at the policy's 10° | 12/12, including the 10 trials |

Read the result with these limits:

- **Validation chose the checkpoint**, so offline scores are optimistic. The robot trials are the test.
- **The rollout settings were tuned on the robot**, on the same two layouts used in the test (inference mode, turn size, host fix). The 10/10 is for the tuned configuration, not a blind test.
- **Normalisation statistics include the 5 validation episodes** (LeRobot default).
- **Narrow data:** the robot always starts on the line and the block is always straight in the centre; only the colour changes. Rotated blocks are outside the data.
- **Retraining is not bit-exact** (cuDNN is not deterministic). Compare validation loss, offline gates and robot success, not sha256.
- **Remaining failure modes**, none of which failed a trial:
  - the robot drifts left and the 10° final turn corrects it;
  - the policy never adds a step after that turn, so the block lands near the cup's near wall;
  - half of the releases still need the fallback.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `Pi ... not reachable` | Robot on (the Pi boots in ~40 s). LAN: cable in, then `bash kit5_arm_act/scripts/00_find_pi.sh`; if the adapter was just replugged: `nmcli connection up kit5-pi-direct`. Wi-Fi: PC on the robot's hotspot, then `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` |
| `config.env and measured task_home.json differ` | Run `bash kit5_arm_act/scripts/03_home.sh --default` again, or fix `HOME_PULSES` in `carry.env` to match `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop`, then run the command again |
| `Wrong feature order or shape: action` | The venv imports plugins from another checkout: run `00_setup_pc.sh` from this checkout again |
| Setup contract mismatch at record or eval | Gait, HOME, camera or FPS differ from the dataset/checkpoint: use the same values, or record a new dataset |
| `Another recording is already running` | Stop the other recorder with B (one recorder per host) |
| Robot walks crooked after a rest | Check the leg horns and servos against the mirror leg; re-check the 9-step drift |

Source provenance and the reference 50 → 39 episode pipeline: [Reference reproduction](REFERENCE_REPRODUCTION.md).
