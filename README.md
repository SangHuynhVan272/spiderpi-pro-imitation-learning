# SpiderPi Pro Imitation Learning

[Tiếng Việt](README.vi.md)

Learn pick-and-place with locomotion on the Hiwonder SpiderPi Pro using teleoperated demonstrations and [LeRobot](https://github.com/huggingface/lerobot). This README takes you from a fresh installation to collecting your own demonstrations, training an ACT policy and evaluating it on the physical robot.

**Task:** Pick up a block, return the arm to a carry pose, walk along a line and place the block in a cup.

**Workflow:** Setup → Connect → Calibrate → Teleoperate → Record → Prepare dataset → Train ACT → Select checkpoint → Deploy and evaluate.

No pretrained model is required. Datasets, trained checkpoints and measured calibration files are generated locally and are not included in this repository.

## Contents

0. [Before you begin](#0-before-you-begin)
1. [PC setup](#1-pc-setup)
2. [Connect over Wi-Fi (default)](#2-connect-over-wi-fi-default)
3. [Robot setup: deploy, calibrate, HOME](#3-robot-setup-deploy-calibrate-home)
4. [Carry HOME and boot pad](#4-carry-home-and-boot-pad)
5. [Teleoperation](#5-teleoperation)
6. [Record demonstrations](#6-record-demonstrations)
7. [Review the episodes](#7-review-the-episodes)
8. [Build the training dataset](#8-build-the-training-dataset)
9. [Train ACT](#9-train-act)
10. [Choose a checkpoint offline](#10-choose-a-checkpoint-offline)
11. [Robot evaluation](#11-robot-evaluation)
12. [Policy and execution architecture](#12-policy-and-execution-architecture)
13. [Evaluate your own trained policy](#13-evaluate-your-own-trained-policy)
14. [Troubleshooting](#14-troubleshooting)
15. [Repository structure](#15-repository-structure)
16. [License](#16-license)

## 0. Before you begin

- **Robot.** A SpiderPi Pro hexapod (18 leg servos and a 5-DoF arm on servos 21–25) running the vendor Raspberry Pi image and SDK. Default user `pi`; SDK in `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. You also need the arm camera and the vendor USB gamepad receiver plugged into the Pi.
- **PC.** Ubuntu with an NVIDIA GPU recommended for ACT training, a Wi-Fi card or USB Wi-Fi adapter, and Internet access for installation. CPU can run the tests and slower inference. Wi-Fi via the robot hotspot is the default connection in this README; Ethernet is optional.
- **Track.** A flat floor, a black tape line about 60 cm long, a start line, a 5 × 5 cm square marked at the start for the block, and a cup at the end of the line. Keep the lighting and the cup position the same throughout.
- **Optional.** A GPU server reachable by SSH, for `train start`.

**Task setup.** Use a 4 cm block (red or green) placed straight in the centre of the marked square. The robot starts on the line facing the cup. A trial succeeds if the block reaches the cup within 120 s without human intervention. Keep the robot's working area clear.

> [!NOTE]
> Copyable code blocks are for commands in the main Wi-Fi / local-training workflow. Run one block at a time, in the stated PC or Pi terminal. Inline commands and optional links are alternatives, not additional mandatory steps. Stop and resolve errors before continuing. Never copy configuration placeholders without replacing them.

> [!WARNING]
> Physical robot motion is involved. Keep hands clear of the robot and track, support the arm/body before releasing servo torque, and keep the gamepad stop button accessible. Do not proceed past a failed calibration or setup check.

## 1. PC setup

**Get the code.** Install the system tools, then clone this repository:

```bash
sudo apt update
sudo apt install -y git openssh-client rsync network-manager iproute2 ffmpeg
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Run the commands of sections 1–3 from this folder. From section 4 on, the carry commands run in `kit5_walk_act` (each section says so).

**Python environment (conda).** Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) if you do not have it. Then create one environment for this project and run the setup script inside it:

```bash
conda create -y -n spiderpi python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh
```

> [!NOTE]
> Without an NVIDIA GPU, replace the setup command above with `TORCH_BACKEND=cpu bash kit5_arm_act/scripts/00_setup_pc.sh`. Do not run both installations.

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

Edit `kit5_arm_act/config.env` if necessary. Step 2 sets `PI_HOST` and detects `CAMERA_INDEX`; verify the camera manually if multiple devices are detected (`ls /dev/video*` on the Pi). `PI_MAC` is only needed for discovery by Ethernet MAC (optional LAN). If you train on a server, also set `TRAIN_HOST`, `TRAIN_PY` and `TRAIN_GPU`; the server needs the same environment (clone and run the same three conda commands there, then set `TRAIN_PY` to that environment's `bin/python`). Keep `TRAIN_BATCH="8"`. Then check the PC side; this works with the robot switched off:

```bash
bash kit5_arm_act/scripts/00_doctor.sh
```

All scripts read `kit5_arm_act/config.env`. The walk/carry scripts add `kit5_walk_act/walk.env` and, with `KIT5_TASK=carry`, `kit5_walk_act/carry.env`.

> [!NOTE]
> The PC doctor report may show missing calibration/HOME before Step 3; this is expected on a fresh clone. Resolve import/configuration errors now and complete hardware calibration before recording.

**Check the public source and hardware-free tests (repository root):**

```bash
python tools/check_public.py
python -m pytest -q
```

Finish the installation and tests while the PC has Internet access, before joining the robot hotspot.

## 2. Connect over Wi-Fi (default)

The PC communicates with the Raspberry Pi over the robot's own Wi-Fi hotspot. ZeroMQ carries observations and commands; SSH is used for setup and management. No ROS or rosbridge is required.

### 2.1 Configure the Pi hotspot once

Power on the robot. Access a terminal **on the Pi** using its existing hotspot (connect to the vendor hotspot first and use its current SSH address) or a local console. A LAN cable is not required. The vendor `wifi.service` can regenerate the hotspot at boot, so configure a persistent NetworkManager access point instead.

On the Pi, list the connection profiles:

```bash
nmcli -f NAME,TYPE,DEVICE connection show
```

Identify the existing robot hotspot profile (not a client Wi-Fi profile). Enter its exact name when prompted:

```bash
read -r -p "Hotspot connection profile: " C
```

Choose a strong WPA2 password (8–63 characters). Enter it when prompted; do not share it in a repository or log.

```bash
read -r -s -p "Hotspot WPA2 password: " PSK; echo
```

> [!IMPORTANT]
> Changing the hotspot can disconnect SSH. Prefer a local Pi console when available, and keep a recovery path. Confirm the selected profile and password before running the next block. If it fails, stop and repair the hotspot instead of proceeding.

```bash
sudo nmcli con modify "$C" 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi-sec.psk "$PSK" wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes &&
sudo systemctl disable wifi.service
unset PSK
```

If both commands succeeded, activate the profile (the Wi-Fi connection may drop):

```bash
sudo nmcli con up "$C"
```

### 2.2 Connect the PC

Return to the PC terminal in the repository root with the `spiderpi` environment active. Use the Ubuntu Wi-Fi menu to join the robot's hotspot with the password you configured. Alternatively, use the following terminal commands.

List available networks and Wi-Fi interfaces:

```bash
nmcli dev wifi list
ip -br link
```

If you already joined through the Wi-Fi menu, skip the connection block below. Otherwise enter the robot's SSID and the PC Wi-Fi interface name when prompted:

```bash
read -r -p "Robot hotspot SSID: " SSID
read -r -p "PC Wi-Fi interface: " WIFI_IF
```

```bash
nmcli --ask dev wifi connect "$SSID" ifname "$WIFI_IF"
```

Identify the active Wi-Fi connection profile (it may have a different name from the SSID):

```bash
nmcli -f NAME,TYPE,DEVICE connection show --active
```

```bash
read -r -p "PC robot Wi-Fi profile: " WIFI_PROFILE
```

```bash
nmcli con modify "$WIFI_PROFILE" 802-11-wireless.powersave 2 connection.autoconnect-priority 10
```

### 2.3 Configure SSH once on the PC

The default Pi username is `pi`. If you do not already have an SSH key, create one with the inline command `ssh-keygen -t ed25519` (do not overwrite an existing key). Install your public key on the Pi before running discovery:

```bash
ssh-copy-id pi@192.168.149.1
```

```bash
ssh -o BatchMode=yes pi@192.168.149.1 true
```

Proceed only if the second command succeeds. If the robot username differs, set `PI_HOST` to the matching user/address in `kit5_arm_act/config.env` and use that user in the SSH commands.

### 2.4 Discover and verify the robot (each session)

After power-on, allow the Pi to boot and reconnect the PC to its hotspot. Run from the repository root:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

This checks SSH, detects the camera and updates `PI_HOST` / `CAMERA_INDEX` in `kit5_arm_act/config.env`. It attempts to synchronise the Pi clock if it differs by more than 2 s. Resolve connectivity, clock or camera errors before Step 3. If you use another hotspot address, use that address consistently instead.

> [!NOTE]
> **Optional: Ethernet (LAN).** Use LAN instead of Steps 2.1–2.4 if Wi-Fi is unavailable or lower latency is needed. Connect the cable, set `PI_MAC` in `kit5_arm_act/config.env`, and follow the LAN profile and SSH setup in [the Ethernet instructions](docs/CARRY_GUIDE.md#2-network-and-ssh). After SSH key authentication works, run `bash kit5_arm_act/scripts/00_find_pi.sh` from the repository root. Then continue at Step 3. Do not configure or run the LAN path in addition to the default Wi-Fi path.

> [!NOTE]
> For multiple robots, use different 2.4 GHz channels (1, 6 or 11). Avoid competing auto-connect profiles on the PC. The Pi hotspot may not provide Internet access; finish dependency downloads first. To restore the vendor hotspot service on the Pi, use `sudo systemctl enable wifi.service` and reboot. Ethernet can be preferable if Wi-Fi latency or dropouts affect safe control.

## 3. Robot setup: deploy, calibrate, HOME

The carry task reuses the arm task's Pi environment, calibration and measured HOME, so do these steps first. Run them from the repository root.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh           # code to ~/kit5 on the Pi, venv with pyzmq + pygame
```

```bash
bash kit5_arm_act/scripts/02_kit_check.sh           # SDK, vendor services, servos 21-25, camera, battery (no motion)
```

```bash
bash kit5_arm_act/scripts/03_calibrate.sh           # SUPPORT THE ARM: torque is released, move each joint through its range
```

```bash
bash kit5_arm_act/scripts/03_home.sh --set          # camera preview, place the arm, Enter saves the measured HOME
```

```bash
bash kit5_arm_act/scripts/01_vendor_mode.sh --boot-kit5   # once: the Pi boots the KIT5 pad instead of the vendor programs
```

- `03_calibrate.sh` writes `kit5_arm_act/calibration/<ROBOT_ID>.json`.
- `03_home.sh --set` writes `kit5_arm_act/calibration/task_home.json` and sets `HOME_PULSES` and `HOME_VERIFIED="true"` in `config.env`.
- Until `--boot-kit5`, scripts pause the vendor pad program for each session. `sudo` on the Pi may ask for its password.
- `--boot-kit5` disables the vendor `joystick`/`spiderpi` boot services without removing them; `--boot-vendor` restores them. Step 4 then replaces the arm task's boot pad with the carry boot pad.

> [!IMPORTANT]
> Check the SDK, camera, servo IDs and battery before calibration. Support the arm when torque is released. Continue only after calibration and measured HOME have been saved; do not substitute another robot's calibration files.

## 4. Carry HOME and boot pad

All commands from here run in `kit5_walk_act/`.

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh                        # walk/carry code to ~/kit5walk (~/kit5 is not touched)
```

**Carry HOME.** The carry pose holds the block while walking and looks down at the block square. Start a host with the arm task's HOME. Then let `carry_set_home.py` move the arm to a goal, average one second of servo feedback and save it. It refuses a goal that sags more than 20 pulses or is not a stable XYZ start. It also saves one camera frame to `evidence/carry/`.

> [!WARNING]
> Choose a safe carry pose within your measured joint limits before starting. The values `499,470,60,240,111` in `carry.env` are a starting example, not a universal calibration. This command moves the arm; keep the workspace clear.

```bash
bash scripts/04_start_host.sh --bg
```

```bash
source ../kit5_arm_act/config.env
read -r -p "Carry goal (base,shoulder,elbow,wrist,gripper): " CARRY_GOAL
```

```bash
python tools/carry_set_home.py --ip "${PI_HOST#*@}" --robot-id "$ROBOT_ID" --goal "$CARRY_GOAL"
```

After the tool finishes (including on failure), stop the host:

```bash
bash scripts/04_start_host.sh --stop
```

Look at the saved frame. The block square must be visible and the gripper open. If not, adjust `--goal` and run it again. Then put the saved goal into `HOME_PULSES` in `carry.env`; the scripts refuse a mismatch. Copy the carry code and HOME to the Pi and install the carry boot pad:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh        # also copies calibration/carry_home.json
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk  # boot pad: XYZ at boot, START -> HOME keeping the grip -> WALK
bash scripts/02_boot_pad.sh --status
```

**Gait.** The shipped carry configuration provides the following starting gait settings; measure and verify them on your own robot:

- forward step 51 mm, turn 10°;
- a 2.5° right turn after forward steps 2, 5 and 8, as a forward-drift compensation; adjust to your robot.

Check your robot with the boot pad before recording: hold D-pad up for 9 steps along the line. If the stride or drift differs, set `KIT5_GAIT_STRIDE_MM` or `KIT5_GAIT_FORWARD_TRIM_DEG` (and `..._EVERY`, `..._FIRST`) for recording **and** evaluation. The gait is stored in the dataset and the checkpoint (setup contract). A mismatch stops the run.

> [!IMPORTANT]
> Do not record until the camera sees the marked square, the carry HOME matches the measured file, and the robot can walk safely along the track. If you change gait or HOME after recording, collect a matching dataset rather than bypassing the setup contract.

## 5. Teleoperation

Practise on the boot pad first; it needs no PC. Recording uses the same buttons.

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

Choose a dataset name of the form `spiderpi_carry_<name>`, for example `spiderpi_carry_team1`, and use it for every session:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

- Each run records 10 episodes and appends them to the same dataset. Repeat the command for as many sessions as needed; choose the number and coverage of demonstrations for your task.
- READY shows the row of `eval/recording_plan_carry.csv` for the next episode: red and green blocks in turn, straight, in the centre of the square.
- After each session the script checks the new episodes (`tools/check_walk_dataset.py`) and appends a line to `evidence/03_recording/sessions.csv`.

**Operator rules.** They keep the demonstrations consistent:

- Hold D-pad up without pausing.
- Final correction: at most one 10° turn and one extra step. No side steps, no fine (L1) buttons.
- Press R1 as soon as the block is over the cup, then SELECT.
- Reset: robot on the start line, block in the centre of the square, arm at HOME, cup at the end of the line.
- Every saved episode is used for training. Record a failed or out-of-order episode again with X before saving. Keep an episode with a re-grasp.

> [!WARNING]
> **Optional rest between sessions.** Support the body and arm before running `bash scripts/00_rest.sh rest` (all 23 servos release torque). When ready, run `bash scripts/00_rest.sh wake`.

After a rest or a knock, check that every leg matches its mirror leg before recording again. A slipped leg servo changes the walk.

## 7. Review the episodes

After each session, look at the new episodes in LeRobot's viewer and read the output of the automatic check:

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

Check that the arm camera sees the block during the approach, that the robot walks without long pauses, and that the release happens over the cup.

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

**Validation split.** By default LeRobot holds out the last 20 % of the episodes (`EVAL_SPLIT` in `config.env`). Keep the default split unless you deliberately choose a separate validation set. Optionally set `KIT5_VAL_HOLD_OUT` to a comma-separated list of valid, distinct episode indices from your own dataset (for example `export KIT5_VAL_HOLD_OUT=1,7,12` only if those indices exist). Choose the split before training and keep it fixed for checkpoint selection.

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train local act_spiderpi_carry   # KIT5_CARRY_RAW still set
```

**Settings.** ACT in LeRobot 0.6.2:

- ResNet18 (ImageNet), dim 512, 4 encoder / 1 decoder layers, VAE latent 32, KL weight 10;
- chunk 100, `n_action_steps` 20;
- 40 000 steps, batch 8, lr 1e-5, weight decay 1e-4, seed 1000;
- a checkpoint every 5 000 steps (8 checkpoints).

**Output.**

- `outputs/train/<policy>/`: checkpoints, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<policy>.csv`: which episodes are train and which are validation;
- `evidence/05_training/<policy>_input.json`: the dataset and setup the run is bound to.

> [!NOTE]
> **Optional: remote GPU server.** Local training is the default. To train on a server, set `TRAIN_HOST`, `TRAIN_PY` and `TRAIN_GPU` in `config.env` and follow [remote training](docs/CARRY_GUIDE.md#9-train-act). Fetch the trained checkpoints before Step 10. Do not run both local and remote training for the same run name.

Continue only after training finishes successfully and the checkpoint and split files are present. If a new terminal is opened, activate the environment, return to `kit5_walk_act/`, and set `KIT5_CARRY_RAW` to the same dataset again.

## 10. Choose a checkpoint offline

```bash
bash scripts/10_carry_pipeline.sh select act_spiderpi_carry   # KIT5_CARRY_RAW still set; KIT5_SELECT_DEVICE=cpu without a GPU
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

Results go to `evidence/07_offline/carry_select/` (`ranking.csv`, `selection.json` with the checkpoint's sha256).

> [!IMPORTANT]
> Inspect `ranking.csv` and `selection.json` before deployment. If the offline gates do not pass or selection is incomplete, investigate the dataset, calibration and training; do not bypass the gates.

## 11. Robot evaluation

Set up the track as in recording. Check the selection and the HOME first; this does not move the robot:

```bash
bash scripts/11_carry_eval.sh verify
```

> [!IMPORTANT]
> Continue only after verification succeeds. Reset the robot and block, clear the track, and keep the gamepad stop button accessible before starting a physical trial.

```bash
bash scripts/11_carry_eval.sh demo
```

Each `demo` call runs one trial. Choose the red or green block and reset the same scene before each trial. The policy takes camera and robot state as input; block colour is not provided as a separate label.

- The script prints the scene and waits for Enter before the robot moves. Hold B for 0.5 s to stop; the trial then counts as a fail.
- After the trial, answer one question: `t` = success (the block is in the cup and nobody touched the robot or the block) or `f` = fail. A `demo` trial also asks the block colour (`r` / `g`).
- Results go to `evidence/06_eval/demo_trials.csv` (trials DEMO01, DEMO02 ...), with a trace folder per trial. Count successes there for the live demo.
- For another policy name: `KIT5_CARRY_SELECTION=evidence/07_offline/<name>_select/selection.json bash scripts/11_carry_eval.sh demo`.
- `robot RED` / `robot GREEN` run the fixed red / green layouts of `eval/layouts_carry.csv`, if you want to repeat exactly the same scene.

**Default rollout settings** (`11_carry_eval.sh`; record any changes as a separate configuration):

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

## 12. Policy and execution architecture

The ACT policy runs at 15 Hz. Inputs are a 640×480 RGB arm camera and an 8-D robot state (5 arm joints plus 3 gait channels masked to zero). Outputs are 5 arm targets in servo pulses and 3 gait commands (vx, vy, wz); the host translates gait commands into vendor gait steps. The policy is combined with execution guards and low-level controllers as follows:

| Decided by ACT (learned) | Decided by a rule or the low level |
|---|---|
| Reach trajectory and the moment to close | Grasp latch: close fully once ACT asks to close |
| Walk forward, turn, stop | Arm to HOME after a confirmed grasp, open at release (same motions as START / R1) |
| Request gripper release | Legs locked until the arm is at HOME and holding |
| | A turn requested during a step is still executed |
| | Release fallback after 4 s still |
| | Vendor gait: 51 mm steps, 10° turns, 2.5° trim after steps 2, 5, 8 |
| | Host writes only servos whose target changed (2-pulse deadband) |

## 13. Evaluate your own trained policy

Repeat Step 11 for the number of trials appropriate to your task. Reset the scene for each trial, record success or failure (including interrupted trials), and keep the per-trial traces.

- Success criterion: the block is in the cup within 120 s without human intervention.
- Report task success as successful trials divided by total trials. Log any failure modes and whether a release fallback was needed.
- Record the dataset, validation split, checkpoint SHA and rollout settings so you can reproduce your evaluation.
- Choose checkpoints on validation data. For an independent evaluation, freeze the checkpoint, guard settings and scene protocol before testing; do not use test outcomes to select or tune them.
- The provided setup assumes straight, centred blocks and starts on a line; evaluate other layouts separately. Retraining is not bit-exact (cuDNN may be nondeterministic). Normalisation in the default LeRobot workflow includes validation episodes.

Your own result depends on calibration, demonstrations, training, gait, lighting and deployment conditions. No fixed success rate is required or guaranteed by this guide.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `Pi ... not reachable` | Robot on (the Pi boots in ~40 s). Wi-Fi: reconnect to the robot hotspot, verify SSH, then run `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` from the repository root. Optional LAN: see Step 2 note. |
| `config.env and measured task_home.json differ` | Run `03_home.sh --capture` (arm task) or fix `HOME_PULSES` in `carry.env` to match `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop`, then run the command again |
| `Wrong feature order or shape: action` | The venv imports plugins from another checkout: run `00_setup_pc.sh` from this checkout again |
| Setup contract mismatch at record or eval | Gait, HOME, camera or FPS differ from the dataset/checkpoint: use the same values, or record a new dataset |
| `Another recording is already running` | Stop the other recorder with B (one recorder per host) |
| Robot walks crooked after a rest | Check the leg horns and servos against the mirror leg; re-check the 9-step drift |
| Some live terminal text is in Vietnamese | READY/recording prompts come from the course code: "San sang" = ready, "LUOT" = episode, "Khoi" = block |

## 15. Repository structure

| Folder | Content |
|---|---|
| `plugins/lerobot_robot_spiderpi` | LeRobot robot plugin: PC client, Pi host (arm servos, gait channels, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Gamepad teleoperator with arm IK and the carry pad flow; recorder with READY/SAVE/discard states |
| `kit5_arm_act/` | Shared setup: PC venv, `config.env.example`, Pi deploy, calibration, HOME, host; Pi programs in `pi/` |
| `kit5_walk_act/` | Carry task: `carry.env`, record / train / select / robot-eval scripts, carry guard, relabel and mask tools, walk boot pad |
| `tests/`, `kit5_walk_act/tests/` | Tests without hardware (no robot, GPU or network) |
| `tools/check_public.py` | Audit before sharing: machine paths, addresses, secrets, bundled assets |

## 16. License

Code is [MIT licensed](LICENSE); see [third-party notices](THIRD_PARTY_NOTICES.md). This is not an official Hiwonder package.
