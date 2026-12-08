# SpiderPi Pro Imitation Learning

[Tiếng Việt](README.vi.md)

Learn a pick-and-place task combined with walking on the Hiwonder SpiderPi Pro from teleoperated demonstrations and [LeRobot](https://github.com/huggingface/lerobot). This README goes from installation to data collection, ACT training and evaluation on the real robot.

**Task:** grasp a block, bring the arm to the carry pose, walk along a line and drop the block into a cup.

**Workflow:** Install → Connect → Calibrate → Teleoperate → Record → Build dataset → Train ACT → Select checkpoint → Evaluate on the robot.

The repository ships no model, dataset or calibration file: you create them on your own machine.

## Contents

0. [Before you start](#0-before-you-start)
1. [PC setup](#1-pc-setup)
2. [Connect over Wi-Fi (default)](#2-connect-over-wi-fi-default)
3. [Robot setup: deploy, calibration, HOME](#3-robot-setup-deploy-calibration-home)
4. [Carry HOME and boot pad](#4-carry-home-and-boot-pad)
5. [Gamepad controls](#5-gamepad-controls)
6. [Record demonstrations](#6-record-demonstrations)
7. [Review episodes](#7-review-episodes)
8. [Build the training dataset](#8-build-the-training-dataset)
9. [Train ACT](#9-train-act)
10. [Offline checkpoint selection](#10-offline-checkpoint-selection)
11. [Evaluate on the robot](#11-evaluate-on-the-robot)
12. [Policy and execution](#12-policy-and-execution)
13. [Reporting results](#13-reporting-results)
14. [Troubleshooting](#14-troubleshooting)
15. [Repository layout](#15-repository-layout)
16. [License](#16-license)

## 0. Before you start

- **Robot.** SpiderPi Pro (18 leg servos, 5-DoF arm on servos 21–25) running the vendor Raspberry Pi image and SDK. User `pi`, SDK at `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. The arm camera and the vendor USB gamepad receiver are plugged into the Pi.
- **PC.** Ubuntu with built-in or USB Wi-Fi and Internet access for installation. An NVIDIA GPU is recommended for training; without one, tests and inference still run (slower).
- **Track.** Flat floor, a black tape line about 60 cm long, a start line, a 5 × 5 cm cell at the start for the block, and a cup at the end of the line. Keep the lighting and the cup position the same throughout.
- **Block.** A 4 cm red or green block, placed straight in the centre of the cell. A trial succeeds when the block ends in the cup within 120 s with no human intervention.

Run each code block in the terminal it names (PC or Pi). Stop and fix any error before the next step.

> [!IMPORTANT]
> **Expected results.** Under each command block, a note shows the lines the terminal should print when the step
> worked. Compare them before running the next block. Numbers (frames, times, pulses, test counts) may differ; the
> wording of `[PASS]`, `OK` and `Next:` lines should match. Stop on `[FAIL]`, `Error` or `Traceback`, or if a command
> hangs for more than about a minute, and look it up in [section 14](#14-troubleshooting).

> [!WARNING]
> The real robot moves. Keep hands and obstacles out of its workspace, support the arm and body before servos are released, and keep the gamepad stop ready (hold B for 0.5 s).

## 1. PC setup

Install the system tools and clone the repository:

```bash
sudo apt install git openssh-client rsync network-manager iproute2 ffmpeg iw
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) if needed, then create the environment and run the setup script:

```bash
conda create -y -n spiderpi -c conda-forge --override-channels python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh
```

> [!NOTE]
> Expected result: the script ends with
> `Imports OK. Python: .../envs/spiderpi/bin/python | torch 2.11.0+cu128 | CUDA available: True`
> (`False` on a PC without an NVIDIA GPU), a test line `... passed`, then
> `LEROBOT_PY=... set in .../kit5_arm_act/config.env. Next: bash kit5_arm_act/scripts/00_doctor.sh; ...`.

PC without an NVIDIA GPU: replace the last line with `TORCH_BACKEND=cpu bash kit5_arm_act/scripts/00_setup_pc.sh`.

The script installs PyTorch 2.11, LeRobot 0.6.2 (pinned in `kit5_arm_act/requirements-pc.txt`) and the two plugins, runs the tests and creates `kit5_arm_act/config.env`. It needs about 6 GB of disk and 5–15 minutes.

Check the installation (works with the robot switched off; the first line prints `True` on a GPU PC):

```bash
python -c "import torch, lerobot; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
bash kit5_arm_act/scripts/00_doctor.sh
```

> [!NOTE]
> Expected result: `2.11.0+cu128 True` (GPU PC), `... passed` with no `failed`, and from the doctor
> `[PASS] Python/plugins: 9/9 imports`, `[TODO] Calibration`, `[TODO] HOME`, `[NOT CHECKED] ...` and
> `Next: the PC is ready. TODO is normal before the robot steps: ...`. The two TODO lines are normal here.
> An NVIDIA PC that prints `False`: see section 14 (driver/library mismatch, reboot).

Right after cloning, `00_doctor.sh` reports missing calibration and HOME; step 3 creates them.

In every new terminal run `conda activate spiderpi` first. Without conda: install [uv](https://docs.astral.sh/uv/getting-started/installation/), run `conda deactivate`, then the same script; it creates a venv in `~/.local/share/kit5/lerobot` (`source ~/.local/share/kit5/lerobot/bin/activate`).

**Configuration.** Scripts read `kit5_arm_act/config.env` (carry also `kit5_walk_act/walk.env` and `carry.env`); the defaults match this robot.

Finish this section while the PC still has Internet, before joining the robot hotspot.

## 2. Connect over Wi-Fi (default)

The PC joins the robot's own hotspot: SSID `HW-54001210`, Pi address `192.168.149.1`. No router, ROS or rosbridge is needed.

### 2.1 Join the robot hotspot (PC)

1. Power the robot and wait about 40 s for the Pi to boot.
2. On the PC, join the Wi-Fi `HW-54001210` (vendor default password: `hiwonder`).
3. In a PC terminal, log in to the Pi. User `pi`, default password `raspberrypi` (not the Wi-Fi password):

```bash
ssh pi@192.168.149.1
```

> [!NOTE]
> Expected result: the Pi login banner (`Linux raspberrypi ...`) and a Pi prompt. If nothing happens for 30 s,
> the PC is not on `HW-54001210` yet: Ctrl+C, check the Wi-Fi and run it again.

### 2.2 Fix the hotspot (Pi, once)

The vendor `wifi.service` rebuilds the hotspot at every boot, sometimes on another channel or IP, so Wi-Fi drops out. **In the SSH session on the Pi**, turn it off and keep one fixed hotspot:

```bash
sudo systemctl disable wifi.service
sudo nmcli con modify HW-54001210 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes
sudo nmcli con up HW-54001210
```

> [!NOTE]
> Expected result: `Connection successfully activated (D-Bus active path: ...)`; then the SSH session stops answering.

If `nmcli con modify` reports a missing password (psk), add `wifi-sec.psk '<password>'` at the end of it.

The last command restarts the hotspot: Wi-Fi drops for about 10 s and the SSH session stops answering. Leave the Pi, because step 2.3 runs on the PC:

```bash
exit
```

If the terminal does not respond, press Enter, then type `~.` to close the SSH session. Make sure the PC is back on `HW-54001210`.

### 2.3 Configure the PC (PC, once)

Turn off Wi-Fi power saving for the robot network and reconnect: the setting applies only to a new connection.

```bash
nmcli con modify HW-54001210 802-11-wireless.powersave 2 connection.autoconnect-priority 10
nmcli con up HW-54001210
```

> [!NOTE]
> Expected result: `Connection successfully activated (D-Bus active path: ...)`.

Install an SSH key so scripts can log in without a password (`ssh-copy-id` asks for `raspberrypi` once):

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id pi@192.168.149.1
ssh -o BatchMode=yes pi@192.168.149.1 true && echo "SSH key OK"
```

> [!NOTE]
> Expected result: the last line is `SSH key OK`. On a second run `WARNING: All keys were skipped because they
> already exist on the remote system` is normal.

If the PC has other saved Wi-Fi networks, turn off their auto-connect so it stays on the robot hotspot.

### 2.4 Check the Pi (each session)

Power the robot, wait about 40 s, make sure the PC is on `HW-54001210`. From the repository root:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

> [!NOTE]
> Expected result: `== SSH ==` shows `raspberrypi | Raspberry Pi 5 Model B ... | Python 3.11.2`, `== PC Wi-Fi ==`
> shows `power saving off`, `== Cameras on the Pi ==` lists `/dev/video0`, `== config.env ==` shows
> `Set PI_HOST=...` (first run) or `Up to date: PI_HOST=pi@192.168.149.1 CAMERA_INDEX=0`, and the last line is
> `[PASS] Wi-Fi link is fast and steady enough for recording.`
> `Pi clock offset: ... s (report only)` is normal on the hotspot.

The script checks SSH, the camera and the PC's Wi-Fi power saving (it prints the fix if power saving is still on), updates `config.env`, and reports the Pi clock offset without changing it.

The last section tests the Wi-Fi link for about 10 s. It downloads from the Pi as the camera stream will (about 20 Mbit/s) and pings the Pi meanwhile. The steps before recording send little data, so a weak adapter passes them all and fails only at section 6. Read the verdict:

| Last line | Meaning | What to do |
|---|---|---|
| `[PASS] Wi-Fi link ...` | Fast and steady enough | Go on |
| `[WARN] Wi-Fi link is marginal ...` | Recording runs, control may lag | Try the numbered steps it prints, then run the check again |
| `[FAIL] Wi-Fi link too weak ...` | Recording would lag, then stop | Follow the numbered steps it prints (replug the adapter, change USB port, move closer) and run the check again until `[PASS]` or `[WARN]` |

Above the verdict it prints the adapter (`USB 2.0 port`, `USB 3 port`, `built-in`, signal in dBm), the download speed, the ping loss and worst delay, and any `Driver:` error the adapter logged during the test. The same test runs for 4 s at the start of `06_record.sh` and `11_carry_eval.sh robot|demo` and stops them on `[FAIL]`.

## 3. Robot setup: deploy, calibration, HOME

Do this once, in the order below, from the repository root. Move to the next command only when the previous one has finished and passed.

First copy the code to the Pi: the script creates `~/kit5_clone` and the Python environment on the Pi. The robot does not move.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh
```

> [!NOTE]
> Expected result: `Clone Pi environment OK` and `Original boot service and files were not changed.`
> (the `pygame ... Hello from the pygame community` lines are normal). If it hangs after
> `Deploying clone files only ...` for more than 30 s, press Ctrl+C and run it again.

Next check the robot: SDK, vendor services, the 5 arm servos (21–25), camera and battery. The robot does not move. Continue only when every item passes.

```bash
bash kit5_arm_act/scripts/02_kit_check.sh
```

> [!NOTE]
> Expected result: a JSON report with five `positions`, `battery_mV` (about 12 400 or more is safe for
> walking; charge below about 12 000), a camera with `"ok": true`, then
> `Servo reads: 100.0 Hz for all five servos. ...` and `Report: .../report.json`. An occasional
> `WARNING:root:Reused last position for [...] (1 stale cycles)` is normal.

Once `02_kit_check.sh` passes, calibrate the arm. **SUPPORT THE ARM:** after the command starts, the arm servos are released; move each of the 5 joints to both ends of its range, one after another, as the terminal says. Open the gripper fully and push each joint all the way: the fixed HOME below needs every joint inside the measured range (gripper 111 needs a MIN of 111 or lower). The measured joint limits are saved to `kit5_arm_act/calibration/spiderpi_kit5.json`; the script then checks HOME against them and, if a joint fell short, names it and asks you to calibrate again.

```bash
bash kit5_arm_act/scripts/03_calibrate.sh
```

> [!NOTE]
> Expected result: a live MIN / POS / MAX table while you move the joints, `Saved ranges ...`, the JSON file, then
> `[PASS] HOME 499,470,60,240,111 lies inside every measured joint range.` and
> `Saved .../calibration/spiderpi_kit5.json. Next: bash kit5_arm_act/scripts/03_home.sh --default ...`.
> A `[FAIL] ... gripper: measured ..., HOME needs 111` line means: calibrate again and open the gripper fully.

Then save HOME, the start pose of every episode. The arm moves by itself to the fixed HOME `499,470,60,240,111` (base, shoulder, elbow, wrist, gripper): camera looking down at the block cell, gripper open. Clear the space around the arm and press Enter to move. The script checks that the arm does not sag more than 20 pulses and opens the camera view on the PC; when the block cell is in view, press Enter to save. A fixed HOME keeps the camera view and the grasp position the same as in the reference data, so the arm is not placed by hand.

```bash
bash kit5_arm_act/scripts/03_home.sh --default
```

> [!NOTE]
> Expected result: two Enter prompts, `Feedback {...} | sag {...}` with every sag within ±20, then
> `[SAVED HOME] goal {...}`, `[HOME SYNCED] {...}`,
> `Measured HOME saved on Pi and PC. START and recorder use this HOME. No data recorded.` and
> `Previous boot-pad activity restored after clone setup.` A few
> `channel 2: open failed: connect failed: Connection refused` lines at the start are normal.

The script saves `kit5_arm_act/calibration/task_home.json` and sets `HOME_VERIFIED="true"` in `config.env`. If it reports more than 20 pulses of sag or a pose outside the joint limits, check the calibration and the arm servos.



## 4. Carry HOME and boot pad

From here on, every command runs in `kit5_walk_act/`. First copy the walk/carry code to the Pi (`~/kit5walk_clone`, leaves `~/kit5_clone` alone):

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh
```

> [!NOTE]
> Expected result: `Clone Pi environment OK` and
> `Original runtime, calibration cache and boot service were not deployed or restarted.`

Next save the carry HOME. The carry task has its own HOME file (`calibration/carry_home.json`) with the same pose `499,470,60,240,111`: the start pose of every episode, and also the pose the arm returns to when you press START after the grasp (the gripper stays closed on the block) before the robot walks. Start the host; the tool moves the arm to this pose, averages the servo feedback for 1 s, saves the file and a camera image in `evidence/carry/`; then stop the host:

```bash
bash scripts/04_start_host.sh --bg
python tools/carry_set_home.py --ip 192.168.149.1 --goal 499,470,60,240,111
bash scripts/04_start_host.sh --stop
```

> [!NOTE]
> Expected result: `Host ready. End this session with B or 04_start_host.sh --stop; ...`, then `goal`, `feedback`
> and `error` (each joint within about ±10), `Saved .../calibration/carry_home.json and
> .../evidence/carry/carry_home_<time>.jpg`, and after the stop
> `Boot pad resumed after clone session: ['kit5-walk-pad.service']`.

Check the saved image: the block cell must be visible and the gripper open. `HOME_PULSES` in `carry.env` is already `499,470,60,240,111`, nothing to edit.

Then copy carry HOME to the private Pi runtime and open the interactive pad test:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk
```

> [!NOTE]
> Expected result: `Clone pad test: keep this terminal open. ...`, a 4-step gamepad checklist, then
> `Pad USB WirelessGamepad: xyz mode, MODE = button 12` and `XYZ mode (2 beeps): ...`.

### Required: check the gamepad before recording

Follow the checklist the command prints; every step answers with a beep and a line in the terminal:

1. XYZ mode (2 beeps): sticks and R2 / R1 move the arm and gripper as in section 5.
2. **START**: arm to HOME keeping the grip, then WALK (1 beep) → `Carry: START -> arm HOME keeping gripper ... -> WALK`.
3. Hold **D-pad up for 9 steps**: the robot follows the line → `Forward drift trim: step 2, right 2.50 deg` (steps 2, 5, 8; these short right turns are automatic).
4. **R1**: the gripper opens → `Carry: R1 -> gripper open ...`.

MODE in WALK returns to XYZ (2 beeps). When everything works, press **Ctrl+C** (`KIT5 pad service stopped`, `Boot pad resumed after clone session: [...]`) and go to section 6. If a step gets no beep or line, or the robot leaves the line, fix it first.

**Gait settings.** `carry.env` uses a 51 mm forward step, a 10° turn, and a 2.5° right turn after forward steps 2, 5 and 8 to cancel straight-line drift. If the robot drifts, adjust `KIT5_GAIT_STRIDE_MM` or `KIT5_GAIT_FORWARD_TRIM_DEG` (and `..._EVERY`, `..._FIRST`), stop and reopen the interactive pad test with the command above to apply the settings, and repeat the check. Keep the same settings for recording **and** evaluation. Gait, HOME, camera and FPS are stored in the dataset and checkpoint (setup contract); commands stop on a mismatch.

## 5. Gamepad controls

Practise in the interactive pad test first (keep its PC terminal open). Recording uses the same buttons.

| Mode | Button | Effect |
|---|---|---|
| READY | START | Check the arm is at HOME, start recording in ARM mode |
| ARM | Left stick / D-pad | Gripper forward / back and sideways (hold L1 = slow) |
| ARM | Right stick up / down | Gripper up / down (Z only: right stick left / right and Y / A do nothing) |
| ARM | R2 | Close the gripper on the block |
| ARM | START | Arm back to HOME still gripping, switch to LEGS (1 beep) |
| LEGS | D-pad up (hold) | Walk forward, 51 mm per step |
| LEGS | Right stick left / right | Turn 10° (hold L1: quarter steps) |
| LEGS | R1 | Open the gripper, the block drops |
| Any | SELECT / X / hold B 0.5 s | Save episode / re-record episode / stop the session |

START and R1 are programmed arm motions; when the robot runs on its own, the guard uses the same motions (section 12).

## 6. Record demonstrations

**Before running the recorder, complete the gamepad and 9-step walking check in section 4.**

Name the dataset `spiderpi_carry_<name>` and use the same name for every session:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

> [!NOTE]
> Expected result: first `[PASS] Wi-Fi link: ... Mbit/s ...` (on `[FAIL]` the session does not start: see
> section 2.4), then for each episode `[SAVED] ... frames=...`, at the end `[DONE] ...`,
> `Saved episodes 0-9 (dataset now has 10).`,
> `Integrity: OK (8 channels, frames/videos, every episode starts at HOME)`, a table with one line per episode
> (grip about 650, `arm@HOME ok`) and `Boot pad resumed after clone session: [...]`. Warnings
> `Control loop is running slower (... Hz) than the target FPS` are common, more on Wi-Fi; the data are fine when
> Integrity is OK. The recorder status lines are in Vietnamese without accents: `Luot` = episode, `Dang ghi` =
> recording, `Luu thanh cong` = saved. Charge the battery before long sessions.

- Each run records 10 episodes and appends them to the same dataset.
- The READY screen shows the next episode from `eval/recording_plan_carry.csv`: red and green blocks alternate, straight in the centre of the cell.
- After each session the script checks the new episodes (`tools/check_walk_dataset.py`) and adds a line to `evidence/03_recording/sessions.csv`.

**Driving rules** (keep the episodes consistent):

- Hold D-pad up continuously, without pauses.
- Final correction: at most one 10° turn and one extra step; no side steps, no L1.
- Press R1 as soon as the block is over the cup, then SELECT.
- Reset every episode: robot on the start line, block in the centre of the cell, arm at HOME, cup at the end of the line.
- Build uses every saved episode by default. Review quality first; optionally select raw indices with `KIT5_CARRY_KEEP` before building. Do not apply the reference indices to a new recording.

Breaks between sessions: support the body and arm, then `bash scripts/00_rest.sh rest` (23 servos released); when ready, `bash scripts/00_rest.sh wake`. Each asks you to support the robot and press Enter; `rest` ends with `Torque is OFF on all 23 servos; the boot pad is paused. ...`, `wake` with `All 23 servos have torque again and the walk boot pad runs. ...`. After a rest or a knock, compare each leg with its mirror leg: a slipped leg servo changes the gait.

## 7. Review episodes

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

> [!NOTE]
> Expected result: a Rerun window with the camera, state and action of the episode; the terminal shows
> `Logging to Rerun` and a progress bar to 100 %.

Check that the arm camera sees the block on approach, the robot walks without long stops, and the block is released over the cup.

## 8. Build the training dataset

Set the dataset name once in the terminal; `build`, `train` and `select` all read it:

```bash
export KIT5_CARRY_RAW=spiderpi_carry_team1
bash scripts/10_carry_pipeline.sh build
```

> [!NOTE]
> Expected result: one line per episode (`{'episode': 0, ..., 'kept': ..., 'cut': ...}`), then
> `.../spiderpi_carry_team1_intent: N episodes, M frames (validated)`,
> `..._intent_nogaitstate: observation.state ['gait.vx', 'gait.vy', 'gait.wz'] = 0 in M frames` and
> `Next: KIT5_CARRY_RAW=spiderpi_carry_team1 bash scripts/10_carry_pipeline.sh train`.

Result: `data/spiderpi_carry_team1_intent_nogaitstate` (LeRobot v3.0), made by two tools:

1. `tools/relabel_carry.py --keep-wait-s 1.0`: while walking, frames without a button press get the operator's next command (intent labels); waits (grasp → START, HOME → first step, stop → R1) are cut to 1 s; the episode tail is cut 1 s after the gripper opens. Why: ACT's L1 loss learns the median, so many waiting frames teach the model to stand still.
2. `tools/mask_gait_state.py`: sets the 3 leg channels of the state to 0 (evaluation feeds 0 too). Why: seeing them, the policy copies its own leg state and stands still.

**Train / val split.** By default LeRobot holds out the last 20 % of episodes for validation (`EVAL_SPLIT` in `config.env`). To choose other validation episodes: `export KIT5_VAL_HOLD_OUT=1,7,12` (episode indices in your dataset) before training, and keep it for checkpoint selection.

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train --steps=40000 --policy.device=cuda
```

> [!NOTE]
> Expected result: `Train/eval split: ... train, ... eval`, a progress bar to the last step, `End of training`,
> `Training snapshot verified`, then
> `Checkpoint: .../outputs/train/act_spiderpi_carry_<date>_<time>/checkpoints/last/pretrained_model ...`.

`KIT5_CARRY_RAW` must still be set. Both flags are the project defaults, written out so they are easy to change on the command line: `--steps=10000` for a quick trial run, `--policy.device=cpu` on a PC without an NVIDIA GPU (much slower). Other `lerobot-train` flags are passed on too, e.g. `--batch_size=4` if the GPU runs out of memory.

Each training gets a run name with the date and time, e.g. `act_spiderpi_carry_20261129_1430`, so several runs on one day never collide. The latest run name is written to `outputs/train/latest_carry_run.txt`; `select` uses it unless told otherwise. Your own name: `bash scripts/10_carry_pipeline.sh train act_spiderpi_<name> --steps=40000`.

**Configuration** (ACT in LeRobot 0.6.2): ResNet18 (ImageNet), dim 512, 4 encoder / 1 decoder layers, VAE latent 32, KL weight 10; chunk 100, `n_action_steps` 20; 40 000 steps, batch 8, lr 1e-5, weight decay 1e-4, seed 1000; a checkpoint every 5 000 steps (8 checkpoints).

**Outputs:**

- `outputs/train/<run>/`: checkpoints, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<run>.csv`: which episodes are train and which are val;
- `evidence/05_training/<run>_input.json`: the dataset and setup the run is bound to.

In a new terminal, activate the environment, `cd kit5_walk_act` and set `KIT5_CARRY_RAW` again.

## 10. Offline checkpoint selection

```bash
bash scripts/10_carry_pipeline.sh select
```

> [!NOTE]
> Expected result: `Checkpoint <step>, validation episode <n>: scored` lines, then
> `Selection: .../evidence/07_offline/<run>_select/selection.json (now the default of 11_carry_eval.sh)` and
> `Robot: bash scripts/11_carry_eval.sh verify, then bash scripts/11_carry_eval.sh demo`.

This scores the latest run (PC without a GPU: prefix `KIT5_SELECT_DEVICE=cpu`). Every checkpoint is scored on the validation episodes with 6 inference modes: `te` (temporal ensembling), `chunk1`, `chunk5`, `chunk10`, `chunk20` (action queues of that length) and `tegrasp5` (temporal ensembling for the grasp, then a 5-step queue). Gates: grasp pose, gripper-close timing, walking direction, no unsafe command.

Results go to `evidence/07_offline/<run>_select/`, e.g. `carry_20261129_1430_select/` (`ranking.csv`, `selection.json` with the checkpoint's sha256). The latest selection becomes the default of `11_carry_eval.sh`: it picks the checkpoint, while the robot always runs `tegrasp5` (section 11). Read `ranking.csv` before running the robot; if no checkpoint passes the gates, check the dataset, calibration and training.

## 11. Evaluate on the robot

Set up the track as for recording. Check the checkpoint and HOME (the robot does not move):

```bash
bash scripts/11_carry_eval.sh verify
```

> [!NOTE]
> Expected result: `Selection: evidence/07_offline/<run>_select/selection.json` and
> `Checkpoint <run> / <step>, offline mode <mode>.` with no Traceback. A setup-contract error means the
> calibration, HOME or `SETUP_ID` differ from the ones the model was trained with (section 14).

Run a demo session, e.g. 10 trials:

```bash
bash scripts/11_carry_eval.sh demo --10
```

> [!NOTE]
> Expected result: `SpiderPi Pro · Carry task demo`, `TRIAL 01 / 10   DEMO`, `▶ START ...`, `■ STOP ...`,
> the two questions, `→ D01  TRUE   green   26.5 s   Running total: 1/1`, and at the end `SUMMARY`, `Total: ...`
> and `Saved: evidence/06_eval/demo_<date>_<time>`.

- `demo` without a number is 1 trial; `demo --5` is 5 trials. `demo --dry` rehearses the screen and questions with a short timer, without the robot.
- Each trial opens with `TRIAL 01 / 10   DEMO`. Put the robot on the start line and a red or green block in the centre of the cell, then press Enter (q = end the session): the screen shows `▶ START` with the date and time, a running timer, then `■ STOP`. Hold B for 0.5 s to stop the robot; that trial counts as a failure.
- After each trial answer `t` = success (block in the cup, nobody touched the robot or the block) or `f` = failure, then the block colour used (`r` = red, `g` = green); after a failure you may add a one-line note. A line such as `→ D02  FALSE  red    31.0 s   Running total: 1/2` follows. The policy sees only the camera and state, it is not told the colour.
- At the end the terminal prints `SUMMARY  YYYY-MM-DD`: one line per trial (colour, true/false, time), the total and per-colour success, and the mean time of the successful trials. Every line fits 64 columns, so the terminal can be screen-recorded beside the robot video.
- Each session has its own folder `evidence/06_eval/demo_YYYYMMDD_HHMMSS/`: `trials.csv`, `summary.txt` and one trace folder per trial.
- Another model: `KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json bash scripts/11_carry_eval.sh demo --10`.
- `robot RED` / `robot GREEN` run the fixed red / green layouts of `eval/layouts_carry.csv`, to repeat exactly one scene.

**Default rollout settings** (`11_carry_eval.sh`; report any change as a separate configuration):

| Setting | Value | Variable |
|---|---|---|
| Inference mode | `tegrasp5` (TE coefficient 0.01 for the grasp, then a 5-step queue) | argument of `robot` |
| Grasp latch | when ACT asks to close, hold the arm and close fully | `KIT5_CARRY_GRASP_LATCH=1` |
| Release fallback | open the gripper if the policy stands still 4 s after walking | `KIT5_CARRY_RELEASE_FALLBACK_S=4` |
| Final turn | a turn command arriving mid-step is still executed, a full 10° | `KIT5_CARRY_RETAIN_FINAL_TURN=1`, `KIT5_CARRY_FINAL_TURN_FINE=0` |
| Arm write deadband | hold arm commands until they change by 2 pulses | `KIT5_CARRY_WRITE_DEADBAND=2` |
| Host servo writes | write only servos whose goal changed (`--write-changed-joints`) | `KIT5_HOST_WRITE_CHANGED=1` |
| Grasp align | off (ablation only) | `KIT5_CARRY_GRASP_ALIGN=0` |
| Maximum frame age | 1.5 s | `KIT5_MAX_OBS_AGE_S` |

Recording always writes all 5 servos; `06_record.sh` stops a rollout host before recording.

## 12. Policy and execution

The ACT policy runs at 15 Hz. Input: the 640×480 RGB arm-camera image and an 8-D state (5 arm joints, 3 gait channels set to 0). Output: 5 arm commands (servo pulses) and 3 gait commands (vx, vy, wz); the host turns the gait commands into vendor gait steps.

| ACT decides (learned) | Rules or low-level control decide |
|---|---|
| Arm reach trajectory and gripper-close timing | Grasp latch: close fully when ACT asks |
| Walk, turn, stop | Arm to HOME after a firm grasp, gripper open on release (same motions as START / R1) |
| Request to open the gripper over the cup | Legs locked until the arm is at HOME and holding the block |
| | A turn command arriving mid-step is still executed |
| | Release fallback after 4 s standing still |
| | Vendor gait: 51 mm step, 10° turn, 2.5° correction after steps 2, 5, 8 |
| | Host writes only servos whose goal changed (2-pulse deadband) |

## 13. Reporting results

- Success rate = `true` trials / all trials of the session (the table at the end of a demo session). A trial stopped with B counts as a failure.
- Report with it: dataset name, split file, run and checkpoint (sha256 in `selection.json`), rollout settings, and the failure modes seen.
- Select the checkpoint on validation; for the evaluation, freeze the checkpoint, guard settings and layout, and do not tune on evaluation results.
- Retraining does not give the same weights (cuDNN is not deterministic): compare by validation loss, offline gates and success rate, not by sha256.

Results depend on calibration, demonstrations, gait and lighting; this guide does not promise a fixed success rate.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `Pi ... not reachable` | Robot on and the Pi booted (~40 s), PC on `HW-54001210`; run `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` from the repository root |
| `Robot is resting; run 00_start_session.sh --wake` | All servos were left without torque by a rest. Support the body and arm, clear the legs, then from the repository root `bash kit5_arm_act/scripts/00_start_session.sh --wake` (the legs return to the vendor stance) |
| `No action acknowledgement from Pi` | The Wi-Fi link could not carry the camera stream (control lagged first). Run `00_find_pi.sh` (step 2.4): apply the power-saving fix if it prints one, and follow the numbered steps under its `[WARN]`/`[FAIL]` line. Then move `data/<dataset>/KIT5_CAPTURE_ERROR.json` out of the dataset folder and record again (saved episodes are kept). As a last resort add `HOST_EXTRA="${HOST_EXTRA:-} --jpeg-quality 80"` to `kit5_arm_act/config.env` (about half the bandwidth, slightly softer images) |
| `[FAIL] Wi-Fi link too weak for recording` | Printed by `00_find_pi.sh`, `06_record.sh` or `11_carry_eval.sh`. Follow its numbered steps. A `Driver:` line (for example `failed to get tx report from firmware`) means the USB adapter hung: unplug and replug it. A USB adapter in a USB 3 port disturbs 2.4 GHz Wi-Fi: use a USB 2.0 port or a short extension cable. If it keeps failing, use a PC with built-in Wi-Fi or another adapter. `KIT5_SKIP_LINK_CHECK=1` starts anyway (expect lag) |
| `No action acknowledgement from Pi` together with `[HINT] ... arm servos stopped answering`, or the host log shows `Position feedback incomplete` / `No position feedback from servo 21` | The servo bus stopped answering (battery or servo power), not the network; it stays dead until a power cycle (the boot pad then restarts in a loop). Support the robot, switch it off and on, charge the battery (about 12.4 V or more at rest; 12.0 V failed while walking), run `bash kit5_arm_act/scripts/02_kit_check.sh` from the repository root (all five servos must read), then record again. If it repeats on a full battery, check the arm servo cables |
| `[FAIL] The last session into <dataset> stopped with an error` | Printed by `06_record.sh` after a failed session. If no episode was saved it prints the `rm -rf` command for the empty folder; otherwise check the saved episodes (section 7), then remove `KIT5_CAPTURE_ERROR.json` to continue, or record under a new name |
| `[HINT] The Pi could not be reached` / `ssh: ... No route to host` during a session | The PC lost the link. A USB Wi-Fi adapter can hang (`journalctl -k` shows `failed to get tx report from firmware`, a Wi-Fi scan finds no network at all): unplug and replug it or reboot the PC, `nmcli con up HW-54001210`, then `bash scripts/04_start_host.sh --stop`. If it keeps happening, use a PC with built-in Wi-Fi or another adapter |
| `CUDA available: False` on a PC with an NVIDIA GPU, `nvidia-smi` says `Driver/library version mismatch`, or the live viewer warns `Software rasterizer detected` | The NVIDIA driver was updated but the PC was not restarted. Reboot, then `python -c "import torch; print(torch.cuda.is_available())"` must print `True`. Recording works without the GPU (with more `Control loop is running slower` warnings); training needs it |
| `kit5_arm_act/scripts/...: No such file or directory` | You are in `kit5_walk_act/`: use `../kit5_arm_act/scripts/...`, or run it from the repository root |
| Wi-Fi drops out at times | Check step 2.2 on the Pi (`systemctl is-enabled wifi.service` must say `disabled`) and power saving off on the PC (step 2.3) |
| `config.env and measured task_home.json differ` | From the repository root run `bash kit5_arm_act/scripts/03_home.sh --default` again; for carry, `HOME_PULSES` in `carry.env` must match `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop`, then run the command again |
| `Wrong feature order or shape: action` | The environment picks up plugins from another checkout: rerun `00_setup_pc.sh` from this checkout |
| Setup contract mismatch | Gait, HOME, camera or FPS differ from the dataset/checkpoint: use the old values, or record a new dataset |
| `Another recording is already running` | Stop the other recording with B (one recording per host) |
| Robot drifts after a rest | Check the leg servo horns against the mirror leg; measure the drift again over 9 steps |

## 15. Repository layout

| Folder | Contents |
|---|---|
| `plugins/lerobot_robot_spiderpi` | LeRobot robot plugin: PC client, Pi host (arm servos, leg channels, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Gamepad teleop with arm IK and the carry pad flow; recorder with READY/SAVE/cancel states |
| `kit5_arm_act/` | Shared setup: PC install, `config.env.example`, Pi deployment, calibration, HOME, host; Pi programs in `pi/` |
| `kit5_walk_act/` | Carry task: `carry.env`, record / train / select / evaluate scripts, carry guard, relabel and state-mask tools, boot pad |
| `tests/`, `kit5_walk_act/tests/` | Hardware-free tests (no robot, GPU or network) |

## 16. License

The code is under the [MIT license](LICENSE); see the [third-party notices](THIRD_PARTY_NOTICES.md). This is not an official Hiwonder package.

Source provenance: `tools/reference_manifest.json`, checked by `tools/check_reference.py` (part of `tools/check_release.sh`).
