# Changelog

## Unreleased: reference export and isolated deployment

- Rebuilt the clone from the original reference snapshot; source hashes and reviewed adaptations are recorded in `tools/reference_manifest.json`. The original PC project is kept unchanged.
- Pi deployment uses `~/kit5_clone` and `~/kit5walk_clone`, with private Python environments and calibration files. Guards reject legacy runtime paths. Clone sessions temporarily pause/restore active controllers; they do not install or replace original boot units. The step 4 pad check runs in the foreground.
- BUG-01: include `iw` in setup dependencies; a missing power-save diagnostic warns and continues. Clone discovery reports clock drift without changing the Pi clock.
- BUG-02: interactive carry pad applies the same forward drift compensation as recording (steps 2, 5, 8). Gait settings apply to every carry dataset name.
- BUG-04: recorder output is logged without waiting indefinitely for a viewer process holding stdout open. Cleanup preserves the recorder error, shows the Pi host log and reports boot-pad resume failures.
- Recording and demo screens: `11_carry_eval.sh demo` numbered every trial "TRIAL 01 / 01" (it now also sets the reference screen's `KIT5_VIDEO_*`); `06_record.sh` turns the live viewer off again without a desktop (SSH; `KIT5_DISPLAY_DATA=false` forces it); the carry recording plan and `plan.sh` are English again (same 50 rows).
- After a failed recording session, `06_record.sh` shows only that session's Pi host log and a hint: servo bus stopped answering (power-cycle, battery, `02_kit_check.sh`) or Pi unreachable (network). A rerun into a dataset with `KIT5_CAPTURE_ERROR.json` explains what to do (empty: delete the folder; with saved episodes: check, then remove the marker). README section 14 lists these cases, a hung USB Wi-Fi adapter and the NVIDIA driver/library mismatch.
- Carry gamepad (boot pad test and recording): no manual wrist tilt. In ARM mode the right stick moves the gripper up/down only; its left/right and the Y/A buttons do nothing. The pitch still follows the reach schedule. README section 5 lists the stick roles.
- Gamepad check (`02_boot_pad.sh --walk`, carry): the command prints a 4-step checklist with the terminal line each step produces; every mode entry prints its buttons; START now also works when the arm is away from HOME (it waited, silent, for a first stick motion). README section 4 is shorter: no separate `--status` terminal.
- Wi-Fi link test (`tools/wifi_link_check.py`): `00_find_pi.sh` ends with a 10 s download-and-ping test under camera-like load and prints `[PASS]`, `[WARN]` or `[FAIL]` with numbered steps (replug the adapter, USB 2.0 port, move closer, other adapter) and any driver error logged during the test. `06_record.sh` and `11_carry_eval.sh robot|demo` run a 4 s version first and stop on `[FAIL]` before any episode (`KIT5_SKIP_LINK_CHECK=1` skips it). Found on a PC whose USB adapter passed every earlier step, then lagged and stopped recording.
- Internal evaluation scripts removed (`11_eval_carry_pilot.sh`, `12_eval_carry_v2_shortline.sh`, `13_eval_carry_styleB.sh`, `14_eval_carry_v3A.sh`, `15_eval_carry_v4.sh`, `16_carry_v4_pipeline.sh` and their layout file); the public workflow is `10_carry_pipeline.sh` and `11_carry_eval.sh`.
- `docs/` removed: the README is the single guide. The provenance manifest moved to `tools/reference_manifest.json`. The guide covers the robot Wi-Fi hotspot only.
- README (English and Vietnamese): an "Expected result" note under every command block, and a rule to stop on `[FAIL]`, `Error`, `Traceback` or a hang (section 14).
- `00_rest.sh` (carry) and `00_rest_robot.sh` (arm) ask and report in English again (rest and wake); the reference rebuild had restored the internal Vietnamese prompts.
- Hints: `00_doctor.sh` says TODO is normal before the robot steps; `00_find_pi.sh` checks the hotspot address by default (Wi-Fi only); `03_calibrate.sh` points to `03_home.sh --default`.
- Fix: `03_home.sh --default` failed on a fresh clone with `setup_home.py: error: argument --mode: invalid choice: 'goto'`; the reference rebuild had dropped the fixed-HOME mode. `setup_home.py` keeps it again, and a test runs the `--default` path on a mock arm.
- `03_calibrate.sh` checks the fixed HOME against the measured ranges right after calibration and names each joint that fell short (an under-opened gripper used to surface only later, as a range error in `03_home.sh`).
- Avoid a first-run zsh glob warning when rotating clone host logs; propagate post-session integrity failures rather than hiding them.
- PC readiness now prints PASS/TODO/FAIL and keeps the full JSON on disk. One software/package check: `bash tools/check_release.sh`.

## 1.0.0: first public release

- Task: grasp a block while standing, walk about 60 cm along a line, drop it into a cup; one ACT policy for the whole episode.
- Plugins: gait channels in the client, host and setup contract (stride, turn, drift trim); carry pad flow (START keeps the grip and switches to LEGS, R1 opens); recording plan prompts at READY; host `--write-changed-joints` for rollout.
- `kit5_arm_act/`: PC environment (`00_setup_pc.sh`, conda or uv), configuration template with placeholders, Pi deploy, calibration, measured HOME, host.
- `kit5_walk_act/`: carry recording (`06_record.sh`), `10_carry_pipeline.sh` (build / train / select), `11_carry_eval.sh` (verify / offline / demo / robot), carry guard, `relabel_carry.py`, `mask_gait_state.py`, offline checkpoint comparison, walk boot pad, carry HOME tool.
- `10_carry_pipeline.sh` works on any recording named `spiderpi_carry_<name>` (`KIT5_CARRY_RAW`): all episodes, LeRobot's default 20 % validation split unless `KIT5_VAL_HOLD_OUT` lists episodes. `11_carry_eval.sh` uses the selection written by `10_carry_pipeline.sh select`.
- Tests without hardware for the guard, relabelling, gait, walk pad, write-changed joints, setup contract, plugins and the pipeline scripts; `tools/check_public.py` checks machine paths, IP and MAC addresses, tokens and an optional deny list.
