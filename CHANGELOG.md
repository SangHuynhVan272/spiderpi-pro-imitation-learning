# Changelog

## Unreleased: reference export and isolated deployment

- Rebuilt the clone from the original reference snapshot; source hashes and reviewed adaptations are recorded in `docs/reference_manifest.json`. The original PC project is kept unchanged.
- Pi deployment uses `~/kit5_clone` and `~/kit5walk_clone`, with private Python environments and calibration files. Guards reject legacy runtime paths. Clone sessions temporarily pause/restore active controllers; they do not install or replace original boot units. The step 4 pad check runs in the foreground.
- BUG-01: include `iw` in setup dependencies; a missing power-save diagnostic warns and continues. Clone discovery reports clock drift without changing the Pi clock.
- BUG-02: interactive carry pad applies the same forward drift compensation as recording (steps 2, 5, 8). Gait settings apply to every carry dataset name.
- BUG-04: recorder output is logged without waiting indefinitely for a viewer process holding stdout open. Cleanup preserves the recorder error, shows the Pi host log and reports boot-pad resume failures.
- Fresh-clone run 04/12/2026, recording and demo screens: `11_carry_eval.sh demo` numbered every trial "TRIAL 01 / 01" (it now also sets the reference screen's `KIT5_VIDEO_*`); `06_record.sh` turns the live viewer off again without a desktop (SSH; `KIT5_DISPLAY_DATA=false` forces it); the carry recording plan and `plan.sh` are English again (same 50 rows).
- After a failed recording session, `06_record.sh` shows only that session's Pi host log and a hint: servo bus stopped answering (power-cycle, battery, `02_kit_check.sh`) or Pi unreachable (network). A rerun into a dataset with `KIT5_CAPTURE_ERROR.json` explains what to do (empty: delete the folder; with saved episodes: check, then remove the marker). README section 14 lists these cases, a hung USB Wi-Fi adapter and the NVIDIA driver/library mismatch.
- README (English and Vietnamese): an "Expected result" note under every command block, taken from the 04/12/2026 fresh-clone run, and a rule to stop on `[FAIL]`, `Error`, `Traceback` or a hang (section 14).
- `00_rest.sh` (carry) and `00_rest_robot.sh` (arm) ask and report in English again (rest and wake); the reference rebuild had restored the internal Vietnamese prompts.
- Hints: `00_doctor.sh` says TODO is normal before the robot steps; `00_find_pi.sh IP` no longer asks for a cable; `03_calibrate.sh` points to `03_home.sh --default`.
- Fix: `03_home.sh --default` failed on a fresh clone with `setup_home.py: error: argument --mode: invalid choice: 'goto'`; the reference rebuild had dropped the fixed-HOME mode. `setup_home.py` keeps it again, and a test runs the `--default` path on a mock arm.
- `03_calibrate.sh` checks the fixed HOME against the measured ranges right after calibration and names each joint that fell short (found on a fresh clone: gripper MIN 114 > HOME 111, which surfaced only as a range error in `03_home.sh`).
- Avoid a first-run zsh glob warning when rotating clone host logs; propagate post-session integrity failures rather than hiding them.
- PC readiness now prints PASS/TODO/FAIL and keeps the full JSON on disk. One software/package check: `bash tools/check_release.sh`.
- Corrected reference data description: 50 raw recordings, 39 retained, 34 train / 5 validation. New recordings use their own reviewed keep/split lists. Original pipeline and 50-row plan are included; data and weights are not bundled.
- Validation: 378 tests passed on a clean source export without local config/data; the final software suite passes 379 tests after the logging regression was added. The isolated clone recorded 5 consecutive LAN episodes (2,123 frames), passed full data/video validation and restored the original boot pad. The same setup also recorded 5 Wi-Fi episodes (1,973 frames) without dropout and passed data/video validation. Wi-Fi had more slow-loop warnings. Earlier servo-feedback loss is not declared eliminated by these short trials.

## 1.0.0: first public release

- Task: grasp a block while standing, walk about 60 cm along a line, drop it into a cup; one ACT policy for the whole episode. The reference model scored 10/10 robot trials on the course robot (26/11/2026).
- Plugins: gait channels in the client, host and setup contract (stride, turn, drift trim); carry pad flow (START keeps the grip and switches to LEGS, R1 opens); recording plan prompts at READY; host `--write-changed-joints` for rollout.
- `kit5_arm_act/`: PC environment (`00_setup_pc.sh`, conda or uv), configuration template with placeholders, Pi deploy, calibration, measured HOME, host.
- `kit5_walk_act/`: carry recording (`06_record.sh`), `10_carry_pipeline.sh` (build / train / select), `11_carry_eval.sh` (verify / offline / demo / robot), carry guard, `relabel_carry.py`, `mask_gait_state.py`, offline checkpoint comparison, walk boot pad, carry HOME tool.
- `10_carry_pipeline.sh` works on any recording named `spiderpi_carry_<name>` (`KIT5_CARRY_RAW`): all episodes, LeRobot's default 20 % validation split unless `KIT5_VAL_HOLD_OUT` lists episodes. `11_carry_eval.sh` uses the selection written by `10_carry_pipeline.sh select`.
- Guide: `docs/CARRY_GUIDE.md` (English) and `docs/CARRY_GUIDE.vi.md` (Vietnamese).
- Tests without hardware for the guard, relabelling, gait, walk pad, write-changed joints, setup contract, plugins and the pipeline scripts; `tools/check_public.py` checks machine paths, IP and MAC addresses, tokens and an optional deny list.
