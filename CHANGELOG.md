# Changelog

## 1.0.0: first public release

- Task: grasp a block while standing, walk about 60 cm along a line, drop it into a cup; one ACT policy for the whole episode. The reference model scored 10/10 robot trials on the course robot (26/11/2026).
- Plugins: gait channels in the client, host and setup contract (stride, turn, drift trim); carry pad flow (START keeps the grip and switches to LEGS, R1 opens); recording plan prompts at READY; host `--write-changed-joints` for rollout.
- `kit5_arm_act/`: PC environment (`00_setup_pc.sh`, conda or uv), configuration template with placeholders, Pi deploy, calibration, measured HOME, host.
- `kit5_walk_act/`: carry recording (`06_record.sh`), `10_carry_pipeline.sh` (build / train / select), `11_carry_eval.sh` (verify / offline / demo / robot), carry guard, `relabel_carry.py`, `mask_gait_state.py`, offline checkpoint comparison, walk boot pad, carry HOME tool.
- `10_carry_pipeline.sh` works on any recording named `spiderpi_carry_<name>` (`KIT5_CARRY_RAW`): all episodes, LeRobot's default 20 % validation split unless `KIT5_VAL_HOLD_OUT` lists episodes. `11_carry_eval.sh` uses the selection written by `10_carry_pipeline.sh select`.
- Guide: `docs/CARRY_GUIDE.md` (English) and `docs/CARRY_GUIDE.vi.md` (Vietnamese).
- Tests without hardware for the guard, relabelling, gait, walk pad, write-changed joints, setup contract, plugins and the pipeline scripts; `tools/check_public.py` checks machine paths, IP and MAC addresses, tokens, internal version names and an optional deny list.
