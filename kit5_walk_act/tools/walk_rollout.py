"""kit5_arm_act/eval/rollout_trial.py for the walk policy: same arguments, plus the 3 gait channels reach the policy.

    walk_rollout.py --out logs/<trial>.json [--trace-dir D] [--stop-when-done] -- <lerobot-rollout args>

LeRobot 0.6.2's rollout (rollout/context.py) keeps only scalar features whose key ends in ".pos" or ".vel" as policy
state and action. The walk dataset (and the trained policy) has 8 channels: 5 joints + gait.vx/vy/wz, so the gait keys
were dropped ("size of tensor a (5) must match ... (8)"). Recording (lerobot-record) keeps every float feature, which
is why the dataset has them. Here the client's feature dicts return the gait keys as a str subclass that passes that
suffix test; the key text, order and values are unchanged, so the policy sees exactly the recorded layout. Nothing in
the plugin, LeRobot or the arm task's eval code is modified.

--zero-gait-state (models trained on tools/mask_gait_state.py data): the gait channels of the observation the
policy sees are set to 0, as in training. The host still runs the legs from the policy's gait actions.

--carry-setup reads the existing setup contract into the carry guard. With --carry-stop-reference,
the guard releases only after the destination tags match that image and the legs have settled.
--carry-te-grasp N (22/11): grasp exactly as the arm task F runs (ACT temporal ensembling 0.01, one action per tick)
until the guard measures HOME with the block held; from then on (walk, stop, release) an N-step action queue that
starts fresh at that moment, because ensembling over ~6.7 s blurs the stop and release events. Needs the policy loaded
with --policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1.
"""
import argparse
import runpy
import sys
import time
from collections import deque
from pathlib import Path

ARM_EVAL = Path(__file__).resolve().parents[2] / 'kit5_arm_act' / 'eval'


class RolloutKey(str):
    """A feature name LeRobot's rollout treats as a policy channel (endswith('.pos'/.vel') -> True)."""

    def endswith(self, suffix, *args):
        if suffix in ('.pos', '.vel') or (isinstance(suffix, tuple) and ('.pos' in suffix or '.vel' in suffix)):
            return True
        return str.endswith(self, suffix, *args)


def patch_client():
    from lerobot_robot_spiderpi.gait import GAIT_KEYS
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient

    import inspect

    def wrap(name):
        prop = inspect.getattr_static(SpiderPiArmClient, name)  # cached_property or property
        getter = getattr(prop, 'func', None) or prop.fget

        def features(self):
            return {(RolloutKey(k) if k in GAIT_KEYS else k): v for k, v in getter(self).items()}
        return property(features)

    for name in ('observation_features', 'action_features'):
        setattr(SpiderPiArmClient, name, wrap(name))


def zero_gait_state():
    from lerobot_robot_spiderpi.gait import GAIT_KEYS
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient

    observe = SpiderPiArmClient.get_observation

    def get_observation(self):
        obs = observe(self)
        for key in GAIT_KEYS:
            if key in obs:
                obs[key] = 0.0
        return obs
    SpiderPiArmClient.get_observation = get_observation


CARRY_ELBOW_MAX = 110.0  # carry HOME H3 elbow 80 (feedback ~73); the F cup pose rule (elbow <= 55) never matched


def carry_done_at_home():
    """Carry policy (20/11): the release happens at the carry HOME, not at the arm task's cup pose. --stop-when-done's task_done
    'at_cup' test becomes shoulder >= 440 (not a floor grasp) and elbow <= CARRY_ELBOW_MAX, so grasp -> hold -> open at
    HOME ends the run 1 s later instead of at the 120 s timeout. The arm task's task_done.py is unchanged."""
    import task_done

    def at_cup(self, state):
        return state['shoulder.pos'] >= self.config.cup_shoulder_min and state['elbow.pos'] <= CARRY_ELBOW_MAX
    task_done.TaskDone.at_cup = at_cup


def install_carry_guard(setup, stop_reference, record, *, grasp_first=False, start_region=None, te_grasp=0,
                        release_fallback_s=None, grasp_latch=False, retain_final_turn=False, final_turn_fine=False,
                        grasp_align=False, grasp_attempts=2, write_deadband=0):
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot_robot_spiderpi.setup_contract import read_manifest
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient

    from carry_guard import CarryGuard, CommandDeadband, DEFAULT_START_REGION, TagStopReference

    contract = read_manifest(setup)["contract"]
    reference = TagStopReference(stop_reference, contract) if stop_reference else None
    guard = CarryGuard(contract, reference, start_region=start_region or DEFAULT_START_REGION,
                       release_fallback_s=release_fallback_s, grasp_latch=grasp_latch,
                       retain_final_turn=retain_final_turn, final_turn_fine=final_turn_fine, grasp_align=grasp_align,
                       max_attempts=grasp_attempts)
    deadband = CommandDeadband(write_deadband) if write_deadband > 0 else None
    send, run = SpiderPiArmClient.send_action, BaseStrategy.run
    active = None

    def send_action(self, action, **extra):
        if active is None or extra:
            return send(self, action, **extra)
        # last_state includes host feedback even when the policy's gait observation is masked.
        action = guard.command(action, self.last_state, self.last_frames.get("arm"), time.monotonic())
        if deadband is not None:
            action = deadband(action)
        result = send(self, action)
        if guard.reset_requested:
            active.policy.inference.reset()
            guard.reset_requested = False
        if guard.finished:
            active.runtime.shutdown_event.set()
        return result

    def guarded_run(self, context):
        nonlocal active
        original_select = None
        if grasp_first and te_grasp:
            raise ValueError("Choose --carry-grasp-first or --carry-te-grasp, not both")
        if te_grasp:
            policy = context.policy.policy
            if policy.config.type != "act" or policy.config.temporal_ensemble_coeff is None:
                raise ValueError("--carry-te-grasp requires ACT with temporal ensembling enabled")
            original_select = policy.select_action
            queue = deque()
            def select_action(batch):
                if guard.before_walk:
                    queue.clear()
                    return original_select(batch)
                if not queue:
                    chunk = policy.predict_action_chunk(batch)
                    queue.extend(chunk[:, i] for i in range(te_grasp))
                return queue.popleft()
            policy.select_action = select_action
        if grasp_first:
            policy = context.policy.policy
            if policy.config.type != "act" or policy.config.temporal_ensemble_coeff is None:
                raise ValueError("Grasp-first requires ACT with temporal ensembling enabled")
            original_select = policy.select_action

            def select_action(batch):
                if guard.before_walk:
                    return policy.predict_action_chunk(batch)[:, 0]
                return original_select(batch)

            policy.select_action = select_action
        active = context
        # Returning to the initial pose would reopen the gripper after an unverified stop.
        context.runtime.cfg.return_to_initial_position = False
        try:
            return run(self, context)
        finally:
            if original_select is not None:
                policy.select_action = original_select
            record["carry_guard"] = guard.report()
            record["carry_guard"]["grasp_first"] = grasp_first
            record["carry_guard"]["te_grasp"] = te_grasp
            record["carry_guard"]["write_deadband"] = deadband.report() if deadband else None
            active = None

    SpiderPiArmClient.send_action = send_action
    BaseStrategy.run = guarded_run


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--carry-setup", type=Path)
    parser.add_argument("--carry-stop-reference", type=Path)
    parser.add_argument("--carry-start-region", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--carry-grasp-first", action="store_true")
    parser.add_argument("--carry-te-grasp", type=int, default=0, metavar="N")
    parser.add_argument("--carry-release-fallback-s", type=float, metavar="S")
    parser.add_argument("--carry-grasp-latch", action="store_true")
    parser.add_argument("--carry-retain-final-turn", action="store_true")
    parser.add_argument("--carry-final-turn-fine", action="store_true",
                        help="make the retained turn one fine 2.5 deg step (25/11); default: the size the policy asked")
    parser.add_argument("--carry-grasp-align", action="store_true")
    parser.add_argument("--carry-grasp-attempts", type=int, default=2, metavar="N")
    parser.add_argument("--carry-write-deadband", type=float, default=0, metavar="PULSES",
                        help="hold each arm command until it moves by PULSES (0: off)")
    carry, rest = parser.parse_known_args()
    if carry.carry_stop_reference and not carry.carry_setup:
        parser.error("--carry-stop-reference requires --carry-setup")
    if carry.carry_grasp_first and not carry.carry_setup:
        parser.error("--carry-grasp-first requires --carry-setup")
    if carry.carry_te_grasp and not carry.carry_setup:
        parser.error("--carry-te-grasp requires --carry-setup")
    if carry.carry_te_grasp < 0:
        parser.error("--carry-te-grasp needs a positive queue length")
    if carry.carry_release_fallback_s is not None and (not carry.carry_setup or carry.carry_stop_reference
                                                       or carry.carry_release_fallback_s <= 0):
        parser.error("--carry-release-fallback-s needs --carry-setup, policy stop mode and a positive time")
    if carry.carry_grasp_latch and not carry.carry_setup:
        parser.error("--carry-grasp-latch requires --carry-setup")
    if carry.carry_grasp_align and not carry.carry_setup:
        parser.error("--carry-grasp-align requires --carry-setup")
    if carry.carry_grasp_attempts < 1:
        parser.error("--carry-grasp-attempts needs at least one attempt")
    if carry.carry_write_deadband and (not carry.carry_setup or carry.carry_write_deadband < 0):
        parser.error("--carry-write-deadband needs --carry-setup and a non-negative pulse count")
    if carry.carry_retain_final_turn and not carry.carry_setup:
        parser.error("--carry-retain-final-turn requires --carry-setup")
    if carry.carry_final_turn_fine and not carry.carry_retain_final_turn:
        parser.error("--carry-final-turn-fine requires --carry-retain-final-turn")
    if carry.carry_start_region and not carry.carry_setup:
        parser.error("--carry-start-region requires --carry-setup")
    sys.argv[1:] = rest
    patch_client()
    if '--zero-gait-state' in sys.argv:
        sys.argv.remove('--zero-gait-state')
        zero_gait_state()
    sys.path.insert(0, str(ARM_EVAL))  # rollout_trial imports trial_trace / task_done / start_pose from there
    if carry.carry_setup:
        import rollout_trial

        install_carry_guard(carry.carry_setup, carry.carry_stop_reference, rollout_trial.RECORD,
                            grasp_first=carry.carry_grasp_first, start_region=carry.carry_start_region,
                            te_grasp=carry.carry_te_grasp, release_fallback_s=carry.carry_release_fallback_s,
                            grasp_latch=carry.carry_grasp_latch, retain_final_turn=carry.carry_retain_final_turn,
                            final_turn_fine=carry.carry_final_turn_fine,
                            grasp_align=carry.carry_grasp_align, grasp_attempts=carry.carry_grasp_attempts,
                            write_deadband=carry.carry_write_deadband)
        if "--stop-when-done" in sys.argv:
            sys.argv.remove("--stop-when-done")
        sys.argv[0] = str(ARM_EVAL / "rollout_trial.py")
        rollout_trial.main()
        return
    if any('carry' in arg for arg in sys.argv):
        carry_done_at_home()
    sys.argv = [str(ARM_EVAL / 'rollout_trial.py'), *sys.argv[1:]]
    runpy.run_path(str(ARM_EVAL / 'rollout_trial.py'), run_name='__main__')


if __name__ == '__main__':
    main()
