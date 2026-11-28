"""KIT5 recorder CLI. Explicit READY/RECORDING/SAVING/SAVED/HOMING in record_session.

SELECT starts or saves; X discards/retries. Uses the same LeRobot dataset and control-loop APIs.
"""

from lerobot.scripts import lerobot_record

from . import episode_events

_record_loop = lerobot_record.record_loop


def _record_loop_with_sent_targets(**kwargs):
    """LeRobot 0.6.2 ignores send_action's result when building frames; record the acknowledged targets.

    The patch is scoped to one loop and restored even on B/disconnect. Core LeRobot files are untouched.
    """
    progress = kwargs.pop('progress', None)
    if kwargs.get("dataset") is None:
        return _record_loop(**kwargs)
    robot = kwargs["robot"]
    original_send, original_build = robot.send_action, lerobot_record.build_dataset_frame
    original_add = getattr(kwargs['dataset'], 'add_frame', None)
    sent = {}

    events = kwargs.get("events")

    def send_and_track(action):
        result = original_send(action)
        sent.clear()
        sent.update(result)
        # KIT5 host COOLING (a servo reached the rest temperature): end the loop now; the session discards it.
        if events is not None and getattr(robot, "host_state", "ok") != "ok" and events.get("decision") != "cooling":
            events.update(decision="cooling", exit_early=True)
        return result

    def build_actual_frame(features, values, prefix):
        if prefix == "action":
            if not sent:
                raise RuntimeError("No acknowledged targets for this dataset frame")
            values = dict(sent)
        return original_build(features, values, prefix=prefix)

    def add_frame(frame):
        original_add(frame)
        if progress: progress()

    robot.send_action = send_and_track
    lerobot_record.build_dataset_frame = build_actual_frame
    if original_add: kwargs['dataset'].add_frame = add_frame
    try:
        return _record_loop(**kwargs)
    except BaseException:
        # A pad/host failure must never turn the unfinished episode into training data.
        if hasattr(kwargs["dataset"], "clear_episode_buffer"):
            kwargs["dataset"].clear_episode_buffer()
        raise
    finally:
        robot.send_action, lerobot_record.build_dataset_frame = original_send, original_build
        if original_add: kwargs['dataset'].add_frame = original_add


def main():
    from .record_session import main as session_main
    session_main()


if __name__ == "__main__":
    main()
