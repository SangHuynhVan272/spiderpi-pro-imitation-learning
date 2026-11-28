"""Gamepad buttons that end or redo a `lerobot-record` episode, so the operator never has to reach for the keyboard.

`lerobot-record` keeps its episode controls in an `events` dict filled by the keyboard listener (right arrow =
end the episode or the reset early, left arrow = re-record). `python -m lerobot_teleoperator_spiderpi.record`
hands that dict to this module; the gamepad teleop then sets the same flags. Without the wrapper (plain
`lerobot-record`, `lerobot-teleoperate`) SELECT/X are inactive and the keyboard works as usual.
"""
_events: dict | None = None
_phase: str = 'unknown'
_managed: bool = False


def attach(events: dict | None, *, managed=False) -> None:
    global _events, _phase, _managed
    _events = events
    _phase = 'unknown'
    _managed = managed


def managed() -> bool:
    return _managed


def capturing() -> bool:
    return _managed and _phase in ('recording','review')


def set_phase(phase: str) -> None:
    global _phase
    _phase = phase


def attached() -> bool:
    return _events is not None


def end_phase() -> bool:
    """Same as the right arrow key: end the current episode (it is saved) or end the reset period."""
    if _events is None:
        return False
    if _managed:
        if _phase not in ('ready', 'recording', 'review'):
            return False
        _events['decision'] = 'start' if _phase == 'ready' else 'save'
    _events["exit_early"] = True
    return True


def redo_episode() -> bool:
    """Same as the left arrow key: drop the current episode and record it again after the reset."""
    if _events is None or _phase == 'initial_reset':
        return False
    if _managed:
        if _phase not in ('recording', 'review'):
            return False
        _events['decision'] = 'discard'
    _events["rerecord_episode"] = True
    _events["exit_early"] = True
    return True


def stop_session() -> None:
    """Stop recording and mark the unfinished episode for rejection."""
    if _events is not None:
        _events.update(stop_recording=True, exit_early=True, rerecord_episode=True)
