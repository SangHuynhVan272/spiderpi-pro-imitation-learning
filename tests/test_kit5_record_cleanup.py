"""Recorder cleanup regression without real hardware."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_failed_recorder_does_not_wait_for_viewer_stdout_before_cleanup(tmp_path):
    source = (ROOT / 'kit5_walk_act/scripts/_common.sh').read_text()
    helper = source[source.index('logged() {'):]
    program = tmp_path / 'recorder.py'
    child_pid = tmp_path / 'viewer.pid'
    program.write_text(
        'import subprocess,sys\n'
        'from pathlib import Path\n'
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\n"
        f'Path({str(child_pid)!r}).write_text(str(p.pid))\n'
        "print('recorder failed',flush=True)\n"
        'raise SystemExit(7)\n')
    script = tmp_path / 'run.sh'
    script.write_text('set -euo pipefail\nKIT_DIR="$1"\nmkdir -p "$KIT_DIR/logs"\n'
                      'stamp() { echo regression; }\n' + helper + '\n'
                      'trap \'echo cleanup-done\' EXIT\n'
                      'logged record "$2" "$3"\n')
    started = time.monotonic()
    try:
        result = subprocess.run(['bash', str(script), str(tmp_path), sys.executable, str(program)],
                                text=True, capture_output=True, timeout=5)
        assert time.monotonic() - started < 5
        assert result.returncode == 7
        assert 'cleanup-done' in result.stdout
        assert 'recorder failed' in (tmp_path / 'logs/regression_record.log').read_text()
    finally:
        if child_pid.exists():
            import os
            import signal
            try: os.kill(int(child_pid.read_text()), signal.SIGTERM)
            except ProcessLookupError: pass


def test_recording_reports_original_failure_and_failed_pad_resume(tmp_path):
    source = (ROOT / 'kit5_walk_act/scripts/06_record.sh').read_text()
    helper = source[source.index('cleanup_recording() {'):source.index('trap cleanup_recording EXIT')]
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    logs = tmp_path / 'logs'
    logs.mkdir()
    mark = logs / '.record_session_start'
    mark.write_text('')
    os.utime(mark, (time.time() - 60, time.time() - 60))  # the session started before its host log was copied
    (logs / 'sample_host.log').write_text('ConnectionError: Position feedback incomplete for 10 scans; stopping\n')
    (scripts / '04_start_host.sh').write_text('exit 1\n')
    script = tmp_path / 'failure.sh'
    script.write_text('set -euo pipefail\nKIT_DIR="$1"\nSESSION_MARK="$KIT_DIR/logs/.record_session_start"\n' + helper
                      + '\ntrap cleanup_recording EXIT\nexit 7\n')
    result = subprocess.run(['bash', str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 7
    assert '[FAIL] Recording exited with code 7' in result.stderr
    assert 'boot-pad resume failed' in result.stderr
    assert 'Position feedback incomplete' in result.stderr
    assert 'arm servos stopped answering' in result.stderr


def test_failed_recording_never_shows_an_older_session_log(tmp_path):
    # 04/12/2026: the Pi was unreachable, nothing was copied, and the newest log was from the previous session.
    source = (ROOT / 'kit5_walk_act/scripts/06_record.sh').read_text()
    helper = source[source.index('cleanup_recording() {'):source.index('trap cleanup_recording EXIT')]
    (tmp_path / 'scripts').mkdir()
    logs = tmp_path / 'logs'
    logs.mkdir()
    old = logs / 'previous_host.log'
    old.write_text('INFO Interrupted (previous session)\n')
    os.utime(old, (time.time() - 60, time.time() - 60))
    (logs / '.record_session_start').write_text('')
    (tmp_path / 'scripts/04_start_host.sh').write_text('exit 1\n')
    script = tmp_path / 'failure.sh'
    script.write_text('set -euo pipefail\nKIT_DIR="$1"\nSESSION_MARK="$KIT_DIR/logs/.record_session_start"\n' + helper
                      + '\ntrap cleanup_recording EXIT\nexit 1\n')
    result = subprocess.run(['bash', str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert 'previous session' not in result.stderr
    assert 'The Pi could not be reached' in result.stderr
    assert not (logs / '.record_session_start').exists()


def test_first_start_rotation_is_quiet_and_keeps_twenty_archives_in_clone_only(tmp_path):
    import os
    import shlex
    source = (ROOT / 'kit5_walk_act/scripts/_common.sh').read_text()
    helper = source[source.index('rotate_host_logs() {'):source.index('# Run a command and keep a copy', source.index('rotate_host_logs() {'))]
    folder = tmp_path / 'kit5walk_clone'
    folder.mkdir()
    original = tmp_path / 'kit5walk'
    original.mkdir()
    (original / 'host.log').write_text('original log must stay unchanged')
    script = tmp_path / 'rotate.sh'
    script.write_text('set -euo pipefail\nPI_HOST=ignored\nPI_DIR=kit5walk_clone\n'
                      'ssh() { bash -c "$2"; }\n' + helper + '\nrotate_host_logs\n')
    env = dict(os.environ, HOME=str(tmp_path))
    first = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True)
    assert first.returncode == 0 and first.stderr == ''
    for n in range(25):
        (folder / f'host.log.20000101_{n:06d}').write_text(str(n))
    (folder / 'host.log').write_text('latest log')
    second = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True)
    assert second.returncode == 0 and second.stderr == ''
    assert len(list(folder.glob('host.log.*'))) == 20
    assert (original / 'host.log').read_text() == 'original log must stay unchanged'
    assert not (folder / 'host.log.20000101_000000').exists()
