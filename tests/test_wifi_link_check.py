"""Wi-Fi link test before recording/evaluation (README 2.4): verdict, advice and where the scripts run it."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('wifi_link_check', ROOT/'tools/wifi_link_check.py')
link = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link)

USB3_24 = {'dev': 'wlx0', 'wireless': True, 'driver': 'rtw_8822bu', 'usb': True, 'usb_speed': 5000,
           'freq': 2462, 'signal': -48}


def test_verdict_thresholds():
    assert link.verdict(45, 0, 40, [])[0] == 'PASS'
    assert link.verdict(25, 0, 40, [])[0] == 'WARN'
    assert link.verdict(45, 3, 40, [])[0] == 'WARN'
    assert link.verdict(45, 0, 400, [])[0] == 'WARN'
    assert link.verdict(15, 0, 40, [])[0] == 'FAIL'
    assert link.verdict(None, 0, 40, [])[0] == 'FAIL'
    assert link.verdict(45, 12, 40, [])[0] == 'FAIL'
    assert link.verdict(45, 0, 1500, [])[0] == 'FAIL'
    state, reasons = link.verdict(45, 0, 40, ['rtw_8822bu 2-1:1.0: failed to get tx report from firmware'])
    assert state == 'FAIL' and 'driver reported errors' in reasons[0]


def test_advice_names_replug_and_usb_port():
    tips = link.advice(USB3_24, ['rtw_8822bu: failed to get tx report from firmware'])
    assert tips[0].startswith('Unplug the Wi-Fi adapter') and 'nmcli con up HW-54001210' in tips[0]
    assert 'USB 3 port' in tips[1] and 'USB 2.0 port' in tips[1]
    assert tips[-1].startswith('Run the check again: bash kit5_arm_act/scripts/00_find_pi.sh')
    usb2 = link.advice({**USB3_24, 'usb_speed': 480, 'signal': -75}, [])
    assert 'another USB port' in usb2[0] and 'weak' in usb2[1]
    assert not any('USB' in tip for tip in link.advice({'dev': 'wlp2s0', 'wireless': True, 'usb': False}, [])[:-1])


def run_main(monkeypatch, capsys, info, mbit, ping, errors, quick=False):
    monkeypatch.setattr(link, 'adapter', lambda ip: info)
    monkeypatch.setattr(link, 'ping_while', lambda ip, work: (mbit, *ping))
    monkeypatch.setattr(link, 'driver_errors', lambda driver, dev, since: errors)
    monkeypatch.setattr(sys, 'argv', ['wifi_link_check.py', 'pi@192.168.149.1', *(['--quick'] if quick else [])])
    code = link.main()
    return code, capsys.readouterr().out


def test_quick_pass_is_one_line(monkeypatch, capsys):
    code, out = run_main(monkeypatch, capsys, USB3_24, 42.0, (20, 0.0, 9.0, 35.0), [], quick=True)
    assert code == 0 and out.count('\n') == 1 and out.startswith('[PASS] Wi-Fi link: 42 Mbit/s')


def test_fail_prints_measurements_driver_line_and_steps(monkeypatch, capsys):
    error = 'rtw_8822bu 2-1:1.0: failed to get tx report from firmware'
    code, out = run_main(monkeypatch, capsys, USB3_24, 6.0, (40, 25.0, 300.0, 2100.0), [error], quick=True)
    assert code == 1
    assert 'Adapter: wlx0, driver rtw_8822bu, USB 3 port (5000M), 2.5 GHz, signal -48 dBm' in out
    assert 'Download from the Pi for 8 s: 6 Mbit/s (camera needs about 20)' in out
    assert 'Pings during the download: 40 sent, 25% lost, median 300 ms, worst 2100 ms' in out
    assert f'Driver: {error}' in out
    assert '[FAIL] Wi-Fi link too weak for recording' in out and "'No action acknowledgement'" in out
    assert '  1. Unplug the Wi-Fi adapter' in out and '  2. The adapter is in a USB 3 port' in out


def test_warn_does_not_stop(monkeypatch, capsys):
    code, out = run_main(monkeypatch, capsys, USB3_24, 26.0, (40, 0.0, 12.0, 80.0), [])
    assert code == 0 and '[WARN] Wi-Fi link is marginal' in out


def test_unreachable_pi(monkeypatch, capsys):
    code, out = run_main(monkeypatch, capsys, {'dev': None}, None, (10, 100.0, None, None), [])
    assert code == 2 and 'no answer from the Pi at 192.168.149.1' in out


def test_scripts_run_the_check_before_the_camera_stream():
    find_pi = (ROOT/'kit5_arm_act/scripts/00_find_pi.sh').read_text().rstrip().splitlines()
    assert find_pi[-1] == 'python3 "$REPO_DIR/tools/wifi_link_check.py" "$PI_USER@$IP"'
    common = (ROOT/'kit5_walk_act/scripts/_common.sh').read_text()
    assert 'check_link()' in common and 'KIT5_SKIP_LINK_CHECK' in common and '--quick' in common
    record = (ROOT/'kit5_walk_act/scripts/06_record.sh').read_text()
    assert record.index('\ncheck_link') < record.index('\nensure_host')
    evaluate = (ROOT/'kit5_walk_act/scripts/11_carry_eval.sh').read_text()
    assert '[[ "$mode" == demo && "$dry" == 1 ]] || check_link' in evaluate
