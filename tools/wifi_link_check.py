#!/usr/bin/env python3
"""Measure the PC <-> robot Wi-Fi link the way recording loads it (README section 2.4).

Downloads random data from the Pi over SSH for a few seconds (the camera stream needs about 20 Mbit/s) while pinging
the Pi, reads the adapter (driver, USB port, signal) and any driver errors logged during the test, then prints
[PASS], [WARN] or [FAIL] with what to do. Exit code 1 on [FAIL], 2 when the Pi cannot be reached, else 0.

Usage: python3 tools/wifi_link_check.py pi@192.168.149.1 [--seconds 8] [--quick]
  --quick  one line on [PASS] (used before 06_record.sh and 11_carry_eval.sh robot/demo)
"""
import argparse
import re
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path

CAMERA_MBIT = 20          # 640x480 JPEG at 30 fps
FAIL_MBIT, WARN_MBIT = 20, 30
FAIL_LOSS, WARN_LOSS = 10, 2          # % of pings lost during the download
FAIL_RTT_MS, WARN_RTT_MS = 1000, 300  # worst ping during the download (recording stops after ~3 s without an answer)
WEAK_SIGNAL_DBM = -67
DRIVER_TROUBLE = re.compile(r'fail|error|timed? ?out|stuck|reset', re.I)
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5']


def adapter(ip):
    """Interface, driver, bus/USB speed, signal and band of the adapter that carries traffic to ip."""
    info = {'dev': None}
    route = subprocess.run(['ip', 'route', 'get', ip], capture_output=True, text=True).stdout
    match = re.search(r' dev (\S+)', route)
    if not match:
        return info
    dev = info['dev'] = match.group(1)
    net = Path('/sys/class/net', dev)
    info['wireless'] = (net/'wireless').is_dir()
    device = (net/'device').resolve() if (net/'device').exists() else None
    if device is not None:
        info['driver'] = (device/'driver').resolve().name if (device/'driver').exists() else None
        info['usb'] = '/usb' in str(device)
        speed = device.parent/'speed'
        if info['usb'] and speed.is_file():
            info['usb_speed'] = int(speed.read_text().strip() or 0)  # Mbit/s: 480 = USB 2.0, 5000+ = USB 3
    for iw in ('iw', '/usr/sbin/iw'):
        try:
            link = subprocess.run([iw, 'dev', dev, 'link'], capture_output=True, text=True, timeout=3).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        if m := re.search(r'signal:\s*(-?\d+)', link):
            info['signal'] = int(m.group(1))
        if m := re.search(r'freq:\s*(\d+)', link):
            info['freq'] = int(float(m.group(1)))
        if m := re.search(r'tx bitrate:\s*([\d.]+)', link):
            info['tx_rate'] = float(m.group(1))
        break
    return info


def download(host, seconds):
    """Mbit/s from the Pi over SSH during `seconds` (first byte to stop); None if SSH failed."""
    proc = subprocess.Popen([*SSH, host, 'head -c 400000000 /dev/urandom'], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    got, start = 0, None
    timer = threading.Timer(seconds + 6, proc.kill)  # SSH setup + test; a hung link is cut here
    timer.start()
    try:
        while True:
            chunk = proc.stdout.read1(1 << 16)
            if not chunk:
                break
            if start is None:
                start = time.monotonic()
            got += len(chunk)
            if time.monotonic() - start >= seconds:
                break
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
    if start is None:
        return None
    return got * 8 / 1e6 / max(time.monotonic() - start, 1e-3)


def ping_while(ip, work):
    """Run work() while pinging ip every 0.2 s; return (work result, sent, lost %, median ms, worst ms)."""
    proc = subprocess.Popen(['ping', '-n', '-i', '0.2', '-W', '2', ip], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    try:
        result = work()
    finally:
        time.sleep(0.4)
        proc.send_signal(signal.SIGINT)
        out = proc.communicate(timeout=5)[0]
    times = [float(t) for t in re.findall(r'time=([\d.]+) ms', out)]
    m = re.search(r'(\d+) packets transmitted, (\d+) (?:packets )?received', out)
    sent, received = (int(m.group(1)), int(m.group(2))) if m else (len(times), len(times))
    lost = 100.0 * (sent - received) / sent if sent else 100.0
    return result, sent, lost, (statistics.median(times) if times else None), (max(times) if times else None)


def driver_errors(driver, dev, since):
    """Kernel lines from this adapter's driver logged since the test began (empty if the log is not readable)."""
    if not driver:
        return []
    try:
        log = subprocess.run(['journalctl', '-k', '-o', 'cat', '--no-pager', '--since', f'@{int(since)}'],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in log.splitlines()
            if (line.startswith(driver) or dev in line) and DRIVER_TROUBLE.search(line)]


def verdict(mbit, lost, worst_ms, errors):
    """'PASS', 'WARN' or 'FAIL' and the reasons."""
    fail, warn = [], []
    if mbit is None or mbit < FAIL_MBIT:
        fail.append(f'download below {FAIL_MBIT} Mbit/s (the camera needs about {CAMERA_MBIT})')
    elif mbit < WARN_MBIT:
        warn.append(f'download below {WARN_MBIT} Mbit/s: little margin above the camera stream')
    if lost >= FAIL_LOSS:
        fail.append(f'{lost:.0f}% of pings lost')
    elif lost >= WARN_LOSS:
        warn.append(f'{lost:.0f}% of pings lost')
    if worst_ms is not None and worst_ms >= FAIL_RTT_MS:
        fail.append(f'pings delayed up to {worst_ms:.0f} ms')
    elif worst_ms is not None and worst_ms >= WARN_RTT_MS:
        warn.append(f'pings delayed up to {worst_ms:.0f} ms')
    if errors:
        fail.append('the Wi-Fi adapter driver reported errors')
    return ('FAIL' if fail else 'WARN' if warn else 'PASS'), fail + warn


def advice(info, errors):
    """What to do, most likely fix first."""
    tips = []
    if errors:
        tips.append('Unplug the Wi-Fi adapter, wait 5 s, plug it back in, then reconnect: nmcli con up HW-54001210')
    if info.get('usb') and info.get('usb_speed', 0) >= 5000 and info.get('freq', 0) < 3000:
        tips.append('The adapter is in a USB 3 port, whose noise disturbs 2.4 GHz Wi-Fi: move it to a USB 2.0 port '
                    'or put it on a short USB extension cable away from the PC')
    elif info.get('usb'):
        tips.append('Plug the adapter straight into another USB port on the PC (no hub)')
    if info.get('signal') is not None and info['signal'] < WEAK_SIGNAL_DBM:
        tips.append(f"Signal {info['signal']} dBm is weak: bring the PC within about 2 m of the robot, nothing between")
    else:
        tips.append('Bring the PC closer to the robot (within about 2 m), with nothing between them')
    tips.append('Run the check again: bash kit5_arm_act/scripts/00_find_pi.sh. If it keeps failing, use a PC with '
                'built-in Wi-Fi or another adapter (README section 14)')
    return tips


def describe(info):
    if not info.get('dev'):
        return 'no route to the Pi'
    parts = [info['dev']]
    if info.get('driver'):
        parts.append(f"driver {info['driver']}")
    if info.get('usb'):
        speed = info.get('usb_speed')
        parts.append('USB 2.0 port' if speed == 480 else f'USB 3 port ({speed}M)' if speed else 'USB')
    elif info.get('wireless'):
        parts.append('built-in')
    if info.get('freq'):
        parts.append(f"{info['freq'] / 1000:.1f} GHz")
    if info.get('signal') is not None:
        parts.append(f"signal {info['signal']} dBm")
    return ', '.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('host', help='user@address of the Pi, e.g. pi@192.168.149.1')
    parser.add_argument('--seconds', type=float, default=8.0)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    ip = args.host.split('@')[-1]
    info = adapter(ip)
    began = time.time()
    mbit, sent, lost, median, worst = ping_while(ip, lambda: download(args.host, args.seconds))
    errors = driver_errors(info.get('driver'), info.get('dev') or '-', began - 2)
    if mbit is None and sent and lost >= 100:
        print(f'[FAIL] Wi-Fi link: no answer from the Pi at {ip}. Check that the PC is on HW-54001210 '
              'and the robot is on, then run 00_find_pi.sh.')
        return 2
    state, reasons = verdict(mbit, lost, worst, errors)
    rate = f'{mbit:.0f} Mbit/s' if mbit is not None else 'no data'
    pings = f'{lost:.0f}% lost' + (f', median {median:.0f} ms, worst {worst:.0f} ms' if worst is not None else '')
    if args.quick and state == 'PASS':
        print(f'[PASS] Wi-Fi link: {rate} (camera needs about {CAMERA_MBIT}), pings {pings}.')
        return 0
    print(f'Adapter: {describe(info)}')
    print(f'Download from the Pi for {args.seconds:.0f} s: {rate} (camera needs about {CAMERA_MBIT})')
    print(f'Pings during the download: {sent} sent, {pings}')
    for line in errors[:3]:
        print(f'Driver: {line}')
    if state == 'PASS':
        print('[PASS] Wi-Fi link is fast and steady enough for recording.')
        return 0
    if state == 'WARN':
        print(f"[WARN] Wi-Fi link is marginal ({'; '.join(reasons)}): control may lag. Recording can go on; if it "
              "lags or stops with 'No action acknowledgement', try:")
    else:
        print(f"[FAIL] Wi-Fi link too weak for recording ({'; '.join(reasons)}): control would lag, then stop with "
              "'No action acknowledgement'. Fix it first:")
    for number, tip in enumerate(advice(info, errors), 1):
        print(f'  {number}. {tip}')
    return 1 if state == 'FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
