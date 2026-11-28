#!/usr/bin/env python3
"""Read-only arm-camera viewer + frame log on the Pi, while the KIT5 boot pad drives the legs.

Never opens the servo UART (the boot pad keeps the bus). Serves MJPEG at http://<pi>:8091/ and saves every
`--every`-th frame as JPEG with a CSV row (time, file, pad axes/buttons/hat) in ~/kit5walk/frames/<stamp>/,
so the walk can be reviewed frame by frame afterwards. Ctrl+C stops.
  ~/kit5/.venv/bin/python ~/kit5walk/cam_stream.py [--port 8091] [--every 3] [--camera 0]
"""
import argparse
import csv
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'lerobot_robot_spiderpi' if (HERE / 'lerobot_robot_spiderpi' / 'lerobot_robot_spiderpi').is_dir() else HERE))  # deployed: plugin project folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", default="0")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--every", type=int, default=3, help="save every Nth camera frame (30 fps camera: 3 -> 10 fps)")
    p.add_argument("--out", default=str(HERE / "frames"))
    p.add_argument("--no-pad", action="store_true", help="do not log the pad state")
    args = p.parse_args()

    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    pad = None
    if not args.no_pad:
        try:
            from lerobot_robot_spiderpi.gamepad import PiGamepad
            pad = PiGamepad(0)
            pad.start()
        except Exception as error:  # the viewer still works without the pad log
            print("Pad state not logged:", error, flush=True)
            pad = None

    cam = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    latest = {"jpg": None}
    log = (out / "frames.csv").open("w", newline="")
    writer = csv.writer(log)
    writer.writerow(["t", "file", "axes", "buttons_down", "hat"])
    start = time.time()
    print(f"Saving frames to {out}", flush=True)

    def grab():
        n = saved = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            n += 1
            t = time.time() - start
            shown = bgr.copy()
            cv2.putText(shown, f"t={t:6.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            latest["jpg"] = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            if n % args.every == 0:
                name = f"{saved:05d}.jpg"
                cv2.imwrite(str(out / name), bgr)
                state = pad.snapshot() if pad else {}
                down = [i for i, v in enumerate(state.get("buttons", [])) if v]
                writer.writerow([f"{t:.3f}", name, [round(a, 2) for a in state.get("axes", [])], down,
                                 state.get("hats")])
                saved += 1
                if saved % 50 == 0:
                    log.flush()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b'<html><body style="margin:0;background:#111">'
                                 b'<img src="/stream" style="width:100%"></body></html>')
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    jpg = latest["jpg"]
                    if jpg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass

    threading.Thread(target=grab, daemon=True).start()
    print(f"Open http://<pi-ip>:{args.port}/ in a browser. Ctrl+C stops.", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        cap.release()
        if pad:
            pad.close()
        print(f"Frames saved in {out}", flush=True)


if __name__ == "__main__":
    main()
