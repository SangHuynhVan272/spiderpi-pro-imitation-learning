"""Read the Pi USB pad without opening the servo bus or camera. Ctrl+C to finish."""
import argparse
import json
import time
from pathlib import Path

from .gamepad import PiGamepad, button_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", help="optional JSON lines evidence file")
    args = parser.parse_args()
    pad, output = PiGamepad(args.index), None
    try:
        pad.start()
        state = pad.snapshot()
        print(f"Pad: {state['name']} | axes={len(state['axes'])} buttons={len(state['buttons'])}")
        print("Auto map (verify by pressing each physical button):", button_profile(state["name"]))
        if args.output:
            path = Path(args.output).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            output = path.open("a")
        while True:
            state = pad.snapshot()
            if not state["connected"]:
                raise ConnectionError(pad.error)
            print("\r" + " ".join(f"a{i}={v:+.2f}" for i, v in enumerate(state["axes"]))
                  + " | buttons=" + str([i for i, down in enumerate(state["buttons"]) if down]) + "     ",
                  end="", flush=True)
            if output:
                output.write(json.dumps(state) + "\n")
                output.flush()
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nProbe finished; no servo/camera commands were sent.")
    finally:
        pad.close()
        if output:
            output.close()


if __name__ == "__main__":
    main()
