"""Print gamepad axes/buttons so you can set --teleop.axes / buttons. Ctrl+C to stop."""
import time

import pygame


def main():
    pygame.init()
    pygame.joystick.init()
    if not pygame.joystick.get_count():
        raise SystemExit("No gamepad found")
    pad = pygame.joystick.Joystick(0)
    pad.init()
    print(pad.get_name())
    while True:
        pygame.event.pump()
        axes = " ".join(f"a{i}={pad.get_axis(i):+.2f}" for i in range(pad.get_numaxes()))
        buttons = " ".join(str(i) for i in range(pad.get_numbuttons()) if pad.get_button(i))
        print(f"\r{axes} | pressed: {buttons or '-'}      ", end="", flush=True)
        time.sleep(0.05)


if __name__ == "__main__":
    main()
