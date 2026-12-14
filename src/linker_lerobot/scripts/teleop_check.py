"""Check a keyboard or gamepad without connecting a robot.

This is a physical-input preflight. It only opens the selected input device, samples the
shared teleoperation contract, and then disconnects; no ROS publisher and no robot backend
is created.
"""

from __future__ import annotations

import argparse
import json
import time

import linker_lerobot.teleoperators  # noqa: F401  (register configs)
from linker_lerobot.teleoperators import (
    LinkerGamepadTeleop,
    LinkerGamepadTeleopConfig,
    LinkerKeyboardTeleop,
    LinkerKeyboardTeleopConfig,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", choices=("keyboard", "gamepad"), required=True)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--joystick-index", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument(
        "--require-clutch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keyboard SPACE or gamepad RB must be held for engaged=1",
    )
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    if args.type == "keyboard":
        teleop = LinkerKeyboardTeleop(
            LinkerKeyboardTeleopConfig(sides=[args.side], require_clutch=args.require_clutch)
        )
    else:
        teleop = LinkerGamepadTeleop(
            LinkerGamepadTeleopConfig(
                sides=[args.side],
                joystick_index=args.joystick_index,
                require_clutch=args.require_clutch,
            )
        )

    samples = 0
    engaged = False
    try:
        teleop.connect()
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            action = teleop.get_action()
            samples += 1
            engaged = engaged or bool(action.get("engaged", 0.0))
            time.sleep(0.02)
        print(
            json.dumps(
                {
                    "ok": True,
                    "type": args.type,
                    "side": args.side,
                    "samples": samples,
                    "engaged_seen": engaged,
                    "status": teleop.status,
                },
                ensure_ascii=True,
                default=str,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {"ok": False, "type": args.type, "side": args.side, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=True,
            )
        )
        return 2
    finally:
        if teleop.is_connected:
            teleop.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
