"""Read-only gamepad samples in a disposable process; never create a teleoperator."""

from __future__ import annotations

import json
import math
import sys
import time

from linker_lerobot.teleoperators.gamepad_mapping import BUTTONS, map_gamepad_inputs


def sample_joystick(joy, events, button_down):
    axes = [float(joy.get_axis(i)) for i in range(joy.get_numaxes())]
    if not all(math.isfinite(value) for value in axes):
        raise ValueError("手柄轴数据无效，请重新连接手柄")
    buttons = [int(bool(joy.get_button(i))) for i in range(joy.get_numbuttons())]
    hats = [list(joy.get_hat(i)) for i in range(joy.get_numhats())]
    pressed = [
        key
        for event in events
        if event.type == button_down
        and getattr(event, "instance_id", joy.get_instance_id()) == joy.get_instance_id()
        for key, index in BUTTONS.items()
        if index == event.button
    ]

    def axis(index):
        return max(-1.0, min(1.0, axes[index])) if index < len(axes) else 0.0

    values = map_gamepad_inputs(
        axis,
        lambda i: (axis(i) + 1) / 2 if i < len(axes) else 0.0,
        buttons,
        hats[0] if hats else (0, 0),
    )
    return {
        "kind": "sample",
        "values": values,
        "pressed": pressed,
        "axes": axes,
        "buttons": buttons,
        "hats": hats,
    }


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def run(index):
    import pygame

    joy = None
    try:
        pygame.init()
        pygame.joystick.init()
        pygame.event.pump()
        count = pygame.joystick.get_count()
        if not 0 <= index < count:
            emit(
                {
                    "kind": "error",
                    "message": f"未发现编号 {index} 的手柄（检测到 {count} 个），请检查服务器连接或更换编号后重试",
                }
            )
            return
        joy = pygame.joystick.Joystick(index)
        joy.init()
        instance_id = joy.get_instance_id()
        device = {
            "index": index,
            "name": joy.get_name(),
            "axes": joy.get_numaxes(),
            "buttons": joy.get_numbuttons(),
            "hats": joy.get_numhats(),
        }
        while True:
            events = pygame.event.get()
            # Joystick has no get_attached(). pygame 2 reports removal with the
            # instance ID, which remains stable when other device indexes shift.
            if any(
                event.type == pygame.JOYDEVICEREMOVED and event.instance_id == instance_id for event in events
            ):
                emit({"kind": "error", "message": "手柄已断开，请重新连接后开始测试"})
                return
            emit({**sample_joystick(joy, events, pygame.JOYBUTTONDOWN), "device": device})
            time.sleep(1 / 30)
    finally:
        if joy is not None:
            joy.quit()
        pygame.joystick.quit()
        pygame.quit()


def main():
    try:
        run(int(sys.argv[1]))
    except BrokenPipeError:
        pass  # The owning websocket has closed.
    except Exception as exc:
        emit({"kind": "error", "message": f"无法读取手柄：{exc}"})


if __name__ == "__main__":
    main()
