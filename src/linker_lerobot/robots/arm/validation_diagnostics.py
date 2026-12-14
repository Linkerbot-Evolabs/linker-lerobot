"""Decode the separate diagnostic topic without changing PicoServoState's wire type."""

from __future__ import annotations


def decode_validation(message):
    if not message.status:
        return {}
    result = {"message": message.status[0].message}
    for item in message.status[0].values:
        if item.key == "latched":
            result[item.key] = item.value == "true"
        else:
            try:
                result[item.key] = float(item.value)
            except ValueError:
                result[item.key] = item.value
    return result


def budget_failure(side, detail):
    text = f"{side}: SDK validation exceeded the native control budget"
    if detail.get("overrun_count", 0):
        text += (
            f"；触发耗时 {detail['last_overrun_wall_ms']:.3f} ms"
            f"（线程 CPU {detail['last_overrun_cpu_ms']:.3f} ms，预算 {detail['budget_ms']:.3f} ms）"
            f"，累计 {int(detail['overrun_count'])} 次"
        )
    return (
        text
        + "。保护已锁存；请结束会话，确认机械臂停止，检查实时权限和计算任务后正常重启臂驱动。重新连接网页不会清除保护。"
    )
