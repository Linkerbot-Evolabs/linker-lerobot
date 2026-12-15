"""Resolve the simulated control steps carried from one PI05 plan into the next."""


def resolve_rtc(rtc_mode, rtc_prefix_steps, training_max_delay, chunk_size, chunk_steps, *, base_probe=False):
    if rtc_mode not in ("off", "trained"):
        raise ValueError("rtc_mode 须为 off 或 trained")
    if rtc_prefix_steps is not None and type(rtc_prefix_steps) is not int:
        raise ValueError("RTC 接续步数必须为整数")
    if rtc_mode == "off":
        if rtc_prefix_steps not in (None, 0):
            raise ValueError("关闭 RTC 时请省略接续步数或设为 0")
        return "off", 0
    if base_probe or type(training_max_delay) is not int or training_max_delay <= 0:
        raise ValueError("训练式 RTC 需要支持动作前缀训练的闭环权重")
    if type(chunk_steps) is not int or not 1 <= chunk_steps < chunk_size:
        raise ValueError(f"训练式 RTC 的每次执行步数须小于模型动作块长度 {chunk_size}，以保留下一块的前缀")
    limit = min(training_max_delay, chunk_size - chunk_steps)
    prefix = min(2, limit) if rtc_prefix_steps is None else rtc_prefix_steps
    if not 1 <= prefix <= limit:
        raise ValueError(f"当前模型和执行步数支持 1 至 {limit} 步 RTC 接续")
    return "trained", prefix
