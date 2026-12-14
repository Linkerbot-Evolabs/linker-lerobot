"""Read-only diagnostics that remain available after a collection Session fails."""

from linker_lerobot.robots.arm.validation_diagnostics import decode_validation


class ValidationMonitor:
    def __init__(self):
        from diagnostic_msgs.msg import DiagnosticArray

        from linker_lerobot.ros2.context import Ros2Context

        self.ctx = Ros2Context.acquire()
        self.caches = {}
        try:
            for side in ("left", "right"):
                self.caches[side] = self.ctx.subscribe(
                    DiagnosticArray,
                    f"/{side}_arm/sdk/validation_diagnostics",
                    transform=decode_validation,
                    qos=self.ctx.latched_qos(),
                )
        except BaseException:
            self.close()
            raise

    def snapshot(self):
        result = {}
        for side, cache in self.caches.items():
            sample = cache.get()
            if sample is not None:
                result[side] = dict(sample.value, age_s=cache.age_s(), received_ns=sample.receive_time_ns)
        return result

    def close(self):
        for cache in self.caches.values():
            self.ctx.unsubscribe(cache)
        self.caches.clear()
        self.ctx.release()
