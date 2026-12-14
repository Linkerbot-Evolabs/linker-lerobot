"""One decoding worker and one replaceable pending packet per subscription."""

import threading
import time


class LatestTransform:
    def __init__(self, transform, deliver, failed, *, name):
        self.transform, self.deliver, self.failed = transform, deliver, failed
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.replaced = 0
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def submit(self, packet):
        with self.condition:
            if self.closed:
                return
            self.replaced += int(self.pending is not None)
            self.pending = packet
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                packet, self.pending = self.pending, None
            started = time.monotonic()
            try:
                value = self.transform(packet)
            except Exception as exc:
                with self.condition:
                    if not self.closed:
                        self.failed(packet, exc)
                continue
            completed = time.monotonic()
            # Closing is bounded; a late result cannot revive the cache.
            with self.condition:
                if not self.closed:
                    self.deliver(packet, value, started, completed, self.replaced)

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
