"""One persistent model thread for loading, warmup, resets and inference.

RPC transport workers remain independent, so a waiting GetActions call cannot
prevent SendObservations from delivering its input. CUDA/cuBLAS thread-local
resources are initialized once on the same thread that serves live requests.
"""

import threading
from concurrent.futures import ThreadPoolExecutor


class ModelWorker:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self.thread_id = self.executor.submit(threading.get_ident).result()
        self.closed = False

    def call(self, function, *args, **kwargs):
        if self.closed:
            raise RuntimeError("Model worker has stopped")
        if threading.get_ident() == self.thread_id:
            return function(*args, **kwargs)
        return self.executor.submit(function, *args, **kwargs).result()

    def close(self):
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=True, cancel_futures=True)
