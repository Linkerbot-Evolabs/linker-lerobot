"""Background job runner with per-job log files (conversion, export, QC ...)."""

from __future__ import annotations

import contextlib
import logging
import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from linker_lerobot.data import utcnow
from linker_lerobot.runtime_resources import compute_lease, lower_worker_priority

logger = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    metrics: dict[str, Any] | None = None
    message: str = ""
    result: Any = None
    error: str | None = None
    created_at: str = field(default_factory=utcnow)
    started_at: str | None = None
    finished_at: str | None = None
    log_path: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not isinstance(d["result"], (dict, list, str, int, float, bool, type(None))):
            d["result"] = str(d["result"])
        return d


class JobContext:
    def __init__(self, job: Job, runner: JobRunner) -> None:
        self.job = job
        self._runner = runner
        self._log_fh = open(job.log_path, "a", encoding="utf-8")  # noqa: SIM115 (kept open for job lifetime)

    def log(self, msg: str) -> None:
        self._log_fh.write(msg.rstrip("\n") + "\n")
        self._log_fh.flush()
        self.job.message = msg[:200]

    def progress(self, p: float, msg: str | None = None) -> None:
        self.job.progress = float(max(0.0, min(1.0, p)))
        if msg:
            self.log(msg)

    def report(self, p: float, message: str, metrics: dict) -> None:
        # Assign snapshots, not a mutable shared dictionary. Ordinary logs cannot
        # overwrite the structured progress shown by new clients.
        self.job.metrics = metrics
        self.job.progress = float(max(self.job.progress, min(0.99, p)))
        self.job.message = message

    def close(self) -> None:
        self._log_fh.close()


class _JobLogHandler(logging.Handler):
    """Mirror python logging emitted inside the job thread into the job log."""

    def __init__(self, ctx: JobContext, thread_id: int) -> None:
        super().__init__(logging.INFO)
        self.ctx, self.thread_id = ctx, thread_id

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread_id:
            with contextlib.suppress(Exception):
                self.ctx.log(self.format(record))


class JobRunner:
    def __init__(self, log_dir: Path, workers: int = 2) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="linker-job", initializer=lower_worker_priority
        )
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        kind: str,
        fn: Callable[[JobContext], Any],
        params: dict[str, Any] | None = None,
        *,
        cleanup=None,
    ) -> Job:
        lease = compute_lease(kind)
        jid = uuid.uuid4().hex[:12]
        job = Job(id=jid, kind=kind, params=params or {}, log_path=str(self.log_dir / f"{jid}.log"))
        with self._lock:
            self._jobs[jid] = job
        try:
            self._pool.submit(self._run, job, fn, lease, cleanup)
        except BaseException:
            lease.release()
            with self._lock:
                self._jobs.pop(jid, None)
            raise
        return job

    def _run(self, job: Job, fn: Callable[[JobContext], Any], lease, cleanup=None) -> None:
        ctx = handler = None
        try:
            ctx = JobContext(job, self)
            handler = _JobLogHandler(ctx, threading.get_ident())
            handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
            logging.getLogger().addHandler(handler)
            job.status, job.started_at = "running", utcnow()
            ctx.log(f"[job {job.id}] {job.kind} started params={job.params}")
            job.result = fn(ctx)
            job.status, job.progress = "done", 1.0
            ctx.log(f"[job {job.id}] done")
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            if ctx is not None:
                ctx.log(traceback.format_exc())
        finally:
            job.finished_at = utcnow()
            try:
                if handler is not None:
                    logging.getLogger().removeHandler(handler)
                if ctx is not None:
                    ctx.close()
            finally:
                try:
                    if cleanup is not None:
                        cleanup()
                finally:
                    lease.release()

    def get(self, jid: str) -> Job | None:
        return self._jobs.get(jid)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def read_log(self, jid: str, tail: int | None = None) -> str:
        job = self.get(jid)
        if job is None or not job.log_path or not Path(job.log_path).exists():
            return ""
        text = Path(job.log_path).read_text(encoding="utf-8", errors="replace")
        if tail:
            return "\n".join(text.splitlines()[-tail:])
        return text
