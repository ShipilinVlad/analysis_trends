import threading
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from youtube_analytics.errors import ParserError

JobKind = Literal["collect", "collect_vk", "preprocess", "sentiment"]
MAX_JOBS = 100


class JobStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobConflictError(ParserError):
    pass


class Job(BaseModel):
    job_id: str
    kind: JobKind
    description: str
    requested_by: str
    status: JobStatus = JobStatus.RUNNING
    created_at: datetime
    finished_at: datetime | None = None
    cancel_requested: bool = False
    progress: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class JobContext:
    def __init__(self, manager: "JobManager", job_id: str) -> None:
        self._manager = manager
        self._job_id = job_id
        self._cancel_raised = False

    def report(self, **progress: Any) -> None:
        cancel = self._manager._update(self._job_id, progress=progress)
        if cancel and not self._cancel_raised:
            self._cancel_raised = True
            raise KeyboardInterrupt

    def result(self, **result: Any) -> None:
        self._manager._update(self._job_id, result=result)

    @property
    def cancelled(self) -> bool:
        return self._cancel_raised


Work = Callable[[JobContext], None]


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._threads: dict[str, threading.Thread] = {}

    def _update(
        self,
        job_id: str,
        *,
        progress: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> bool:
        with self._lock:
            job = self._jobs[job_id]
            changes: dict[str, Any] = {}
            if progress is not None:
                changes["progress"] = job.progress | progress
            if result is not None:
                changes["result"] = job.result | result
            self._jobs[job_id] = job.model_copy(update=changes)
            return job.cancel_requested

    def _finish(self, job_id: str, status: JobStatus, error: str | None = None) -> None:
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].model_copy(
                update={
                    "status": status,
                    "finished_at": datetime.now(UTC),
                    "error": error,
                }
            )

    def _run(self, job_id: str, work: Work) -> None:
        context = JobContext(self, job_id)
        outcome: tuple[JobStatus, str | None] = (
            JobStatus.FAILED,
            "Внутренняя ошибка, подробности в журнале сервера",
        )
        try:
            work(context)
            outcome = (
                JobStatus.CANCELLED if context.cancelled else JobStatus.COMPLETED,
                None,
            )
        except ParserError as error:
            outcome = (JobStatus.FAILED, str(error))
        except KeyboardInterrupt:
            outcome = (JobStatus.CANCELLED, None)
        finally:
            self._finish(job_id, *outcome)

    def start(
        self, kind: JobKind, description: str, requested_by: str, work: Work
    ) -> Job:
        with self._lock:
            active = next(
                (job for job in self._jobs.values() if job.status == JobStatus.RUNNING),
                None,
            )
            if active is not None:
                raise JobConflictError(
                    f"Уже выполняется задача: {active.description}. Дождитесь её окончания или отмените"
                )
            created = datetime.now(UTC)
            job = Job(
                job_id=f"job_{created.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}",
                kind=kind,
                description=description,
                requested_by=requested_by,
                created_at=created,
            )
            self._jobs[job.job_id] = job
            finished = [
                key
                for key, item in self._jobs.items()
                if item.status != JobStatus.RUNNING
            ]
            for key in finished[: max(0, len(self._jobs) - MAX_JOBS)]:
                self._jobs.pop(key)
                self._threads.pop(key, None)
            thread = threading.Thread(
                target=self._run, args=(job.job_id, work), daemon=True
            )
            self._threads[job.job_id] = thread
        thread.start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(
                self._jobs.values(), key=lambda job: job.created_at, reverse=True
            )

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.RUNNING:
                return job
            self._jobs[job_id] = job.model_copy(update={"cancel_requested": True})
            return self._jobs[job_id]

    def wait(self, job_id: str, timeout: float | None = None) -> Job | None:
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout)
        return self.get(job_id)
