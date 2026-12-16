"""
Section 17: hand a job's files to whoever ingests them.

    INGEST_QUEUE=inline    the API process runs them, after answering (Section 6)
    INGEST_QUEUE=redis     each file becomes a task in the Redis queue "documind-ingest";
                           every running worker takes the next task when it is free

    API ──enqueue──► Redis (queue + job status) ◄──take a task── worker 1
                                                 ◄──take a task── worker 2

A queue decouples the two sides: the API only needs Redis to be up, not the workers. A
spike of 500 uploads waits in the queue instead of slowing every chat answer, workers can
run on other machines (Cloud Run jobs, Section 19), and a crash loses nothing: the task
is still in Redis.
"""

from pathlib import Path

QUEUE_NAME = "documind-ingest"


class Queue:
    def submit(self, job_id: str, paths: list[Path], tenant: str, group: str,
               force: bool = False, background=None) -> None:
        """Every file of a job: file n is the job's n-th FileResult."""
        for n, path in enumerate(paths):
            self.submit_one(job_id, n, path, tenant, group, force, background)


class InlineQueue(Queue):
    """The files run in the API process, one after the other, after the response."""

    def __init__(self, ingestor):
        self.ingestor = ingestor

    def submit_one(self, job_id: str, n: int, path: Path, tenant: str, group: str,
                   force: bool = False, background=None) -> None:
        args = (job_id, n, str(path), tenant, group, force)
        if background is not None:  # FastAPI BackgroundTasks: after the response is sent
            background.add_task(self.ingestor.run_file, *args)
        else:
            self.ingestor.run_file(*args)


class RedisQueue(Queue):
    """One RQ task per file: N workers ingest N files at the same time."""

    def __init__(self, queue, retries: int = 2, timeout: int = 900):
        self.queue, self.retries, self.timeout = queue, retries, timeout

    @classmethod
    def from_settings(cls, settings, connection=None) -> "RedisQueue":
        from redis import Redis
        from rq import Queue as RQueue

        connection = connection or Redis.from_url(settings.redis_url)
        return cls(RQueue(QUEUE_NAME, connection=connection), settings.ingest_retries,
                   settings.ingest_job_timeout)

    def submit_one(self, job_id: str, n: int, path: Path, tenant: str, group: str,
                   force: bool = False, background=None) -> None:
        from rq import Callback, Retry

        from app.workers.tasks import file_stopped, ingest_file_job

        retry = Retry(max=self.retries, interval=[10, 60]) if self.retries else None
        # The worker reads the file from this path: the API and the workers must see the
        # same disk (one machine), or a shared bucket (Cloud Storage, Section 19).
        self.queue.enqueue(ingest_file_job, job_id, n, str(Path(path).resolve()), tenant,
                           group, force, job_id=f"{job_id}-{n}", retry=retry,
                           job_timeout=self.timeout, on_failure=Callback(file_stopped),
                           description=f"ingest {Path(path).name}")

    def waiting(self) -> int:
        return len(self.queue)
