"""
Section 17: where a job's status lives, so ANY process can read and update it.

Section 6 kept jobs in a dict inside the API process. With workers, the process that
runs a file is not the one that answers GET /jobs/{id}, and an API restart must not lose
the jobs. So the status goes to Redis, which both sides can reach:

    documind:job:<id>   a Redis hash, deleted after JOB_TTL_DAYS
        meta            {"tenant": ..., "kind": "ingest", "created": ...}
        file:0          {"name": "handbook.md", "status": "done", "chunks": 12, ...}
        file:1          {"name": "report.pdf", "status": "running"}

One field per file: two workers finishing two files of the same job at the same moment
each write their own field. Nobody reads, changes and writes back the whole job, so no
update is lost. The job's status is computed when it is read.
"""

import json
import threading
from datetime import UTC, datetime

from app.api.schemas import FileResult, Job

PREFIX = "documind:job:"


def job_from(meta: dict, files: dict[int, dict], job_id: str) -> Job:
    """The stored fields → a Job, with its overall status worked out from its files."""
    results = [FileResult(**files[n]) for n in sorted(files)]
    states = {f.status for f in results}
    if states <= {"done", "failed"}:  # every file finished
        status = "failed" if states == {"failed"} else "done"
    elif states == {"queued"}:
        status = "queued"
    else:
        status = "running"
    return Job(id=job_id, status=status, files=results, kind=meta.get("kind", "ingest"),
               chunks=sum(f.chunks or 0 for f in results if f.status == "done"))


class MemoryJobStore:
    """In the API process (INGEST_QUEUE=inline): lost on restart, like Section 6."""

    def __init__(self):
        self._jobs: dict[str, tuple[dict, dict[int, dict]]] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str, names: list[str], tenant: str, kind: str = "ingest") -> Job:
        meta = {"tenant": tenant, "kind": kind,
                "created": datetime.now(UTC).isoformat(timespec="seconds")}
        with self._lock:
            self._jobs[job_id] = (meta, {n: {"name": name} for n, name in enumerate(names)})
        return self.get(job_id)[0]

    def update(self, job_id: str, n: int, **fields) -> None:
        with self._lock:
            self._jobs[job_id][1][n].update(fields)

    def get(self, job_id: str) -> tuple[Job, str] | None:
        """(the job, its tenant), or None."""
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None:
                return None
            meta, files = stored[0], {n: dict(f) for n, f in stored[1].items()}
        return job_from(meta, files, job_id), meta["tenant"]


class RedisJobStore:
    """In Redis (INGEST_QUEUE=redis): shared by the API servers and every worker."""

    def __init__(self, redis, ttl_days: int = 7):
        self.redis, self.ttl = redis, ttl_days * 24 * 3600

    @classmethod
    def from_settings(cls, settings) -> "RedisJobStore":
        from redis import Redis

        return cls(Redis.from_url(settings.redis_url), settings.job_ttl_days)

    def create(self, job_id: str, names: list[str], tenant: str, kind: str = "ingest") -> Job:
        meta = {"tenant": tenant, "kind": kind,
                "created": datetime.now(UTC).isoformat(timespec="seconds")}
        key = PREFIX + job_id
        fields = {"meta": json.dumps(meta)}
        fields |= {f"file:{n}": json.dumps({"name": name}) for n, name in enumerate(names)}
        with self.redis.pipeline() as pipe:  # both commands at once, in one round trip
            pipe.hset(key, mapping=fields)
            pipe.expire(key, self.ttl)
            pipe.execute()
        return self.get(job_id)[0]

    def update(self, job_id: str, n: int, **fields) -> None:
        key, field = PREFIX + job_id, f"file:{n}"
        current = json.loads(self.redis.hget(key, field) or "{}")
        self.redis.hset(key, field, json.dumps(current | fields))  # only THIS file's field

    def get(self, job_id: str) -> tuple[Job, str] | None:
        stored = self.redis.hgetall(PREFIX + job_id)
        if not stored:
            return None
        stored = {k.decode(): json.loads(v) for k, v in stored.items()}
        meta = stored.pop("meta")
        files = {int(k.split(":", 1)[1]): v for k, v in stored.items()}
        return job_from(meta, files, job_id), meta["tenant"]
