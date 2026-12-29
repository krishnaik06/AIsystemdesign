"""Section 17: ingestion outside the API. jobs.py (status, in memory or Redis), queue.py
(inline or an RQ queue), tasks.py (index one file), __main__.py (start a worker)."""

from app.workers.jobs import MemoryJobStore, RedisJobStore
from app.workers.queue import InlineQueue, RedisQueue
from app.workers.tasks import Ingestor

__all__ = ["Ingestor", "InlineQueue", "MemoryJobStore", "RedisJobStore", "RedisQueue"]
