"""
Section 17: start a worker. It takes ingestion tasks from Redis, one at a time, forever.

    uv sync --extra workers
    INGEST_QUEUE=redis uv run python -m app.workers            # a worker
    INGEST_QUEUE=redis uv run python -m app.workers --burst    # empty the queue, then stop

Start as many as you like (several terminals, several machines): each takes the next
task when it is free. They need the same settings as the API (.env), the same Redis,
the same vector DATABASE SERVER (Qdrant: Chroma's local files are for one process), and
the same disk for uploaded files.

RQ's SimpleWorker runs each task in the worker's own process. (RQ's default Worker forks
a child per task, which Windows can't do; SimpleWorker also keeps the vector store and
the models loaded between tasks.)
"""

import argparse

from app.config import get_settings
from app.observability import setup_logging
from app.workers.queue import QUEUE_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind ingestion worker (Section 17)")
    parser.add_argument("--burst", action="store_true", help="stop once the queue is empty")
    parser.add_argument("--name", help="a name for this worker (default: random)")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings)  # LOG_FORMAT: JSON lines carry the job id (logs.request_id)
    try:
        from redis import Redis
        from rq import Queue
        from rq.worker import SimpleWorker
    except ImportError:
        raise SystemExit("Workers need RQ: uv sync --extra workers") from None
    if settings.vector_store == "chroma":
        print("⚠️  VECTOR_STORE=chroma: fine for ONE worker. Several processes writing one "
              "Chroma folder can corrupt it: use Qdrant (docker compose up -d qdrant).")
    connection = Redis.from_url(settings.redis_url)
    worker = SimpleWorker([Queue(QUEUE_NAME, connection=connection)], connection=connection,
                          name=args.name)
    print(f"👷 Worker {worker.name} on {settings.redis_url.split('@')[-1]} · queue {QUEUE_NAME}"
          f" · {settings.vector_store} · {'burst' if args.burst else 'waiting for tasks'}")
    worker.work(burst=args.burst, with_scheduler=True)  # scheduler: runs the delayed retries


if __name__ == "__main__":
    main()
