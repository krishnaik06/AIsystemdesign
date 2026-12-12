"""
How approximate nearest-neighbour (ANN) search trades RECALL for SPEED. Offline, no API key.

    uv run python scripts/ann_demo.py
    uv run python scripts/ann_demo.py --vectors 200000 --lists 512

Exact search compares the question with EVERY vector: always right, but the cost grows with
the number of vectors. An IVF index ("inverted file", used by FAISS, pgvector, Milvus...) first
groups the vectors into clusters ("lists"). A search then only looks inside the `nprobe` lists
closest to the question:

    nprobe small  → few vectors scanned → fast, but it may miss some true neighbours
    nprobe large  → more vectors scanned → slower, recall approaches 100%

HNSW (Chroma, Qdrant, Weaviate, pgvector) makes the same trade with a different structure,
a layered graph; its knob is `ef` instead of `nprobe`.
"""

import argparse
import sys
import time

import numpy as np


def make_data(n: int, dim: int, queries: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Clustered unit vectors, like real embeddings (similar texts land near each other)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(100, dim))
    pick = rng.integers(0, 100, size=n + queries)
    data = centers[pick] + 0.6 * rng.normal(size=(n + queries, dim))
    data /= np.linalg.norm(data, axis=1, keepdims=True)  # cosine = dot product
    return data[:n].astype(np.float32), data[n:].astype(np.float32)


def exact_search(vectors: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Brute force: score every vector, keep the best k."""
    scores = vectors @ query
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


class IVFIndex:
    """A minimal IVF index: k-means clusters + search only in the nearest clusters."""

    def __init__(self, vectors: np.ndarray, n_lists: int, iterations: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.vectors = vectors
        self.centroids = vectors[rng.choice(len(vectors), n_lists, replace=False)]
        for _ in range(iterations):  # k-means: assign to nearest centroid, then re-centre
            assign = np.argmax(vectors @ self.centroids.T, axis=1)
            for c in range(n_lists):
                members = vectors[assign == c]
                if len(members):
                    centre = members.mean(axis=0)
                    self.centroids[c] = centre / np.linalg.norm(centre)
        assign = np.argmax(vectors @ self.centroids.T, axis=1)
        self.lists = [np.flatnonzero(assign == c) for c in range(n_lists)]

    def search(self, query: np.ndarray, k: int, nprobe: int) -> tuple[np.ndarray, int]:
        """Top-k among the vectors in the `nprobe` closest lists, and how many were scanned."""
        nearest_lists = np.argsort(-(self.centroids @ query))[:nprobe]
        candidates = np.concatenate([self.lists[c] for c in nearest_lists])
        scores = self.vectors[candidates] @ query
        kk = min(k, len(candidates))
        top = np.argpartition(-scores, kk - 1)[:kk]
        return candidates[top[np.argsort(-scores[top])]], len(candidates)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Share of the true top-k that the approximate search also found."""
    return len(set(found.tolist()) & set(truth.tolist())) / len(truth)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vectors", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--lists", type=int, default=256)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    vectors, queries = make_data(args.vectors, args.dim, args.queries)
    print(f"{args.vectors:,} vectors × {args.dim} dims · {args.queries} queries · top-{args.k}\n")

    start = time.perf_counter()
    truth = [exact_search(vectors, q, args.k) for q in queries]
    exact_ms = (time.perf_counter() - start) * 1000 / len(queries)

    start = time.perf_counter()
    index = IVFIndex(vectors, args.lists)
    print(f"IVF index with {args.lists} lists built in {time.perf_counter() - start:.1f} s\n")

    print(f"{'search':<16} {'scanned':>9} {'ms/query':>9} {'recall@' + str(args.k):>10}")
    print(f"{'exact':<16} {args.vectors:>9,} {exact_ms:>9.2f} {'100%':>10}")
    for nprobe in [1, 2, 4, 8, 16, 32]:
        start = time.perf_counter()
        results = [index.search(q, args.k, nprobe) for q in queries]
        ms = (time.perf_counter() - start) * 1000 / len(queries)
        scanned = int(np.mean([n for _, n in results]))
        r = np.mean([recall(found, t) for (found, _), t in zip(results, truth, strict=True)])
        print(f"{'IVF nprobe=' + str(nprobe):<16} {scanned:>9,} {ms:>9.2f} {r:>10.0%}")


if __name__ == "__main__":
    main()
