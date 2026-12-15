"""
GraphRAG in one file (Section 10): facts as a GRAPH of entities and relations, searched by
following edges instead of by similarity.

    uv run python scripts/graphrag_demo.py                       # free: a graph from the database
    uv run python scripts/graphrag_demo.py --ask "Lena Hoffmann"  # what is 1-2 steps from her
    uv run python scripts/graphrag_demo.py --from-documents       # LLM extracts it from the docs

Vector search finds passages that LOOK like the question. Some questions need facts that
are linked, not similar: "Who heads the department of the engineer in Berlin who started
in 2024?" takes three hops (person → department → head). A knowledge graph stores

    (Tom Becker) --works in--> (Engineering) --headed by--> (Sofia Rossi)

and answers by walking from the entities named in the question. Building one from text
costs an LLM call per chunk (--from-documents): that cost, and keeping the graph up to
date, is why GraphRAG is worth it only for questions that really need the links.

This is a teaching demo, not part of the chatbot: it shows the idea, not a product.
"""

import argparse
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when run as a script

from pydantic import BaseModel, Field  # noqa: E402

from app.config import get_settings  # noqa: E402

Fact = tuple[str, str, str]  # (subject, relation, object)


class Triple(BaseModel):
    subject: str = Field(description="An entity: a person, team, office, policy, product...")
    relation: str = Field(description="A short verb phrase: 'works in', 'is capped at'")
    object: str = Field(description="Another entity or a value")


class Triples(BaseModel):
    """The facts stated in a passage, as (subject, relation, object)."""

    triples: list[Triple]


class KnowledgeGraph:
    """Entities are nodes; each fact is an edge. Edges are stored both ways, to walk either."""

    def __init__(self) -> None:
        self.edges: dict[str, set[Fact]] = defaultdict(set)

    def add(self, subject: str, relation: str, obj: str) -> None:
        fact = (subject.strip(), relation.strip(), obj.strip())
        self.edges[fact[0].lower()].add(fact)
        self.edges[fact[2].lower()].add(fact)

    def entities_in(self, question: str) -> list[str]:
        """The entities the question names (longest first: 'Sofia Rossi' before 'Rossi')."""
        text = question.lower()
        return sorted((e for e in self.edges if len(e) > 2 and e in text), key=len, reverse=True)

    def around(self, entities: list[str], hops: int = 2) -> list[Fact]:
        """Every fact within `hops` edges of the entities: the "context" GraphRAG retrieves."""
        seen, frontier, facts = set(entities), set(entities), set()
        for _ in range(hops):
            reached = set()
            for entity in frontier:
                for fact in self.edges.get(entity, ()):
                    facts.add(fact)
                    reached |= {fact[0].lower(), fact[2].lower()} - seen
            seen |= reached
            frontier = reached
        return sorted(facts)


def graph_from_database(path: Path) -> KnowledgeGraph:
    """Free: the company database already holds entities (people, departments, offices)
    and relations (the id columns). A graph is the same facts, stored as edges."""
    graph = KnowledgeGraph()
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    rows = connection.execute("""
        SELECT e.name, e.job_title, d.name, o.city, e.start_date, h.name
        FROM employees e JOIN departments d ON d.id = e.department_id
        JOIN offices o ON o.id = e.office_id LEFT JOIN employees h ON h.id = d.head_id""")
    for name, title, department, city, start, head in rows:
        graph.add(name, "works in", department)
        graph.add(name, "is based in", city)
        graph.add(name, "has the job title", title)
        graph.add(name, "started on", start)
        if head:
            graph.add(department, "is headed by", head)
    connection.close()
    return graph


def graph_from_documents(folder: Path) -> KnowledgeGraph:
    """GraphRAG's expensive step: an LLM reads every chunk and writes its facts as triples."""
    from app.ingestion.pipeline import chunk_path
    from app.providers.llm import get_llm

    settings = get_settings()
    extract = get_llm(settings).with_structured_output(Triples)
    graph = KnowledgeGraph()
    chunks = chunk_path(folder, settings)
    for n, chunk in enumerate(chunks, start=1):
        print(f"\r  extracting facts: chunk {n}/{len(chunks)}", end="", flush=True)
        for t in extract.invoke(
                "List the facts this passage states, as (subject, relation, object) triples. "
                f"Use full names for entities.\n\n{chunk.page_content}").triples:
            graph.add(t.subject, t.relation, t.object)
    print()
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG: a knowledge graph, walked.")
    parser.add_argument("--ask", default="Who heads the department Tom Becker works in?")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--from-documents", action="store_true",
                        help="extract the graph from data/sample with the LLM (costs calls)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.from_documents:
        graph = graph_from_documents(ROOT / "data" / "sample")
    else:
        from app.tools.database import SqlDatabase

        database = SqlDatabase.from_settings(get_settings())
        if database is None:
            sys.exit("SQL_DATABASE is empty in .env: there is no database to build from.")
        database.ensure()
        graph = graph_from_database(database.path)

    facts = sum(len(edges) for edges in graph.edges.values()) // 2
    print(f"Graph: {len(graph.edges)} entities, about {facts} facts\n")
    entities = graph.entities_in(args.ask)
    print(f"Question: {args.ask}\nEntities found in it: {entities or 'none'}\n")
    for subject, relation, obj in graph.around(entities, args.hops)[:40]:
        print(f"  ({subject}) --{relation}--> ({obj})")
    print("\nThese facts are what GraphRAG would hand the LLM, instead of similar passages.")


if __name__ == "__main__":
    main()
