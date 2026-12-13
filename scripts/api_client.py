"""
Talk to the DocuMind API like any other program would: over HTTP.

Start the server first, in another terminal:

    uv run python -m app.cli serve

Then:

    uv run python scripts/api_client.py ask "How many days of PTO do I get?"
    uv run python scripts/api_client.py ask "How many days of PTO do I get?" --wait
    uv run python scripts/api_client.py upload data/sample/northwind_employee_handbook.md
    uv run python scripts/api_client.py documents

`ask` reads the Server-Sent Events from POST /chat/stream and prints each piece of text
as it arrives. `--wait` uses POST /chat instead: nothing, then the whole answer.
`upload` sends files to POST /documents, then polls GET /jobs/{id} until ingestion ends.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx


def stream_events(response: httpx.Response):
    """Read a text/event-stream body: yield (event, data) for each blank-line-ended block."""
    event, data = "message", []
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and data:  # a blank line ends the event
            yield event, json.loads("\n".join(data))
            event, data = "message", []


def show_done(result: dict) -> None:
    marks = {True: "✓", False: "⚠ not found in the passage", None: ""}
    for c in result["citations"]:
        print(f"  [{c['passage']}] {c['source']}  {marks[c['verified']]}")
    if result["sources"] and not result["citations"]:
        print("  Searched: " + ", ".join(s["label"] for s in result["sources"]))


def ask(client: httpx.Client, question: str, wait: bool) -> None:
    body = {"message": question}
    if wait:
        start = time.perf_counter()
        response = client.post("/chat", json=body)
        check(response)
        result = response.json()
        print(f"🤖 {result['answer']}   ({time.perf_counter() - start:.1f}s, all at once)")
        show_done(result)
        return
    # stream=True: don't wait for the whole body, read it while it arrives
    with client.stream("POST", "/chat/stream", json=body) as response:
        check(response)
        answering = False
        for event, data in stream_events(response):
            if event == "step" and not answering:  # the steps before the answer starts
                print(f"· {data['node']} ", end="", flush=True)
            elif event == "token":
                if not answering:
                    print("\n🤖 ", end="")
                    answering = True
                print(data["text"], end="", flush=True)
            elif event == "done":
                print()
                show_done(data)
            elif event == "error":
                print(f"\n❌ {data['code']}: {data['message']} (request {data['request_id']})")


def upload(client: httpx.Client, paths: list[str]) -> None:
    files = [("files", (Path(p).name, Path(p).read_bytes())) for p in paths]
    response = client.post("/documents", files=files)
    check(response)
    job = response.json()
    print(f"📤 job {job['id']}: {job['status']}")
    while job["status"] in ("queued", "running"):  # polling: ask again every second
        time.sleep(1)
        job = client.get(f"/jobs/{job['id']}").json()
        print(f"   … {job['status']}")
    for f in job["files"]:
        print(f"  {f['name']}: " + (f"{f['chunks']} chunks" if f["error"] is None else f["error"]))


def check(response: httpx.Response) -> None:
    """Stop with the API's error message (every error has the same shape)."""
    if response.is_success:
        return
    response.read()
    error = response.json().get("error", {})
    sys.exit(f"❌ {response.status_code} {error.get('code')}: {error.get('message')}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")  # error messages carry emojis too
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=os.environ.get("DOCUMIND_API_KEY"),
                        help="if the server has API_KEY set (or env DOCUMIND_API_KEY)")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--wait", action="store_true", help="POST /chat, no streaming")
    commands.add_parser("upload").add_argument("paths", nargs="+")
    commands.add_parser("documents")
    args = parser.parse_args()

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    # timeout: answers can take a while; reading a stream waits between tokens
    with httpx.Client(base_url=args.url, headers=headers, timeout=120) as client:
        try:
            if args.command == "ask":
                ask(client, args.question, args.wait)
            elif args.command == "upload":
                upload(client, args.paths)
            else:
                response = client.get("/documents")
                check(response)
                for d in response.json()["documents"]:
                    print(f"  {d['chunks']:4}  {d['source']}")
        except httpx.ConnectError:
            sys.exit(f"❌ No server at {args.url}. Start it: uv run python -m app.cli serve")


if __name__ == "__main__":
    main()
