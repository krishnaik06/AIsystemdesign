# 11 · Multi-user and multi-tenant design

**Where it fits:** Up to Section 10, DocuMind served one company and had no users. Anyone
who could reach it saw every document, every conversation and the company database. That
is fine on your laptop. It isn't fine for a product, which serves **many companies
(tenants)** from one deployment, each with people who may see different things.

This section makes it safe to share:

- **who is asking:** every user has their own API key. The UI trades it for a short-lived,
  signed **token (JWT)**;
- **what they may find:** every chunk carries its **tenant** and its **group** (`everyone`,
  `hr`...). Every search gets the user's scope as a filter **inside the vector store**, and
  with `AUTH=on` a search without that scope is refused;
- **everything else too:** conversations belong to their user, upload jobs and pictures to
  their tenant, the company database to its own tenant only; admins add documents, members ask.

It ends Part 4 with tag **`v0.4`: a feature-complete product.**

```mermaid
flowchart LR
    U["alice<br/>(API key)"] -->|"POST /auth/token"| T["token (JWT)<br/>northwind · admin · hr"]
    T -->|"Bearer, every request"| W["current_user()"]
    W --> S["scope<br/>tenant = northwind<br/>group ∈ everyone, hr"]
    Q["question<br/>+ her filters"] --> F
    S --> F["filter inside<br/>the vector store"]
    F --> V[("one collection,<br/>every tenant")]
    V --> R["only northwind chunks<br/>in her groups"]
    style T fill:#3a3220,stroke:#D4A537
    style W fill:#3a3220,stroke:#D4A537
    style S fill:#3a3220,stroke:#D4A537
    style F fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 10-multimodal-rag 11-multi-tenant --stat
git diff 10-multimodal-rag 11-multi-tenant -- app/auth/ app/api/ app/retrieval/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 11.1 | Multi-tenancy: three ways to keep tenants apart | 🎓 Theory |
| 11.2 | Authentication and authorization: API keys, tokens, single sign-on | 🎓 Theory |
| 11.3 | Users, roles, groups and API keys (stored as hashes) | 🛠️ Code |
| 11.4 | Tokens: a signed JWT, short-lived | 🛠️ Code |
| 11.5 | Who is asking: `current_user()` in FastAPI | 🛠️ Code |
| 11.6 | Stamping every chunk: tenant and group at ingestion | 🛠️ Code |
| 11.7 | The scope: a filter inside the database, and failing closed | 🛠️ Code |
| 11.8 | The leaks you don't see: parents, sessions, jobs, images, the database | 🛠️ Code |
| 11.9 | Roles in the UI: sign in, admins upload, members ask | 🛠️ Code |
| 11.10 | Testing isolation: try to break it | 🛠️ Code |

---

## 🎓 11.1 Multi-tenancy: three ways to keep tenants apart

A **tenant** is one customer: a company, with its own users and documents. A multi-tenant
system serves them all from one deployment, and one tenant must **never** see another's data.
There are three classic designs:

| Design | What each tenant gets | Isolation | Cost and effort |
|---|---|---|---|
| **Silo** | its own database (or server) | strongest: nothing shared | most: one per tenant to run, back up, upgrade |
| **Bridge** | its own collection in a shared database | strong | a collection per tenant; thousands get heavy |
| **Pool** | rows in ONE shared collection, tagged with the tenant | only as good as the filter | cheapest: one index for everyone |

DocuMind uses the **pool**: one collection, and every chunk tagged `tenant`. It's the usual
start, because it costs nothing per tenant, and Qdrant, Chroma, pgvector, Pinecone and
Weaviate all filter on metadata. The catch is in the last column: isolation now depends on
**every** search carrying the right filter. Lectures 11.7 and 11.8 are about making sure it
does.

When to move a tenant to a silo or bridge:

- a contract or regulator demands it ("our data in its own database, in the EU");
- one huge tenant slows everyone else's searches (a "noisy neighbour");
- a tenant needs its own embedding model or settings.

Vector databases help here too: Qdrant has a multitenancy mode (a payload index marked
`is_tenant`), and many products put big customers in their own collection and the long
tail in a shared one.

**Groups** go one level finer: inside Northwind, the salary bands are for HR only. That's
**document-level access control**, done with the same tool, one more metadata key: `group`.

## 🎓 11.2 Authentication and authorization: API keys, tokens, single sign-on

Two questions, often mixed up:

- **Authentication: WHO are you?** Proven with something only you have: a key, a token,
  a password.
- **Authorization: WHAT may you do?** Decided by the server from who you are: your
  tenant, your groups, your role.

Up to now DocuMind had one shared `API_KEY`. It answers "someone we trust", never *who*, so
it can't do the second question at all. Section 11 gives every user an identity, in two
forms:

| | API key | Token (JWT) |
|---|---|---|
| What it is | a long random secret: `dm_3q2…` | a signed note: who you are, until when |
| Lifetime | until revoked | minutes (`JWT_MINUTES`, default 30) |
| Checked by | a database lookup (of its hash), every request | the signature alone: no database |
| Taken back | at once (`users revoke`) | not before it expires: keep it short |
| Good for | scripts, other services, signing in | the UI, many servers (Cloud Run instances) |

The UI uses both: it signs in **once** with the key, gets a token, and sends only the
token after that. The long-lived secret travels as rarely as possible.

**Single sign-on (SSO)** is the next step for a real product. People sign in with Google,
Microsoft Entra or Okta (OpenID Connect), and the identity provider hands out a JWT like
ours. The difference is the signature: the provider signs with its **private** key (RS256),
and the server checks it with the provider's **public** key, so the server holds no secret.
The rest of this section (scope, filters, roles) stays exactly the same: only
`read_token()` changes.

## 🛠️ 11.3 Users, roles, groups and API keys (stored as hashes)

`app/auth/users.py`: a `User` is a person (or a script) in **one** tenant:

```python
@dataclass(frozen=True)
class User:
    id: str            # "northwind:alice": unique across every tenant
    tenant: str        # "northwind"
    name: str          # "alice"
    role: Role         # "admin" (adds and deletes documents) or "member" (asks)
    groups: tuple      # ("hr",): besides "everyone", which every user is in
```

`UserStore` keeps users and keys in SQLite (`USERS_DB`). A new key is
`dm_` + 32 random bytes. It's shown **once**, and only its SHA-256 hash is stored:

```python
key = KEY_PREFIX + secrets.token_urlsafe(32)
self._run("INSERT INTO documind_api_keys VALUES (?, ?, ?)", (hash_key(key), user_id, now))
```

Someone who steals the database can't use the keys in it. Why SHA-256 and not bcrypt?
Passwords need a **slow** hash, because people choose guessable ones and an attacker can try
billions. A key of 32 random bytes can't be guessed, so a fast hash is enough. The `dm_`
prefix makes leaked keys easy to spot in logs and by secret scanners (GitHub's `ghp_` works
the same way).

Names (tenants, users, groups) are checked: lowercase letters, digits, `-` and `_`. They end
up in metadata, folder names and URLs, so `../etc` never gets that far.

```bash
uv run python -m app.cli users demo           # alice + bob (northwind), carol (bramblewood)
uv run python -m app.cli users add dave --tenant northwind --groups finance
uv run python -m app.cli users list
uv run python -m app.cli users revoke northwind:dave     # a leaked key: dead at once
```

## 🛠️ 11.4 Tokens: a signed JWT, short-lived

`app/auth/tokens.py` with [PyJWT](https://pyjwt.readthedocs.io/). A JWT is three base64
parts, `header.payload.signature`:

```json
{"sub": "northwind:alice", "tenant": "northwind", "role": "admin", "groups": ["hr"],
 "iat": 1765800000, "exp": 1765801800, "iss": "documind"}
```

The server signs it with `JWT_SECRET` (HMAC-SHA256). Change one character of the payload
(`"tenant": "bramblewood"`) and the signature no longer matches. The payload is **not
encrypted**: anyone can read it. So it holds who you are, never a secret.

Three details that matter:

```python
claims = jwt.decode(token, secret, algorithms=["HS256"], issuer="documind",
                    options={"require": ["sub", "tenant", "exp", "iat"]})
```

- `algorithms=["HS256"]` is pinned. Never let the token's own header pick: the classic
  attack sends `"alg": "none"`, a token with no signature at all. The tests try it.
- `exp` is required and checked: a stolen token dies with its expiry.
- `JWT_SECRET` must be at least 32 characters, or the server refuses to start with
  `AUTH=on`. Make one with `uv run python -m app.cli users secret`. In production it lives
  in a secret manager (Google Secret Manager in Section 19), never in the code.

## 🛠️ 11.5 Who is asking: `current_user()` in FastAPI

`app/api/deps.py`: one dependency answers "who?" for every protected route:

```python
def current_user(request, services, key=Depends(api_key_header),
                 credentials=Depends(bearer)) -> User | None:
    if settings.auth == "off":
        require_api_key(services, key)   # Sections 6-10: the one shared key, if set
        return None                      # no users: everyone sees everything
    if credentials is not None:          # Authorization: Bearer <token>
        user = read_token(credentials.credentials, secret)      # or 401 invalid_token
    elif key is not None:                # X-API-Key: dm_...
        user = services.users.user_for_key(key)                 # or 401 invalid_api_key
    else:
        raise ApiError(401, "not_authenticated", ...)
```

A route asks for it by type, and FastAPI runs it **once** per request, however many places
need it:

```python
@router.post("/chat")
def chat(body: ChatRequest, service: ChatServiceDep, user: UserDep, ...):
    return service.answer(body, user)
```

The new routes, in `app/api/routes/auth.py`:

| Route | Does |
|---|---|
| `POST /auth/token` | your API key (`X-API-Key`) → `{access_token, expires_in, user}` |
| `GET /me` | who you are: tenant, role, groups, and whether you have the database |
| `GET /health` | now says `"auth": "on"`, so a client knows to sign in before anything else |

The request log line now ends with the user's id: who asked what, when.

## 🛠️ 11.6 Stamping every chunk: tenant and group at ingestion

`app/ingestion/pipeline.py`: `ingest()` takes the tenant and the group, and writes both into
every chunk's metadata:

```python
def ingest(path, vector_store, settings, llm=None, *, tenant=None, group="everyone"):
    tenant = check_name(tenant or settings.default_tenant, "tenant")
    ...
    for chunk in chunks:
        chunk.metadata.update(ingested_at=today, tenant=tenant, group=group)
```

The **server** sets these, never the uploader. `POST /documents` takes the tenant from the
signed-in user. The user only picks the group, and only one of their own groups.

Two more things change, both easy to miss:

- **The chunk id includes the tenant.** Two companies both upload `handbook.md`. Without
  the tenant in `chunk_id()`, the second upload would *overwrite* the first company's chunks:
  data loss, and the first company would then search the second one's handbook.
- **Folders per tenant:** uploads go to `data/uploads/<tenant>/`, pictures to
  `storage/images/<tenant>/`.

```bash
uv run python -m app.cli ingest                                           # northwind, everyone
uv run python -m app.cli ingest data/tenants/northwind_hr --tenant northwind --group hr
uv run python -m app.cli ingest data/tenants/bramblewood --tenant bramblewood
uv run python -m app.cli stats                       # chunks per tenant · group · file
```

## 🛠️ 11.7 The scope: a filter inside the database, and failing closed

`app/auth/access.py` holds the rule in one place:

```python
def access_filter(user):
    return {"tenant": user.tenant, "group": user.can_read()}   # ["everyone", "hr"]

def scoped(filters, user):
    if set(filters) & {"tenant", "group"}:
        raise AccessDenied("filters may not set tenant, group: the server does")
    return {**filters, **access_filter(user)}
```

`ChatService.initial_state()` puts `scoped(request.filters, user)` into the graph's state,
and from there it reaches every search: the workflow's `retrieve`, the agent's
`search_documents`, vector **and** BM25. It's the same neutral filter dict as in Section 3,
translated for Chroma, Qdrant or the in-memory store, so tenancy needed no new filter code.

**Why inside the database, not afterwards?** Filtering the results *after* the search has
two problems:

- **Answers get lost:** the top 20 were mostly another tenant's chunks, so after filtering 2
  are left, while the right ones were never fetched.
- **It leaks:** another tenant's text was read, scored and maybe logged.

Inside the database, another tenant's chunks are never even candidates.

**Fail closed.** One forgotten code path that searches without the filter would search
**every** tenant. So with `AUTH=on`, the retriever refuses any search that lacks the scope:

```python
class HybridRetriever(BaseRetriever):
    required: tuple[str, ...] = ()        # AUTH=on: ("tenant", "group")
    ...
        missing = [key for key in self.required if key not in (filters or {})]
        if missing:
            raise PermissionError(f"search refused: no {' or '.join(missing)} filter")
```

A bug now produces an error (a 500 in the log), never a leak. The CLI is held to the same
rule: with `AUTH=on`, `ask` needs `--as USER`.

And the request can't pick its own scope: `Filters` now forbids unknown keys, so
`{"filters": {"tenant": ["bramblewood"]}}` is a 422, not quietly ignored.

## 🛠️ 11.8 The leaks you don't see

The search was the obvious part. These are the paths where data could still cross between
tenants or users. Each one is closed and tested:

| Where | The leak | The fix |
|---|---|---|
| Parent expansion (Section 4) | sections grouped by `(source, section)`: two tenants' `handbook.md — Leave` would be **joined into one parent** | the tenant is part of `parent_key()` |
| Chunk ids | same file name → overwritten | the tenant is part of `chunk_id()` |
| Conversations | `GET /sessions/{id}` with someone else's id | sessions have an `owner`; anyone else gets **404**, not 403: a 403 would confirm the id exists |
| Session list | everyone's conversations in the sidebar | `list(owner=...)` in all four stores (SQLite gets a migration that adds the column) |
| Upload jobs | `GET /jobs/{id}` of another tenant | a job belongs to its tenant; others get 404 |
| Pictures | `GET /images/{name}` | `storage/images/<tenant>/` only |
| The database route | Northwind's people and expense claims for every tenant | `SQL_DATABASE` belongs to `DEFAULT_TENANT`; other tenants lose the route, and the agent never even **sees** `query_database` |
| Clearing | `DELETE /documents` emptying the whole store | admins only, and only their tenant: `delete_chunks(store, {"tenant": ...})` |

One shared thing is left, on purpose: BM25's word statistics (how rare a word is) are
computed over all chunks. They shift rankings very slightly and reveal no text. A silo
(11.1) is the answer if even that matters.

## 🛠️ 11.9 Roles in the UI: sign in, admins upload, members ask

`ui/streamlit_app.py`: when `GET /health` says `"auth": "on"`, the app shows a sign-in box
first. The key is traded for a token, and the sidebar shows who you are:

```
👤 alice · northwind · admin
Reads: everyone, hr
```

- **Members** don't see the uploader or "Clear knowledge base"; **admins** choose who may
  read what they upload (`everyone` or one of their groups). The API enforces all of it
  anyway: the UI only hides buttons that wouldn't work.
- Files only a group can read show a 🔒 and the group's name.
- An expired token sends you back to sign in.

One trap here, specific to Streamlit and worth knowing: the API client is cached with
`st.cache_resource`, and that cache is **shared by every browser tab**. A token stored on
it would make every visitor whoever signed in last. So the token lives in
`st.session_state` (this browser session only), and each run wraps the shared connection
in a per-user client:

```python
client = get_client().as_user(st.session_state.auth["access_token"])
```

## 🛠️ 11.10 Testing isolation: try to break it

`tests/test_tenancy.py`: 22 tests. They set up three users at two companies, with a file of
the **same name** at both, plus an HR-only file, and then try to break the rules:

- alice (HR) finds the salary bands; bob (not HR) doesn't; carol finds only Bramblewood's
  handbook. Checked for vector and hybrid search, `/chat` and `/chat/stream`;
- a request that sets `tenant` in its filters gets a 422;
- forged tokens are refused: another secret, `alg: none`, a changed signature, expired;
- bob can't read, continue or delete alice's conversation (404 each time);
- members can't upload or clear, admins can't upload into a group they aren't in, and
  clearing leaves the other tenant alone;
- a search without a scope raises, and parents are never joined across tenants;
- an old sessions database gets its `owner` column added.

Plus a UI test: the sign-in box, a wrong key, bob signed in without an uploader, and no
token on the shared client.

---

## 🛠️ What changed in the code

```
app/auth/                         ← NEW
├── users.py                      ← User · UserStore: tenants, roles, groups, hashed API keys
├── tokens.py                     ← issue_token / read_token: JWT, HS256, expiry
└── access.py                     ← access_filter · scoped · allowed_routes · require_admin
app/api/deps.py                   ← current_user(): Bearer token or X-API-Key → User
app/api/routes/auth.py            ← NEW: POST /auth/token · GET /me
app/api/services.py               ← every call takes the user: scope, owner, tenant, role
app/api/routes/                   ← chat, sessions, documents (+ group), health (+ auth)
app/api/schemas.py                ← UserOut · TokenOut · DocumentInfo.group · Filters forbids
                                    unknown keys
app/api/errors.py                 ← AccessDenied → 403 forbidden
app/ingestion/pipeline.py         ← tenant + group on every chunk · chunk_id has the tenant ·
                                    images per tenant
app/retrieval/hybrid.py           ← fail closed: `required` filter keys
app/retrieval/parents.py          ← parent_key has the tenant
app/providers/vectorstore.py      ← delete_chunks(store, filters)
app/memory/store.py               ← sessions have an owner (+ a migration for SQLite/Postgres)
app/graph/                        ← state["routes"]: the router and the agent's tools obey it
app/config.py                     ← + AUTH · USERS_DB · JWT_SECRET · JWT_MINUTES · DEFAULT_TENANT
app/cli.py                        ← users (demo, add, list, key, revoke, token, secret) ·
                                    ingest --tenant --group · ask/chat --as USER · stats by tenant
ui/                               ← sign in · who you are · admins upload to a group · 🔒
data/tenants/                     ← NEW: Northwind HR salary bands · Bramblewood Studio handbook
tests/test_tenancy.py             ← NEW: 22 tests (+ 1 in test_ui.py)
pyproject.toml                    ← + pyjwt · version 0.4.0
```

---

## ▶️ Try it

```bash
uv sync
# New settings in .env.example: copy the "Users and tenants" block into your .env
uv run python -m app.cli users secret          # paste it into .env as JWT_SECRET=...
# then in .env:  AUTH=on
uv run python -m app.cli users demo            # prints 3 API keys: keep them
uv run python -m app.cli reset                 # old chunks have no tenant: start clean
uv run python -m app.cli ingest
uv run python -m app.cli ingest data/tenants/northwind_hr --tenant northwind --group hr
uv run python -m app.cli ingest data/tenants/bramblewood --tenant bramblewood
uv run python -m app.cli stats
```

The same questions, three people:

```bash
uv run python -m app.cli ask "What is the salary range of band B3?" --as northwind:alice
uv run python -m app.cli ask "What is the salary range of band B3?" --as northwind:bob
uv run python -m app.cli ask "How many days of annual leave do I get?" --as northwind:bob
uv run python -m app.cli ask "How many days of annual leave do I get?" --as bramblewood:carol
uv run python -m app.cli ask "How many people work in Berlin?" --as bramblewood:carol --trace
```

Alice's answer cites the salary bands; Bob's can't, they never reach his prompt. Bob gets
24 days, Carol 30. Carol's
database question shows `route → documents (database is not allowed for this user)`.

Over HTTP (`uv run python -m app.cli serve`):

```bash
curl localhost:8000/documents                                  # 401 not_authenticated
curl -X POST localhost:8000/auth/token -H "X-API-Key: dm_..."  # → access_token
curl localhost:8000/me -H "Authorization: Bearer eyJ..."
```

In the UI (start the API and the UI as in Section 7): sign in as alice, then sign out and
sign in as bob in the same browser, or as carol in another one. Compare the file lists, the
🔒, the conversations and the answers. **🏗️ Architecture** has the new "Users and tenants"
chart.

```bash
uv run pytest -q
```

`AUTH=off` (the default) keeps Sections 1-10 working exactly as before: one company, no
accounts.

## ✍️ Exercises

1. Give bob the `hr` group (`users add bob --tenant northwind --groups hr`). Does his
   **current** token see the salary bands? Why not, and when will it? What does that say
   about choosing `JWT_MINUTES`?
2. Add a `delete documents of one file` endpoint (`DELETE /documents/{source}`): admins only,
   only in their tenant. Which filter does it use? Write the test where carol tries to delete
   Northwind's handbook.
3. Allow a document to be read by **several** groups. Metadata values in most vector stores
   are scalars: how would you store it, and how does the filter change?
4. Move Bramblewood to its own collection (a "bridge", 11.1) while Northwind stays in the
   pool. Where in the code does the choice go, so that nothing else changes?
5. Put a per-user daily question limit on `/chat`, counted in the users database. Which
   status code, and what goes in the error body?
6. Replace `read_token()` with Google sign-in: verify a Google ID token with
   `google.oauth2.id_token.verify_oauth2_token`, and map the user's email domain to a tenant.

## ⏭️ Still missing

DocuMind is feature-complete (tag `v0.4`). But how **good** are its answers? Every change so
far was judged by trying a few questions. **Next:** Part 5, making it production-ready,
starting with 12 · Evaluation, measuring before you optimize (a golden dataset, retrieval and
answer metrics, evals in CI) → `git checkout 12-evaluation`
