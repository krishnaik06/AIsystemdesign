"""
Access control: what ONE user may find. The rules, in one place.

Every chunk is stored with two metadata keys (set at ingestion, never by the user):

    tenant   "northwind"   the customer company it belongs to
    group    "everyone"    who in that tenant may read it: everyone, or a group ("hr")

Every search a user makes gets a filter added that they can't remove:

    the user's own filter             {"content_type": ["table"]}
    + their scope (access_filter)     {"tenant": "northwind", "group": ["everyone", "hr"]}
    = what the vector store gets      all three keys must match

The filter is applied INSIDE the database, before ranking: another tenant's chunks are
never candidates, never reranked, never sent to the LLM. Filtering the results AFTER the
search would leak (scores, counts) and lose answers (top_k filled with chunks then dropped).

Fail closed: with AUTH=on the retriever refuses a search that has no tenant filter
(HybridRetriever.required), so a code path that forgets the scope raises an error instead
of searching every tenant.
"""

from app.auth.users import User
from app.retrieval.filters import Filters

SCOPE_KEYS = ("tenant", "group")  # set by the server only: a request may not send them


class AccessDenied(Exception):
    """The user may not do this (a member deleting documents, say)."""


def access_filter(user: User) -> Filters:
    return {"tenant": user.tenant, "group": user.can_read()}


def scoped(filters: Filters | None, user: User | None) -> Filters | None:
    """The user's filters plus their scope. user=None: AUTH=off, nothing added."""
    filters = dict(filters or {})
    if user is None:
        return filters or None
    reserved = sorted(set(filters) & set(SCOPE_KEYS))
    if reserved:  # never let a request widen (or even pick) its own scope
        raise AccessDenied(f"filters may not set {', '.join(reserved)}: the server does")
    return {**filters, **access_filter(user)}


def allowed_routes(user: User | None, database_tenant: str) -> list[str] | None:
    """Where this user's questions may go. None = everywhere (AUTH=off).

    The company database (SQL_DATABASE) belongs to ONE tenant: everyone else loses the
    database route, so they can't read another company's people and expense claims.
    """
    if user is None:
        return None
    routes = ["chat", "documents", "web"]
    return routes + ["database"] if user.tenant == database_tenant else routes


def require_admin(user: User | None) -> None:
    if user is not None and not user.is_admin:
        raise AccessDenied("only an admin of the tenant may do this")
