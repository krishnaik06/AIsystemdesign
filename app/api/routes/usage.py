"""
GET /usage   Section 15: what you spent: today, and since a date (default: 30 days ago)

Every answer is a row in the ledger (app/usage/ledger.py): who asked, the tokens, the
cost, whether it came from the cache. A member sees their own totals; an admin also
sees every user of their tenant (AUTH=off: everyone), biggest spender first.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ServicesDep, UserDep
from app.api.errors import ApiError
from app.api.schemas import UsageReport
from app.api.services import usage_report

router = APIRouter(tags=["usage"])


@router.get("/usage", response_model=UsageReport)
def usage(services: ServicesDep, user: UserDep,
          since: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$",
                                             examples=["2026-12-01"])] = None) -> UsageReport:
    """Tokens, cost and requests, from the ledger."""
    if services.ledger is None:
        raise ApiError(404, "usage_off", "This server keeps no usage ledger.")
    since = since or (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%d")
    return usage_report(services.ledger, user, since, services.settings.user_daily_budget_usd)
