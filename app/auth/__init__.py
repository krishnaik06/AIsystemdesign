"""
Section 11: users, tenants and access control.

    users.py    who: users of tenants, their roles and groups, API keys (hashed)
    tokens.py   proof of who, for a few minutes: signed JWTs
    access.py   what they may find: the filter every search gets, the routes, the roles

Authentication = WHO are you? (an API key or a token)
Authorization  = WHAT may you do? (your tenant, groups and role)
"""

from app.auth.access import AccessDenied, access_filter, allowed_routes, require_admin, scoped
from app.auth.tokens import InvalidToken, issue_token, read_token
from app.auth.users import EVERYONE, User, UserStore, check_name

__all__ = ["EVERYONE", "AccessDenied", "InvalidToken", "User", "UserStore", "access_filter",
           "allowed_routes", "check_name", "issue_token", "read_token", "require_admin",
           "scoped"]
