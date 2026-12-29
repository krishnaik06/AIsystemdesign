"""
Tokens: a signed note that says who the user is, valid for a few minutes (a JWT).

    header.payload.signature          three base64 parts, separated by dots

    payload  {"sub": "northwind:alice", "tenant": "northwind", "role": "admin",
              "groups": ["hr"], "iat": 1765800000, "exp": 1765801800, "iss": "documind"}

The server signs the payload with JWT_SECRET (HMAC-SHA256). Change one letter of the
payload and the signature no longer matches: the token is refused. The payload is NOT
encrypted, anyone can read it, so it holds who you are, never a secret.

API key or token?
    API key   long-lived; checked against the database on EVERY request; revoked at once.
    token     short-lived (JWT_MINUTES); checked with the secret alone, no database: any
              server holding the secret can check it (many Cloud Run instances, say).
              The price: a token can't be taken back before it expires. Keep it short.

Single sign-on (Google, Microsoft Entra, Okta) hands out tokens like these too, signed
by the identity provider with a private key (RS256): the server checks them with the
provider's PUBLIC key. Same idea, someone else's signature.
"""

import time

import jwt

from app.auth.users import User

ALGORITHM = "HS256"
ISSUER = "documind"


class InvalidToken(Exception):
    """Expired, tampered with, signed with another secret, or not a token at all."""


def issue_token(user: User, secret: str, minutes: int) -> tuple[str, int]:
    """A token for `user`, and how many seconds it is valid."""
    now = int(time.time())
    claims = {"sub": user.id, "tenant": user.tenant, "name": user.name, "role": user.role,
              "groups": list(user.groups), "iat": now, "exp": now + minutes * 60,
              "iss": ISSUER}
    return jwt.encode(claims, secret, algorithm=ALGORITHM), minutes * 60


def read_token(token: str, secret: str) -> User:
    """The user a token was issued to. Raises InvalidToken if it can't be trusted."""
    try:
        # algorithms=[...] is required: never let the token's header choose ("alg": "none")
        claims = jwt.decode(token, secret, algorithms=[ALGORITHM], issuer=ISSUER,
                            options={"require": ["sub", "tenant", "exp", "iat"]})
    except jwt.ExpiredSignatureError as error:
        raise InvalidToken("the token has expired: ask for a new one") from error
    except jwt.InvalidTokenError as error:
        raise InvalidToken(f"the token is not valid ({error})") from error
    role = claims.get("role")
    return User(claims["sub"], claims["tenant"], claims.get("name", ""),
                role if role in ("admin", "member") else "member",
                tuple(claims.get("groups") or ()))
