"""Configuration: locked by default; loopback-only test stub; Google OAuth for hosting.

Auth modes:
  locked      every MCP request is 401; /health works (container default).
  local_stub  loopback-only bearer token for local development and tests. Refused in
              staging and on Railway. With MCP_DEV_EMAIL it resolves that
              allowlisted user's real identity; without it, no identity exists.
  google      MCP OAuth 2.1 (PKCE, discovery, DCR) with Google as the identity
              source, an email allowlist + roles from MCP_ALLOWED_USERS and one
              named-actor key per user from MCP_ACTOR_KEY_* variables.

Hosted (staging, production or Railway) configuration fails closed: no dev token, dev email
or demo role may be present, and only locked/google modes load.

Backend credentials: the adapter sends only the calling user's own named-actor key
(resolved from MCP_ALLOWED_USERS / MCP_ACTOR_KEY_*) on every ledger request, reads
included. There is no service-level shared key; MCP_TEST_API_KEY was removed and its
presence in the environment is refused so a stale value can never be picked up.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .identity import AllowedUser, normalize_email, parse_allowlist

AUTH_MODES = ("locked", "local_stub", "google")
MIN_TOKEN_SECRET_LENGTH = 32
LOOPBACK_HOSTS = {"127.0.0.1", "::1"}
STAGING_LEDGER_ORIGIN = "https://fastapi-staging-production-dd7b.up.railway.app"
PRODUCTION_LEDGER_ORIGIN = "https://fastapi-production-b73a.up.railway.app"
# A hosted service reaches exactly one ledger, fixed by MCP_ENV. Neither can be redirected.
LEDGER_ORIGINS = {"staging": STAGING_LEDGER_ORIGIN, "production": PRODUCTION_LEDGER_ORIGIN}

REMOVED_ENV_NAMES = ("MCP_TEST_API_KEY",)


def _railway_detected() -> bool:
    return bool(os.getenv("RAILWAY_ENVIRONMENT_ID"))


def _reject_url_extras(url, label: str) -> None:
    if url.username or url.password or url.query or url.fragment:
        raise ValueError(f"{label} must not contain credentials, a query string or a fragment")
    if url.path not in {"", "/"}:
        raise ValueError(f"{label} must be a bare origin without a path")


@dataclass(frozen=True)
class Settings:
    environment: str = "local"
    # Real records (orders, stock, shipments): never. Not shipped, cannot be switched on.
    writes_enabled: bool = False
    # Office order drafts only (drafts.py). Off unless MCP_DRAFTS_ENABLED=true.
    drafts_enabled: bool = False
    auth_mode: str = "locked"
    dev_token: str = field(default="", repr=False)
    dev_role: str = "reader"
    ledger_url: str = "http://127.0.0.1:8100"
    # Auth workstream (google mode; dev_email is local_stub only).
    public_url: str = ""
    google_client_id: str = ""
    google_client_secret: str = field(default="", repr=False)
    google_hosted_domain: str = ""
    token_secret: str = field(default="", repr=False)
    allowed_users: Mapping[str, AllowedUser] = field(default_factory=dict, repr=False)
    dev_email: str = ""
    # ChatGPT is off unless its one exact callback for this connection is given.
    chatgpt_callback: str = ""
    access_token_ttl: int = 3600
    refresh_token_ttl: int = 30 * 24 * 3600

    def __post_init__(self):
        if self.environment not in {"local", "test", *LEDGER_ORIGINS}:
            raise ValueError("MCP_ENV must be local, test, staging, or production")
        if self.writes_enabled is not False:
            raise ValueError("M0 requires MCP_WRITES_ENABLED=false; writes are not shipped")
        if type(self.drafts_enabled) is not bool:
            raise ValueError("MCP_DRAFTS_ENABLED must be true or false")
        if _railway_detected() and self.environment not in LEDGER_ORIGINS:
            raise ValueError("Railway requires MCP_ENV=staging or MCP_ENV=production")
        if self.auth_mode not in AUTH_MODES:
            raise ValueError(f"MCP_AUTH_MODE must be one of {', '.join(AUTH_MODES)}")
        if self.dev_role not in {"admin", "floor", "reader"}:
            raise ValueError("MCP_DEV_ROLE must be admin, floor, or reader")
        object.__setattr__(self, "dev_email", normalize_email(self.dev_email))
        object.__setattr__(self, "public_url", self.public_url.strip().rstrip("/"))

        hosted = self.hosted
        if self.auth_mode == "local_stub":
            if hosted:
                raise ValueError("Local auth stub cannot run in staging, production or on Railway")
            if len(self.dev_token) < 16:
                raise ValueError(
                    "Set MCP_DEV_TOKEN to a local-only token of at least 16 characters"
                )
        if hosted:
            # Fail closed: nothing test-only may be configured where real users connect.
            if self.dev_token or self.dev_email or self.dev_role != "reader":
                raise ValueError(
                    "MCP_DEV_TOKEN, MCP_DEV_EMAIL and MCP_DEV_ROLE are refused in staging, "
                    "production or on Railway"
                )
        if self.dev_email:
            if self.auth_mode != "local_stub":
                raise ValueError("MCP_DEV_EMAIL only applies to MCP_AUTH_MODE=local_stub")
            if self.dev_email not in self.allowed_users:
                raise ValueError("MCP_DEV_EMAIL must be listed in MCP_ALLOWED_USERS")
        if self.access_token_ttl < 60 or self.refresh_token_ttl < self.access_token_ttl:
            raise ValueError("Token lifetimes must be at least 60 seconds and refresh >= access")
        if self.auth_mode == "google":
            self._validate_google(hosted)
        self._validate_ledger_url(hosted)

    def _validate_google(self, hosted: bool) -> None:
        if not self.public_url:
            raise ValueError("MCP_PUBLIC_URL is required for Google OAuth")
        url = urlsplit(self.public_url)
        loopback = url.hostname in LOOPBACK_HOSTS or url.hostname == "localhost"
        if url.scheme != "https" and not (url.scheme == "http" and loopback and not hosted):
            raise ValueError("MCP_PUBLIC_URL must be an https origin (http only on loopback)")
        if not url.hostname:
            raise ValueError("MCP_PUBLIC_URL must include a host")
        _reject_url_extras(url, "MCP_PUBLIC_URL")
        # Clients compare this address character by character, so only one spelling is allowed.
        default_port = {"https": 443, "http": 80}[url.scheme]
        port = f":{url.port}" if url.port and url.port != default_port else ""
        normal = f"{url.scheme}://{url.hostname}{port}"
        if self.public_url != normal or not normal.isascii():
            raise ValueError("MCP_PUBLIC_URL must be plain lowercase, without a default port")
        if self.chatgpt_callback and not re.fullmatch(
            r"https://chatgpt\.com/(connector/oauth/[A-Za-z0-9_-]+|connector_platform_oauth_redirect)",
            self.chatgpt_callback,
        ):
            raise ValueError("MCP_CHATGPT_CALLBACK must be ChatGPT's exact callback URL")
        if not self.google_client_id.strip() or not self.google_client_secret.strip():
            raise ValueError("MCP_GOOGLE_CLIENT_ID and MCP_GOOGLE_CLIENT_SECRET are required")
        if len(self.token_secret) < MIN_TOKEN_SECRET_LENGTH:
            raise ValueError(
                f"MCP_TOKEN_SECRET must be at least {MIN_TOKEN_SECRET_LENGTH} random characters"
            )
        if not self.allowed_users:
            raise ValueError("MCP_ALLOWED_USERS must list at least one user for Google OAuth")

    def _validate_ledger_url(self, hosted: bool) -> None:
        url = urlsplit(self.ledger_url)
        if hosted:
            if self.ledger_url.rstrip("/") != LEDGER_ORIGINS[self.environment]:
                raise ValueError(
                    f"Hosted service requires the pinned {self.environment} ledger origin"
                )
            return
        if (
            url.scheme != "http"
            or url.hostname not in LOOPBACK_HOSTS
            or url.username
            or url.password
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Phase 1 requires a numeric loopback HTTP ledger URL; remote APIs blocked"
            )

    @property
    def hosted(self) -> bool:
        return self.environment in LEDGER_ORIGINS or _railway_detected()

    @property
    def public_host(self) -> str:
        """Host[:port] of MCP_PUBLIC_URL, for transport host allowlists."""
        return urlsplit(self.public_url).netloc if self.public_url else ""

    def resource_url(self, group: str) -> str:
        return self.public_url + ("/mcp" if group == "all" else f"/{group}/mcp")

    @classmethod
    def from_env(cls):
        env = os.environ
        for name in REMOVED_ENV_NAMES:
            if env.get(name, "").strip():
                raise ValueError(
                    f"{name} is no longer supported: every ledger request carries the "
                    "calling user's own named-actor key (MCP_ALLOWED_USERS + MCP_ACTOR_KEY_*); "
                    "there is no shared-key path. Unset it."
                )
        writes = env.get("MCP_WRITES_ENABLED", "false").strip().lower()
        if writes != "false":
            raise ValueError("M0 requires MCP_WRITES_ENABLED=false; writes are not shipped")
        drafts = env.get("MCP_DRAFTS_ENABLED", "false").strip().lower()
        if drafts not in {"true", "false"}:
            raise ValueError("MCP_DRAFTS_ENABLED must be true or false")
        return cls(
            writes_enabled=False,
            drafts_enabled=drafts == "true",
            environment=env.get("MCP_ENV", "local"),
            auth_mode=env.get("MCP_AUTH_MODE", "locked"),
            dev_token=env.get("MCP_DEV_TOKEN", ""),
            dev_role=env.get("MCP_DEV_ROLE", "reader"),
            ledger_url=env.get("MCP_LEDGER_API_URL", "http://127.0.0.1:8100"),
            public_url=env.get("MCP_PUBLIC_URL", ""),
            google_client_id=env.get("MCP_GOOGLE_CLIENT_ID", ""),
            google_client_secret=env.get("MCP_GOOGLE_CLIENT_SECRET", ""),
            google_hosted_domain=env.get("MCP_GOOGLE_HOSTED_DOMAIN", "").strip().lower(),
            token_secret=env.get("MCP_TOKEN_SECRET", ""),
            allowed_users=parse_allowlist(env.get("MCP_ALLOWED_USERS"), env),
            dev_email=env.get("MCP_DEV_EMAIL", ""),
            chatgpt_callback=env.get("MCP_CHATGPT_CALLBACK", "").strip(),
            access_token_ttl=int(env.get("MCP_ACCESS_TOKEN_TTL", "3600")),
            refresh_token_ttl=int(env.get("MCP_REFRESH_TOKEN_TTL", str(30 * 24 * 3600))),
        )
