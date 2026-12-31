"""Explicit process configuration. Reading this module never opens a repository."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlsplit


def api_mode() -> bool:
    mode = os.environ.get("ECODRIVE_EXECUTION_MODE", "local").strip().lower()
    if mode not in {"local", "api"}:
        raise ValueError("ECODRIVE_EXECUTION_MODE must be local or api.")
    return mode == "api"


@dataclass(frozen=True)
class ApiClientConfig:
    base_url: str = "http://127.0.0.1:8000"
    timeout_seconds: float = 60.0
    connect_timeout_seconds: float = 5.0
    page_size: int = 100
    max_pages: int = 10000

    def __post_init__(self):
        import math

        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("API base URL must be an HTTP(S) URL without credentials.")
        if parsed.query or parsed.fragment:
            raise ValueError("API base URL cannot contain query parameters or a fragment.")
        for value in (self.timeout_seconds, self.connect_timeout_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("API timeouts must be finite and positive.")
        if not 1 <= self.page_size <= 100 or self.max_pages < 1:
            raise ValueError("API page size must be 1..100 and max pages must be positive.")

    @classmethod
    def from_environment(cls):
        return cls(
            base_url=os.environ.get("ECODRIVE_API_BASE_URL", cls.base_url),
            timeout_seconds=float(os.environ.get("ECODRIVE_API_TIMEOUT_SECONDS", cls.timeout_seconds)),
            connect_timeout_seconds=float(
                os.environ.get("ECODRIVE_API_CONNECT_TIMEOUT_SECONDS", cls.connect_timeout_seconds)
            ),
            page_size=int(os.environ.get("ECODRIVE_API_PAGE_SIZE", cls.page_size)),
        )
