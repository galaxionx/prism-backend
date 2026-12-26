"""Shared IPv4-pinned HTTP and DNS helpers for PRISM live space-weather ingest.

GitHub Actions Linux runners do not expose an outbound IPv6 route, which causes
dual-stack hosts such as `sdo.gsfc.nasa.gov` to raise `[Errno 101] Network is
unreachable` when `urllib3` attempts AAAA resolution first. This helper uses
only Python stdlib + `requests`/`urllib3` so Render `PRISM_API_ONLY=true` stays
100% free of ML dependencies.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import socket
import threading
import time
from typing import Any, Callable, Iterator

import requests
import urllib3.util.connection as urllib3_cn

_IPV4_LOCK = threading.Lock()
DEFAULT_TIMEOUT: tuple[float, float] = (10.0, 20.0)


def ipv4_pin_enabled(env_var: str = "PRISM_FORCE_IPV4") -> bool:
    """Returns True unless explicitly disabled via env var."""
    return os.getenv(env_var, "true").strip().lower() not in ("0", "false", "no", "off")


@contextmanager
def prefer_ipv4(enabled: bool | None = None) -> Iterator[None]:
    """Temporarily pins urllib3 DNS resolution to IPv4 (`socket.AF_INET`)."""
    use_ipv4 = ipv4_pin_enabled() if enabled is None else bool(enabled)
    if not use_ipv4:
        yield
        return
    with _IPV4_LOCK:
        orig_family = urllib3_cn.allowed_gai_family
        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
        try:
            yield
        finally:
            urllib3_cn.allowed_gai_family = orig_family


def resolve_ipv4(host: str, port: int = 443) -> str:
    """Resolves a hostname to its first IPv4 (`AF_INET`) literal address."""
    infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    if not infos:
        raise socket.gaierror(f"No IPv4 address found for {host}")
    return str(infos[0][4][0])


def create_ipv4_session(user_agent: str) -> requests.Session:
    """Creates a requests.Session preconfigured with an explicit User-Agent."""
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    return session


def get_with_ipv4_retry(
    url: str,
    *,
    getter: Callable[..., requests.Response] | None = None,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] | float = DEFAULT_TIMEOUT,
    max_retries: int = 2,
    backoff_sec: float = 1.0,
    force_ipv4: bool | None = None,
) -> tuple[requests.Response | None, str | None]:
    """Performs an IPv4-pinned HTTP GET with bounded retry and backoff."""
    fn = getter or requests.get
    attempts = max(1, int(max_retries))
    last_err: str | None = None

    with prefer_ipv4(enabled=force_ipv4):
        for attempt in range(attempts):
            try:
                kwargs: dict[str, Any] = {"timeout": timeout}
                if params is not None:
                    kwargs["params"] = params
                if headers is not None:
                    kwargs["headers"] = headers
                resp = fn(url, **kwargs)
                if resp.status_code == 200:
                    return resp, None
                last_err = f"HTTP {resp.status_code} from {url}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < attempts - 1 and backoff_sec > 0:
                time.sleep(backoff_sec * (attempt + 1))

    return None, last_err
