"""Rate limiter and retry utilities for API calls."""

from __future__ import annotations

import asyncio
from functools import wraps

import httpx
import structlog

log = structlog.get_logger()


class RateLimiter:
    """Token-bucket rate limiter for async API calls."""

    def __init__(self, calls_per_second: float = 2.0):
        self._interval = 1.0 / calls_per_second
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def acquire(self):
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = self._last_call + self._interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = asyncio.get_event_loop().time()


class RetryClient:
    """httpx.AsyncClient wrapper with retry and rate limiting."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        rate_limiter: RateLimiter | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ):
        self._client = client
        self._limiter = rate_limiter or RateLimiter(calls_per_second=2.0)
        self._max_retries = max_retries
        self._base_delay = base_delay

    async def get(self, url: str, **kwargs) -> httpx.Response:
        return await self._request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs) -> httpx.Response:
        return await self._request("POST", url, **kwargs)

    async def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        last_exc = None
        for attempt in range(self._max_retries + 1):
            await self._limiter.acquire()
            try:
                resp = await self._client.request(method, url, **kwargs)
                if resp.status_code == 429:
                    delay = self._base_delay * (2 ** attempt)
                    retry_after = resp.headers.get("retry-after")
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            pass
                    log.debug("rate_limited_retrying", url=url, delay=delay, attempt=attempt)
                    await asyncio.sleep(delay)
                    continue
                return resp
            except (httpx.ConnectError, httpx.ReadTimeout) as exc:
                last_exc = exc
                delay = self._base_delay * (2 ** attempt)
                log.debug("request_failed_retrying", url=url, error=str(exc), delay=delay)
                await asyncio.sleep(delay)

        if last_exc:
            raise last_exc
        raise httpx.HTTPError(f"Max retries exceeded for {url}")
