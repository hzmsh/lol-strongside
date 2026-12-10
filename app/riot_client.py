"""Official Riot Public REST API async client with sliding-window rate limiting."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any
from urllib.parse import quote

import httpx

from app.cache import LocalCache
from app.config import AppConfig


class RiotAPIError(Exception):
    """Structured error from Riot API with user-friendly Chinese explanation."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class DualWindowRateLimiter:
    """Enforces Riot's Personal/Dev key limits safely (default: 16/1.1s & 94/121s)."""

    def __init__(
        self,
        short_limit: int = 16,
        short_window: float = 1.1,
        long_limit: int = 94,
        long_window: float = 121.0,
    ) -> None:
        self.short_limit = short_limit
        self.short_window = short_window
        self.long_limit = long_limit
        self.long_window = long_window
        self._short_calls: deque[float] = deque()
        self._long_calls: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            sleep_for = 0.0
            async with self._lock:
                now = time.monotonic()
                while self._short_calls and now - self._short_calls[0] >= self.short_window:
                    self._short_calls.popleft()
                while self._long_calls and now - self._long_calls[0] >= self.long_window:
                    self._long_calls.popleft()

                if len(self._short_calls) >= self.short_limit:
                    sleep_for = max(sleep_for, self.short_window - (now - self._short_calls[0]) + 0.02)
                if len(self._long_calls) >= self.long_limit:
                    sleep_for = max(sleep_for, self.long_window - (now - self._long_calls[0]) + 0.05)

                if sleep_for <= 0:
                    self._short_calls.append(now)
                    self._long_calls.append(now)
                    return
            await asyncio.sleep(sleep_for)

    def remaining_long_budget(self) -> int:
        now = time.monotonic()
        while self._long_calls and now - self._long_calls[0] >= self.long_window:
            self._long_calls.popleft()
        return max(0, self.long_limit - len(self._long_calls))


# Shared per-host rate limiters (Riot enforces 20/1s and 100/2min per routing value, e.g. na1 vs americas)
_HOST_LIMITERS: dict[str, DualWindowRateLimiter] = {}


def get_host_limiter(host_key: str) -> DualWindowRateLimiter:
    key = host_key.lower()
    if key not in _HOST_LIMITERS:
        _HOST_LIMITERS[key] = DualWindowRateLimiter()
    return _HOST_LIMITERS[key]


class RiotAPIClient:
    """100% read-only official Riot Games API client (zero local client / Vanguard interaction)."""

    def __init__(self, config: AppConfig, cache: LocalCache) -> None:
        self.config = config
        self.cache = cache
        self.platform_limiter = get_host_limiter(config.riot_platform)
        self.regional_limiter = get_host_limiter(config.regional_routing)
        self.limiter = self.regional_limiter  # Match detail calls hit regional routing
        self.requests_made: int = 0
        self.cache_hits: int = 0
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "RiotAPIClient":
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0),
            headers={"X-Riot-Token": self.config.riot_api_key.strip()},
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def platform_url(self) -> str:
        return f"https://{self.config.riot_platform}.api.riotgames.com"

    @property
    def regional_url(self) -> str:
        return f"https://{self.config.regional_routing}.api.riotgames.com"

    async def _get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        allow_404: bool = False,
        fail_fast_429: bool = False,
    ) -> Any:
        if self._client is None:
            raise RuntimeError("RiotAPIClient must be used as an async context manager.")

        limiter = self.platform_limiter if url.startswith(self.platform_url) else self.regional_limiter

        for attempt in range(3):
            await limiter.acquire()
            self.requests_made += 1
            try:
                resp = await self._client.get(url, params=params)
            except httpx.RequestError as exc:
                if attempt == 2:
                    raise RiotAPIError(503, f"网络连接拳头服务器失败：{exc}") from exc
                await asyncio.sleep(0.5)
                continue

            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404 and allow_404:
                return None
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", "2"))
                if fail_fast_429 and retry_after > 3.0:
                    return None
                await asyncio.sleep(min(retry_after + 0.2, 6.0))
                continue
            if resp.status_code in (401, 403):
                raise RiotAPIError(
                    resp.status_code,
                    "Riot API Key 无效或已过期（免费 Development Key 每 24 小时过期一次，请前往 developer.riotgames.com 重新生成并在右上角设置中更新）。",
                )
            if resp.status_code == 404:
                raise RiotAPIError(404, "未查到对应数据（请检查 Riot ID 和服务器区域是否正确）。")
            if resp.status_code >= 500 and attempt < 2:
                await asyncio.sleep(0.6)
                continue
            raise RiotAPIError(resp.status_code, f"Riot API 返回异常状态码 {resp.status_code}：{resp.text[:160]}")

        raise RiotAPIError(429, "触发 Riot API 限流（429），请稍等几十秒后再试。")

    async def get_account_by_riot_id(self, game_name: str, tag_line: str) -> dict[str, str]:
        cached = self.cache.get_account(self.config.regional_routing, game_name, tag_line)
        if cached:
            self.cache_hits += 1
            return cached
        url = f"{self.regional_url}/riot/account/v1/accounts/by-riot-id/{quote(game_name)}/{quote(tag_line)}"
        data = await self._get(url)
        self.cache.set_account(self.config.regional_routing, data["puuid"], data["gameName"], data["tagLine"])
        return data

    async def get_active_game(self, puuid: str) -> dict[str, Any] | None:
        url = f"{self.platform_url}/lol/spectator/v5/active-games/by-summoner/{quote(puuid)}"
        return await self._get(url, allow_404=True)

    async def get_ranked_entries(self, puuid: str) -> list[dict[str, Any]]:
        url = f"{self.platform_url}/lol/league/v4/entries/by-puuid/{quote(puuid)}"
        data = await self._get(url, allow_404=True)
        return data if isinstance(data, list) else []

    async def get_champion_mastery(self, puuid: str, champion_id: int) -> dict[str, Any] | None:
        url = (
            f"{self.platform_url}/lol/champion-mastery/v4/champion-masteries/"
            f"by-puuid/{quote(puuid)}/by-champion/{champion_id}"
        )
        return await self._get(url, allow_404=True)

    async def get_match_ids(
        self,
        puuid: str,
        *,
        queue: int | None = 420,
        count: int = 7,
    ) -> list[str]:
        url = f"{self.regional_url}/lol/match/v5/matches/by-puuid/{quote(puuid)}/ids"
        params: dict[str, Any] = {"start": 0, "count": count}
        if queue is not None:
            params["queue"] = queue
        data = await self._get(url, params=params, allow_404=True)
        return data if isinstance(data, list) else []

    async def get_match_detail(self, match_id: str) -> dict[str, Any] | None:
        cached = self.cache.get_match(match_id)
        if cached is not None:
            self.cache_hits += 1
            return cached
        url = f"{self.regional_url}/lol/match/v5/matches/{quote(match_id)}"
        data = await self._get(url, allow_404=True, fail_fast_429=True)
        if data is not None:
            self.cache.set_match(match_id, data)
        return data
