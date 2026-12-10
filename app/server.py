"""FastAPI local backend for lol-strongside."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import __version__
from app.analyzer import analyze_live_game
from app.cache import LocalCache
from app.config import SUPPORTED_PLATFORMS, load_config, save_config
from app.ddragon import DataDragon
from app.mock_data import generate_demo_brief
from app.riot_client import RiotAPIClient, RiotAPIError
from app.scoring import build_tactical_brief

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="lol-strongside", version=__version__)
cache = LocalCache()
ddragon = DataDragon(cache)

# Single-flight locks & short TTL caches prevent duplicate Riot API calls across multiple tabs or role switches
_watch_lock = asyncio.Lock()
_watch_cache: tuple[float, dict[str, Any]] | None = None
_scan_lock = asyncio.Lock()
_live_brief_cache: dict[str, tuple[float, dict[str, Any]]] = {}


class ConfigUpdatePayload(BaseModel):
    riot_api_key: str | None = None
    riot_game_name: str | None = None
    riot_tag_line: str | None = None
    riot_platform: str | None = None
    default_role: str | None = None
    matches_per_player: int | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    cfg = load_config()
    return {
        "version": __version__,
        "has_api_key": cfg.has_api_key,
        "masked_api_key": cfg.masked_api_key,
        "riot_game_name": cfg.riot_game_name,
        "riot_tag_line": cfg.riot_tag_line,
        "riot_platform": cfg.riot_platform,
        "default_role": cfg.default_role,
        "matches_per_player": cfg.matches_per_player,
        "platforms": SUPPORTED_PLATFORMS,
        "cache": cache.stats(),
    }


@app.post("/api/config")
async def update_config(payload: ConfigUpdatePayload) -> dict[str, Any]:
    global _watch_cache
    if payload.riot_api_key and payload.riot_api_key.strip():
        # Riot encrypts PUUIDs per API key/product; clear cached account PUUIDs when key changes
        cache.clear_accounts()
    _watch_cache = None
    _live_brief_cache.clear()
    cfg = save_config(
        riot_api_key=payload.riot_api_key,
        riot_game_name=payload.riot_game_name,
        riot_tag_line=payload.riot_tag_line,
        riot_platform=payload.riot_platform,
        default_role=payload.default_role,
        matches_per_player=payload.matches_per_player,
    )
    return {
        "ok": True,
        "has_api_key": cfg.has_api_key,
        "masked_api_key": cfg.masked_api_key,
        "riot_game_name": cfg.riot_game_name,
        "riot_tag_line": cfg.riot_tag_line,
        "riot_platform": cfg.riot_platform,
        "default_role": cfg.default_role,
        "matches_per_player": cfg.matches_per_player,
    }


@app.get("/api/demo")
async def run_demo(role: str = Query(default="jungle", pattern="^(jungle|support)$")) -> dict[str, Any]:
    return await generate_demo_brief(ddragon, viewer_role=role)


@app.get("/api/watch/check")
async def check_active_game() -> dict[str, Any]:
    """Lightweight 1-call probe used by Auto-Watch mode to detect loading screen entry."""
    global _watch_cache
    cfg = load_config()
    if not cfg.has_api_key:
        raise HTTPException(status_code=401, detail="尚未配置 Riot API Key，无法开启自动监听。")
    if not cfg.riot_game_name or not cfg.riot_tag_line:
        raise HTTPException(status_code=400, detail="请先在设置中填写你的 Riot ID。")

    async with _watch_lock:
        if _watch_cache is not None and (time.monotonic() - _watch_cache[0]) < 6.0:
            return _watch_cache[1]
        try:
            async with RiotAPIClient(cfg, cache) as client:
                account = await client.get_account_by_riot_id(cfg.riot_game_name, cfg.riot_tag_line)
                active = await client.get_active_game(account["puuid"])
                result = (
                    {"in_game": False, "game_id": None}
                    if active is None
                    else {
                        "in_game": True,
                        "game_id": str(active.get("gameId", "")),
                        "queue_id": active.get("gameQueueConfigId"),
                    }
                )
                _watch_cache = (time.monotonic(), result)
                return result
        except RiotAPIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.get("/api/scan")
async def scan_live(
    role: str = Query(default="jungle", pattern="^(jungle|support)$"),
    game_name: str | None = Query(default=None),
    tag_line: str | None = Query(default=None),
) -> dict[str, Any]:
    cfg = load_config()
    cache_key = f"{(game_name or cfg.riot_game_name).lower()}#{(tag_line or cfg.riot_tag_line).lower()}"
    async with _scan_lock:
        # Reuse recent live scan for the same game (makes switching JG/SUP or opening 2 tabs instant & 0 API calls!)
        cached_entry = _live_brief_cache.get(cache_key)
        if cached_entry is not None and (time.monotonic() - cached_entry[0]) < 300.0:
            prev = cached_entry[1]
            # Verify whether the game ID still matches current active game if watch cache exists
            cur_gid = _watch_cache[1].get("game_id") if _watch_cache else None
            prev_gid = prev.get("meta", {}).get("game_id")
            if not cur_gid or cur_gid == prev_gid:
                all_scored = [*(prev.get("allies") or []), *(prev.get("enemies") or [])]
                return build_tactical_brief(all_scored, viewer_role=role, meta=prev.get("meta"))

        try:
            brief = await analyze_live_game(
                cfg,
                cache,
                ddragon,
                viewer_role=role,
                game_name_override=game_name,
                tag_line_override=tag_line,
            )
            _live_brief_cache[cache_key] = (time.monotonic(), brief)
            return brief
        except RiotAPIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/cache/clear")
async def clear_cache() -> dict[str, Any]:
    global _watch_cache
    _watch_cache = None
    _live_brief_cache.clear()
    cache.clear_matches()
    return {"ok": True, "cache": cache.stats()}
