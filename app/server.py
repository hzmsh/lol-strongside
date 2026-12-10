"""FastAPI local backend for lol-strongside."""

from __future__ import annotations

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

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="lol-strongside", version=__version__)
cache = LocalCache()
ddragon = DataDragon(cache)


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
    if payload.riot_api_key and payload.riot_api_key.strip():
        # Riot encrypts PUUIDs per API key/product; clear cached account PUUIDs when key changes
        cache.clear_accounts()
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
    cfg = load_config()
    if not cfg.has_api_key:
        raise HTTPException(status_code=401, detail="尚未配置 Riot API Key，无法开启自动监听。")
    if not cfg.riot_game_name or not cfg.riot_tag_line:
        raise HTTPException(status_code=400, detail="请先在设置中填写你的 Riot ID。")

    try:
        async with RiotAPIClient(cfg, cache) as client:
            account = await client.get_account_by_riot_id(cfg.riot_game_name, cfg.riot_tag_line)
            active = await client.get_active_game(account["puuid"])
            if active is None:
                return {"in_game": False, "game_id": None}
            return {
                "in_game": True,
                "game_id": str(active.get("gameId", "")),
                "queue_id": active.get("gameQueueConfigId"),
            }
    except RiotAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.get("/api/scan")
async def scan_live(
    role: str = Query(default="jungle", pattern="^(jungle|support)$"),
    game_name: str | None = Query(default=None),
    tag_line: str | None = Query(default=None),
) -> dict[str, Any]:
    cfg = load_config()
    try:
        return await analyze_live_game(
            cfg,
            cache,
            ddragon,
            viewer_role=role,
            game_name_override=game_name,
            tag_line_override=tag_line,
        )
    except RiotAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/cache/clear")
async def clear_cache() -> dict[str, Any]:
    cache.clear_matches()
    return {"ok": True, "cache": cache.stats()}
