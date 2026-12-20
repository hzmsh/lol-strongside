"""Live match orchestrator: fetches active game + 9 players' stats via official Riot API."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.cache import LocalCache
from app.config import AppConfig
from app.ddragon import DataDragon
from app.riot_client import RiotAPIClient, RiotAPIError
from app.scoring import (
    RawPlayerInput,
    build_tactical_brief,
    detect_duos,
    extract_player_match_features,
    infer_team_roles,
    score_player,
)

QUEUE_NAMES: dict[int, str] = {
    420: "单双排 (Ranked Solo/Duo)",
    440: "灵活组排 (Ranked Flex)",
    400: "匹配征召 (Normal Draft)",
    430: "匹配自选 (Normal Blind)",
    490: "快速匹配 (Quickplay)",
    450: "极地大乱斗 (ARAM)",
}


async def analyze_live_game(
    config: AppConfig,
    cache: LocalCache,
    ddragon: DataDragon,
    *,
    viewer_role: str | None = None,
    game_name_override: str | None = None,
    tag_line_override: str | None = None,
) -> dict[str, Any]:
    """Runs a full 100% official-API pre-game scan for the user's currently active match."""
    t0 = time.perf_counter()

    if not config.has_api_key:
        raise RiotAPIError(
            401,
            "尚未配置 Riot API Key。请点击右上角「设置」填入免费 API Key，或点击「离线演示」先体验效果。",
        )

    game_name = (game_name_override or config.riot_game_name).strip()
    tag_line = (tag_line_override or config.riot_tag_line).strip().lstrip("#")
    if not game_name or not tag_line:
        raise RiotAPIError(400, "请先在「设置」中填写你的美服 Riot ID（游戏名 + #标签，例如 Faker#NA1）。")

    role_mode = (viewer_role or config.default_role).lower()
    if role_mode not in ("jungle", "support"):
        role_mode = "jungle"

    await ddragon.ensure_loaded()

    async with RiotAPIClient(config, cache) as client:
        # 1. Resolve your own PUUID (cached locally after first lookup)
        account = await client.get_account_by_riot_id(game_name, tag_line)
        my_puuid = account["puuid"]

        # 2. Check spectator-v5 for active game (loading screen or in-game)
        active = await client.get_active_game(my_puuid)
        if active is None:
            raise RiotAPIError(
                404,
                f"账号 {game_name}#{tag_line} 当前未在游戏中（请进入加载界面后重试，或开启「自动监听」）。",
            )

        participants = active.get("participants", [])
        me = next((p for p in participants if p.get("puuid") == my_puuid), None)
        my_team_id = me.get("teamId", 100) if me else 100

        # Build initial raw inputs
        raw_players: list[RawPlayerInput] = []
        for p in participants:
            puuid = p.get("puuid") or ""
            riot_id = p.get("riotId") or p.get("summonerName") or "Unknown"
            raw_players.append(
                RawPlayerInput(
                    puuid=puuid,
                    riot_id=riot_id,
                    team_id=int(p.get("teamId", 100)),
                    is_ally=int(p.get("teamId", 100)) == my_team_id,
                    is_self=puuid == my_puuid,
                    champion_id=int(p.get("championId", 0)),
                    spell1_id=int(p.get("spell1Id", 4)),
                    spell2_id=int(p.get("spell2Id", 4)),
                )
            )

        # 3. Fetch rank + current champion mastery + ranked match IDs for ALL 10 players (including self)
        # Note: platform (na1) and regional (americas) each have separate 100 req / 2 min limits,
        # and your own recent matches are quickly cached locally in SQLite.
        targets = [p for p in raw_players if p.puuid]
        sem = asyncio.Semaphore(8)

        async def fetch_player_meta(player: RawPlayerInput) -> None:
            async with sem:
                entries, mastery, match_ids = await asyncio.gather(
                    client.get_ranked_entries(player.puuid),
                    client.get_champion_mastery(player.puuid, player.champion_id),
                    client.get_match_ids(player.puuid, queue=420, count=config.matches_per_player),
                    return_exceptions=True,
                )
                if isinstance(entries, list):
                    player.ranked_solo = next(
                        (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                        entries[0] if entries else None,
                    )
                if isinstance(mastery, dict):
                    player.mastery = mastery
                if isinstance(match_ids, list):
                    if not match_ids:
                        # Ranked-only fallback: if player has 0 Solo/Duo games, check Ranked Flex (440) only — NEVER ARAM/Normal
                        try:
                            fallback_ids = await client.get_match_ids(
                                player.puuid, queue=440, count=config.matches_per_player
                            )
                            match_ids = fallback_ids
                        except Exception:
                            match_ids = []
                    player.match_ids = match_ids

        await asyncio.gather(*(fetch_player_meta(p) for p in targets))

        # 4. Deduplicate match IDs and fetch match details cleanly inside remaining 2-min budget
        # Interleave round-robin across all 9 players so every player gets fair match coverage first!
        ordered_unique_mids: list[str] = []
        seen_mids: set[str] = set()
        for round_idx in range(config.matches_per_player):
            for p in targets:
                if round_idx < len(p.match_ids):
                    mid = p.match_ids[round_idx]
                    if mid not in seen_mids:
                        seen_mids.add(mid)
                        ordered_unique_mids.append(mid)

        # Pull cached matches for free first; budget uncached matches against remaining 2-min allowance
        matches_by_id: dict[str, dict[str, Any]] = {}
        uncached_mids: list[str] = []
        for mid in ordered_unique_mids:
            cached = cache.get_match(mid)
            if cached is not None:
                client.cache_hits += 1
                matches_by_id[mid] = cached
            else:
                uncached_mids.append(mid)

        budget = max(18, client.limiter.remaining_long_budget() - 2)
        mids_to_fetch = uncached_mids[:budget]

        async def fetch_one_match(mid: str) -> None:
            async with sem:
                detail = await client.get_match_detail(mid)
                if detail is not None:
                    matches_by_id[mid] = detail

        await asyncio.gather(*(fetch_one_match(mid) for mid in mids_to_fetch), return_exceptions=True)

        # Attach matches back to each player
        for p in targets:
            p.matches = [matches_by_id[mid] for mid in p.match_ids if mid in matches_by_id]

        # 5. Extract features, infer optimal 5-slot roles, detect duos, and score
        perfs_by_puuid = {
            p.puuid: extract_player_match_features(p.puuid, p.matches) for p in raw_players
        }
        ally_roles = infer_team_roles([p for p in raw_players if p.is_ally], perfs_by_puuid, ddragon)
        enemy_roles = infer_team_roles([p for p in raw_players if not p.is_ally], perfs_by_puuid, ddragon)
        all_roles = {**ally_roles, **enemy_roles}
        duos = detect_duos(raw_players)

        scored = [
            score_player(
                p,
                all_roles.get(p.puuid, "MIDDLE"),
                perfs_by_puuid[p.puuid],
                duos.get(p.puuid, []),
                ddragon,
            )
            for p in raw_players
        ]

        queue_id = int(active.get("gameQueueConfigId", 0))
        elapsed = round(time.perf_counter() - t0, 2)
        meta = {
            "mode": "live",
            "platform": config.riot_platform.upper(),
            "queue_name": QUEUE_NAMES.get(queue_id, f"队列 #{queue_id}"),
            "game_id": str(active.get("gameId", "")),
            "elapsed_sec": elapsed,
            "api_requests": client.requests_made,
            "cache_hits": client.cache_hits,
            "ddragon_version": ddragon.version,
            "scanned_at": time.strftime("%H:%M:%S"),
        }
        return build_tactical_brief(scored, viewer_role=role_mode, meta=meta)
