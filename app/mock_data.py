"""Realistic offline demo/mock match generator for testing without a Riot API key."""

from __future__ import annotations

import time
from typing import Any

from app.ddragon import DataDragon
from app.scoring import (
    RawPlayerInput,
    build_tactical_brief,
    detect_duos,
    extract_player_match_features,
    infer_team_roles,
    score_player,
)


def _make_match(
    match_id: str,
    puuid: str,
    role: str,
    champ_id: int,
    *,
    win: bool,
    age_hours: float,
    kills: int,
    deaths: int,
    assists: int,
    gpm: float,
    dpm: float,
    cspm: float,
    vspm: float,
    opp_gpm: float,
    opp_dpm: float,
    opp_cspm: float,
    opp_vspm: float,
    opp_deaths: int,
    dmg_share: float,
    kp: float,
    solo_kills: int = 1,
) -> dict[str, Any]:
    now_ms = time.time() * 1000.0
    dur_min = 30.0
    dur_sec = int(dur_min * 60)
    end_ts = int(now_ms - age_hours * 3_600_000.0)

    player_gold = int(gpm * dur_min)
    player_dmg = int(dpm * dur_min)
    opp_gold = int(opp_gpm * dur_min)
    opp_dmg = int(opp_dpm * dur_min)
    team_dmg = int(player_dmg / max(dmg_share, 0.05))
    rem_dmg = max(1000, (team_dmg - player_dmg) // 4)

    participants: list[dict[str, Any]] = [
        {
            "puuid": puuid,
            "teamId": 100,
            "teamPosition": role,
            "championId": champ_id,
            "win": win,
            "kills": kills,
            "deaths": deaths,
            "assists": assists,
            "goldEarned": player_gold,
            "totalDamageDealtToChampions": player_dmg,
            "totalMinionsKilled": int(cspm * dur_min),
            "neutralMinionsKilled": 0,
            "visionScore": int(vspm * dur_min),
            "challenges": {
                "killParticipation": kp,
                "teamDamagePercentage": dmg_share,
                "soloKills": solo_kills,
            },
        },
        {
            "puuid": f"opp-{match_id}",
            "teamId": 200,
            "teamPosition": role,
            "championId": 103,
            "win": not win,
            "kills": max(1, deaths),
            "deaths": opp_deaths,
            "assists": 4,
            "goldEarned": opp_gold,
            "totalDamageDealtToChampions": opp_dmg,
            "totalMinionsKilled": int(opp_cspm * dur_min),
            "neutralMinionsKilled": 0,
            "visionScore": int(opp_vspm * dur_min),
            "challenges": {
                "killParticipation": 0.48,
                "teamDamagePercentage": 0.21,
                "soloKills": 0,
            },
        },
    ]

    # Add dummy teammates so team totals are realistic
    for idx in range(4):
        participants.append(
            {
                "puuid": f"mate-{idx}-{match_id}",
                "teamId": 100,
                "teamPosition": "",
                "championId": 1,
                "win": win,
                "kills": 4,
                "deaths": 5,
                "assists": 6,
                "goldEarned": 10500,
                "totalDamageDealtToChampions": rem_dmg,
                "totalMinionsKilled": 140,
                "neutralMinionsKilled": 0,
                "visionScore": 22,
                "challenges": {},
            }
        )

    return {
        "metadata": {"matchId": match_id},
        "info": {
            "gameDuration": dur_sec,
            "gameEndTimestamp": end_ts,
            "queueId": 420,
            "participants": participants,
        },
    }


def _build_series(
    prefix: str,
    puuid: str,
    role: str,
    champ_id: int,
    results: list[bool],
    *,
    profile: str,
    shared_ids: list[str] | None = None,
    off_role: str | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    match_ids: list[str] = []
    matches: list[dict[str, Any]] = []
    ages = [0.8, 1.8, 3.2, 18.0, 26.0, 44.0, 70.0]

    for idx, win in enumerate(results):
        mid = shared_ids[idx] if (shared_ids and idx < len(shared_ids)) else f"NA1_DEMO_{prefix}_{idx}"
        match_ids.append(mid)
        r_use = off_role if (off_role and idx < len(results) - 1) else role

        if profile == "carry":
            m = _make_match(
                mid, puuid, r_use, champ_id, win=win, age_hours=ages[idx % len(ages)],
                kills=9 if win else 5, deaths=3 if win else 4, assists=8,
                gpm=465, dpm=890, cspm=8.4, vspm=0.95,
                opp_gpm=380, opp_dpm=620, opp_cspm=7.1, opp_vspm=0.75, opp_deaths=6,
                dmg_share=0.31, kp=0.66, solo_kills=2,
            )
        elif profile == "strong":
            m = _make_match(
                mid, puuid, r_use, champ_id, win=win, age_hours=ages[idx % len(ages)],
                kills=7 if win else 4, deaths=3 if win else 5, assists=7,
                gpm=435, dpm=760, cspm=7.8, vspm=0.88,
                opp_gpm=390, opp_dpm=660, opp_cspm=7.2, opp_vspm=0.75, opp_deaths=5,
                dmg_share=0.26, kp=0.61, solo_kills=1,
            )
        elif profile == "tilted":
            m = _make_match(
                mid, puuid, r_use, champ_id, win=win, age_hours=ages[idx % len(ages)],
                kills=2, deaths=8 if not win else 5, assists=3,
                gpm=335, dpm=490, cspm=5.9, vspm=0.38,
                opp_gpm=440, opp_dpm=760, opp_cspm=7.5, opp_vspm=0.82, opp_deaths=2,
                dmg_share=0.16, kp=0.37, solo_kills=0,
            )
        elif profile == "support_good":
            m = _make_match(
                mid, puuid, r_use, champ_id, win=win, age_hours=ages[idx % len(ages)],
                kills=2, deaths=3, assists=16,
                gpm=290, dpm=320, cspm=1.1, vspm=2.15,
                opp_gpm=270, opp_dpm=290, opp_cspm=1.0, opp_vspm=1.45, opp_deaths=6,
                dmg_share=0.11, kp=0.72, solo_kills=0,
            )
        else:  # average
            m = _make_match(
                mid, puuid, r_use, champ_id, win=win, age_hours=ages[idx % len(ages)],
                kills=5, deaths=5, assists=6,
                gpm=395, dpm=640, cspm=6.9, vspm=0.72,
                opp_gpm=395, opp_dpm=635, opp_cspm=6.9, opp_vspm=0.72, opp_deaths=5,
                dmg_share=0.21, kp=0.52, solo_kills=0,
            )
        matches.append(m)
    return match_ids, matches


async def generate_demo_brief(ddragon: DataDragon, viewer_role: str = "jungle") -> dict[str, Any]:
    """Generates a realistic 10-player NA1 Emerald/Diamond Ranked Solo/Duo demo brief."""
    await ddragon.ensure_loaded()

    # Shared match IDs to demonstrate Enemy Mid + JG Duo detection!
    enemy_duo_mids = ["NA1_DEMO_ENEMY_DUO_1", "NA1_DEMO_ENEMY_DUO_2", "NA1_DEMO_ENEMY_DUO_3"]

    # Champion IDs:
    # Allies (Blue 100): Renekton(58), Vi(254), Ahri(103), Jinx(222), Nautilus(111)
    # Enemies (Red 200): Darius(122), LeeSin(64), Syndra(134), Caitlyn(51), Lux(99)
    self_role = "UTILITY" if viewer_role == "support" else "JUNGLE"

    specs = [
        # --- ALLIES (Team 100) ---
        ("ally_top", "BladeMaster#NA1", 100, True, self_role == "TOP", 58, 4, 12,
         {"tier": "EMERALD", "rank": "II", "leaguePoints": 64, "wins": 58, "losses": 44},
         {"championLevel": 14, "championPoints": 145000},
         "TOP", [True, True, False, True, False, True, False], "strong", None, None),

        ("ally_jg", "You#NA1", 100, True, self_role == "JUNGLE", 254, 4, 11,
         {"tier": "EMERALD", "rank": "II", "leaguePoints": 48, "wins": 49, "losses": 43},
         {"championLevel": 10, "championPoints": 68000},
         "JUNGLE", [True, False, True, True, False, True, False], "average", None, None),

        ("ally_mid", "FoxSpirit#NA1", 100, True, self_role == "MIDDLE", 103, 4, 14,
         {"tier": "EMERALD", "rank": "III", "leaguePoints": 22, "wins": 41, "losses": 48},
         {"championLevel": 4, "championPoints": 3200},
         "MIDDLE", [False, False, True, False, True, False, False], "tilted", None, "BOTTOM"),

        ("ally_adc", "HyperJinx#NA1", 100, True, self_role == "BOTTOM", 222, 4, 21,
         {"tier": "EMERALD", "rank": "I", "leaguePoints": 81, "wins": 74, "losses": 46},
         {"championLevel": 22, "championPoints": 285000},
         "BOTTOM", [True, True, True, True, False, True, True], "carry", None, None),

        ("ally_sup", "You#NA1" if self_role == "UTILITY" else "HookCity#NA1", 100, True, self_role == "UTILITY", 111, 4, 14,
         {"tier": "EMERALD", "rank": "II", "leaguePoints": 55, "wins": 54, "losses": 47},
         {"championLevel": 12, "championPoints": 92000},
         "UTILITY", [True, False, False, True, False, True, True], "support_good", None, None),

        # --- ENEMIES (Team 200) ---
        ("enemy_top", "NoxusTilt#NA1", 200, False, False, 122, 6, 14,  # Ghost + Ignite, NO FLASH!
         {"tier": "EMERALD", "rank": "III", "leaguePoints": 11, "wins": 38, "losses": 50},
         {"championLevel": 3, "championPoints": 2800},
         "TOP", [False, False, False, False, True, False, False], "tilted", None, "JUNGLE"),

        ("enemy_jg", "KickGod#NA1", 200, False, False, 64, 4, 11,
         {"tier": "EMERALD", "rank": "I", "leaguePoints": 72, "wins": 63, "losses": 42},
         {"championLevel": 19, "championPoints": 210000},
         "JUNGLE", [True, True, True, False, True, True, False], "strong", enemy_duo_mids, None),

        ("enemy_mid", "DarkSphere#NA1", 200, False, False, 134, 4, 12,
         {"tier": "DIAMOND", "rank": "IV", "leaguePoints": 35, "wins": 68, "losses": 39},
         {"championLevel": 24, "championPoints": 340000},
         "MIDDLE", [True, True, True, True, True, False, True], "carry", enemy_duo_mids, None),

        ("enemy_adc", "Headshot99#NA1", 200, False, False, 51, 4, 7,
         {"tier": "EMERALD", "rank": "II", "leaguePoints": 40, "wins": 52, "losses": 51},
         {"championLevel": 9, "championPoints": 54000},
         "BOTTOM", [False, False, False, True, False, True, False], "tilted", None, None),

        ("enemy_sup", "LaserBeam#NA1", 200, False, False, 99, 4, 14,
         {"tier": "EMERALD", "rank": "III", "leaguePoints": 18, "wins": 45, "losses": 49},
         {"championLevel": 6, "championPoints": 19000},
         "UTILITY", [False, True, False, False, True, False, True], "average", None, None),
    ]

    raw_players: list[RawPlayerInput] = []
    for (
        puuid, riot_id, team_id, is_ally, is_self, champ_id, s1, s2,
        solo, mastery, role, results, prof, shared, off_role
    ) in specs:
        mids, matches = _build_series(
            puuid, puuid, role, champ_id, results,
            profile=prof, shared_ids=shared, off_role=off_role,
        )
        raw_players.append(
            RawPlayerInput(
                puuid=puuid,
                riot_id=riot_id,
                team_id=team_id,
                is_ally=is_ally,
                is_self=is_self,
                champion_id=champ_id,
                spell1_id=s1,
                spell2_id=s2,
                ranked_solo=solo,
                mastery=mastery,
                match_ids=mids,
                matches=matches,
            )
        )

    perfs_by_puuid = {
        p.puuid: extract_player_match_features(p.puuid, p.matches) for p in raw_players
    }
    ally_roles = infer_team_roles([p for p in raw_players if p.is_ally], perfs_by_puuid, ddragon)
    enemy_roles = infer_team_roles([p for p in raw_players if not p.is_ally], perfs_by_puuid, ddragon)
    all_roles = {**ally_roles, **enemy_roles}
    duos = detect_duos(raw_players)

    scored = [
        score_player(p, all_roles.get(p.puuid, "MIDDLE"), perfs_by_puuid[p.puuid], duos[p.puuid], ddragon)
        for p in raw_players
    ]

    meta = {
        "mode": "demo",
        "platform": "NA1",
        "queue_name": "单双排（离线演示对局）",
        "game_id": "DEMO-2026-001",
        "elapsed_sec": 0.12,
        "api_requests": 0,
        "cache_hits": 0,
        "ddragon_version": ddragon.version,
        "scanned_at": time.strftime("%H:%M:%S"),
    }
    return build_tactical_brief(scored, viewer_role=viewer_role, meta=meta)
