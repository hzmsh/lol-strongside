"""Strict point-in-time (zero-leakage) historical backtest for lol-strongside.

Evaluates how accurately S/A/B/C tiers and team ratings predict actual Ranked Solo/Duo
outcomes using ONLY matches that finished strictly BEFORE each target game started
(gameEndTimestamp < target.gameCreation), with exponential time decay computed at
now_ms = target.gameCreation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from collections import Counter, defaultdict
from typing import Any

from app.cache import LocalCache
from app.config import DB_PATH, load_config
from app.ddragon import DataDragon
from app.riot_client import RiotAPIClient
from app.scoring import (
    TIER_ORDER,
    RawPlayerInput,
    _normalize_role,
    detect_duos,
    extract_player_match_features,
    score_player,
)


async def run_backtest(limit_recent: int = 20, prior_window: int = 10, fetch_missing: bool = False) -> None:
    cfg = load_config()
    cache = LocalCache()
    dd = DataDragon(cache)
    await dd.ensure_loaded()

    async with RiotAPIClient(cfg, cache) as cli:
        acc = await cli.get_account_by_riot_id(cfg.riot_game_name, cfg.riot_tag_line)
        my_puuid = acc["puuid"]
        recent_mids = await cli.get_match_ids(my_puuid, queue=420, count=limit_recent)
        for mid in recent_mids:
            if cache.get_match(mid) is None:
                await cli.get_match_detail(mid)

    # Index all cached Ranked Solo/Duo non-remake matches locally
    conn = sqlite3.connect(str(DB_PATH))
    by_puuid: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    all_matches: dict[str, dict[str, Any]] = {}

    for mid, raw in conn.execute("SELECT match_id, payload FROM matches"):
        data = json.loads(raw)
        info = data.get("info", {})
        if info.get("queueId") != 420 or info.get("gameDuration", 0) < 300:
            continue
        all_matches[mid] = data
        ts = float(info.get("gameCreation", 0))
        end_ts = float(info.get("gameEndTimestamp") or (ts + info.get("gameDuration", 0) * 1000.0))
        for p in info.get("participants", []):
            by_puuid[p["puuid"]].append((ts, end_ts, mid))
    conn.close()

    for puuid in by_puuid:
        by_puuid[puuid].sort(key=lambda x: x[0], reverse=True)

    # Optional: check if any of the target games have participants with <5 cached prior games
    if fetch_missing:
        async with RiotAPIClient(cfg, cache) as cli:
            for mid in recent_mids:
                m = all_matches.get(mid)
                if not m:
                    continue
                t_g = float(m["info"]["gameCreation"])
                end_sec = int(t_g / 1000.0) - 1
                for p in m["info"]["participants"]:
                    puuid = p["puuid"]
                    prior = [x for x in by_puuid[puuid] if x[1] < t_g and x[2] != mid]
                    if len(prior) >= 7:
                        continue
                    url = f"{cli.regional_url}/lol/match/v5/matches/by-puuid/{puuid}/ids"
                    extra_ids = await cli._get(
                        url,
                        params={"queue": 420, "endTime": end_sec, "start": 0, "count": prior_window},
                        allow_404=True,
                    )
                    for emid in (extra_ids or []):
                        if emid == mid or emid in all_matches:
                            continue
                        detail = await cli.get_match_detail(emid)
                        if detail and detail.get("info", {}).get("gameDuration", 0) >= 300:
                            all_matches[emid] = detail
                            einfo = detail["info"]
                            ets = float(einfo.get("gameCreation", 0))
                            eend = float(einfo.get("gameEndTimestamp") or (ets + einfo.get("gameDuration", 0) * 1000.0))
                            for ep in einfo.get("participants", []):
                                by_puuid[ep["puuid"]].append((ets, eend, emid))
            for puuid in by_puuid:
                # Deduplicate & sort newest first
                seen_m: set[str] = set()
                uniq = []
                for item in sorted(by_puuid[puuid], key=lambda x: x[0], reverse=True):
                    if item[2] not in seen_m:
                        seen_m.add(item[2])
                        uniq.append(item)
                by_puuid[puuid] = uniq

    my_all_games = [mid for _, _, mid in by_puuid[my_puuid]]
    print(f"SQLite 已索引单双排对局总数: {len(all_matches)} | 你的有效排位场数: {len(my_all_games)}")

    def evaluate_set(game_ids: list[str], title: str, show_table: bool = False) -> None:
        rows: list[dict[str, Any]] = []
        by_grade: dict[str, list[dict[str, Any]]] = defaultdict(list)
        top2_hits = {"ally_hit": 0, "ally_n": 0, "enemy_hit": 0, "enemy_n": 0}
        for mid in game_ids:
            m = all_matches.get(mid)
            if not m:
                continue
            info = m["info"]
            t_g = float(info["gameCreation"])
            parts = info["participants"]
            me = next((p for p in parts if p["puuid"] == my_puuid), None)
            if not me:
                continue
            my_team = me["teamId"]
            my_win = bool(me["win"])

            scored_ally: list[dict[str, Any]] = []
            scored_enemy: list[dict[str, Any]] = []
            scored_with_actual: list[tuple[dict[str, Any], Any]] = []
            prior_counts: list[int] = []
            raw_inputs: list[RawPlayerInput] = []
            roles_map: dict[str, str] = {}
            perfs_map: dict[str, list[Any]] = {}

            for p in parts:
                puuid = p["puuid"]
                # STRICT POINT-IN-TIME: only matches whose end timestamp < target game's creation timestamp!
                prior_mids = [x[2] for x in by_puuid[puuid] if x[1] < t_g and x[2] != mid][:prior_window]
                prior_counts.append(len(prior_mids))
                prior_matches = [all_matches[pm] for pm in prior_mids]
                raw_inputs.append(
                    RawPlayerInput(
                        puuid=puuid,
                        riot_id=p.get("riotIdGameName", "Player"),
                        team_id=p["teamId"],
                        is_ally=(p["teamId"] == my_team),
                        is_self=(puuid == my_puuid),
                        champion_id=int(p["championId"]),
                        spell1_id=int(p.get("summoner1Id", 4)),
                        spell2_id=int(p.get("summoner2Id", 4)),
                        ranked_solo=None,  # Zero future leakage: never use today's season W/L
                        mastery=None,      # Zero future leakage: never use today's mastery points
                        match_ids=prior_mids,
                        matches=prior_matches,
                    )
                )
                roles_map[puuid] = _normalize_role(p.get("teamPosition") or p.get("individualPosition")) or "MIDDLE"
                perfs_map[puuid] = extract_player_match_features(puuid, prior_matches, now_ms=t_g)

            duos_map = detect_duos(raw_inputs)
            for raw_in in raw_inputs:
                puuid = raw_in.puuid
                sc = score_player(raw_in, roles_map[puuid], perfs_map[puuid], duos_map[puuid], dd)
                actual_list = extract_player_match_features(puuid, [m], now_ms=t_g + 3_600_000)
                if actual_list:
                    scored_with_actual.append((sc, actual_list[0]))
                if raw_in.is_ally:
                    scored_ally.append(sc)
                else:
                    scored_enemy.append(sc)

            avg_prior = sum(prior_counts) / 10.0
            if avg_prior < 5.0:
                continue

            # Record individual next-game outcomes by predicted tier (only for players with >=5 prior games)
            for sc, act in scored_with_actual:
                if sc["recent"]["games_analyzed"] >= 5:
                    by_grade[sc["scores"]["grade"]].append(
                        {
                            "win": act.win,
                            "kda": (act.kills + act.assists) / max(1, act.deaths),
                            "gpm_diff": act.gpm_diff,
                            "dpm_diff": act.dpm_diff,
                            "deaths": act.deaths,
                        }
                    )

            # Check Top-2 carry identification hit rate vs random baseline
            en_pairs = [(sc, act) for sc, act in scored_with_actual if not sc["is_ally"]]
            if len(en_pairs) == 5:
                pred_top2 = sorted(
                    en_pairs,
                    key=lambda x: (TIER_ORDER[x[0]["scores"]["grade"]], x[0]["scores"]["enemy_threat"]),
                    reverse=True,
                )[:2]
                actual_mvp = max(en_pairs, key=lambda x: x[1].dpm + 0.5 * x[1].gpm)
                top2_hits["enemy_n"] += 1
                if actual_mvp[0]["puuid"] in {x[0]["puuid"] for x in pred_top2}:
                    top2_hits["enemy_hit"] += 1

            al_pairs = [(sc, act) for sc, act in scored_with_actual if sc["is_ally"] and not sc["is_self"]]
            if len(al_pairs) == 4:
                pred_top2 = sorted(
                    al_pairs,
                    key=lambda x: (TIER_ORDER[x[0]["scores"]["grade"]], x[0]["scores"]["ally_assist"]),
                    reverse=True,
                )[:2]
                actual_mvp = max(al_pairs, key=lambda x: x[1].dpm + 0.5 * x[1].gpm)
                top2_hits["ally_n"] += 1
                if actual_mvp[0]["puuid"] in {x[0]["puuid"] for x in pred_top2}:
                    top2_hits["ally_hit"] += 1

            a_tiers = Counter(p["scores"]["grade"] for p in scored_ally)
            e_tiers = Counter(p["scores"]["grade"] for p in scored_enemy)
            a_avg = sum(p["scores"]["overall"] for p in scored_ally) / 5.0
            e_avg = sum(p["scores"]["overall"] for p in scored_enemy) / 5.0
            a_lane = sum(p["scores"]["lane_perf"] for p in scored_ally) / 5.0
            e_lane = sum(p["scores"]["lane_perf"] for p in scored_enemy) / 5.0
            a_wr = sum(p["recent"]["raw_wr"] for p in scored_ally) / 5.0
            e_wr = sum(p["recent"]["raw_wr"] for p in scored_enemy) / 5.0
            a_pts = sum(TIER_ORDER[p["scores"]["grade"]] for p in scored_ally)
            e_pts = sum(TIER_ORDER[p["scores"]["grade"]] for p in scored_enemy)
            a_deaths = sum(p["recent"]["avg_deaths_pm"] for p in scored_ally) / 5.0
            e_deaths = sum(p["recent"]["avg_deaths_pm"] for p in scored_enemy) / 5.0
            a_tilt = sum(1 for p in scored_ally if p["recent"]["loss_streak"] >= 3)
            e_tilt = sum(1 for p in scored_enemy if p["recent"]["loss_streak"] >= 3)
            a_fill = sum(1 for p in scored_ally if p["mastery"]["is_autofill"])
            e_fill = sum(1 for p in scored_enemy if p["mastery"]["is_autofill"])
            a_edge = 2.0 * a_tiers["S"] + 1.0 * a_tiers["A"] - 1.0 * a_tilt - 0.5 * a_fill
            e_edge = 2.0 * e_tiers["S"] + 1.0 * e_tiers["A"] - 1.0 * e_tilt - 0.5 * e_fill

            # Also check strictly without self (4v4/4v5 teammate quality)
            a_str = "".join(sorted([p["scores"]["grade"] for p in scored_ally], key=lambda g: -TIER_ORDER[g]))
            e_str = "".join(sorted([p["scores"]["grade"] for p in scored_enemy], key=lambda g: -TIER_ORDER[g]))

            rows.append(
                {
                    "mid": mid,
                    "my_win": my_win,
                    "avg_prior": avg_prior,
                    "a_S": a_tiers["S"],
                    "e_S": e_tiers["S"],
                    "a_SA": a_tiers["S"] + a_tiers["A"],
                    "e_SA": e_tiers["S"] + e_tiers["A"],
                    "a_C": a_tiers["C"],
                    "e_C": e_tiers["C"],
                    "a_pts": a_pts,
                    "e_pts": e_pts,
                    "a_avg": a_avg,
                    "e_avg": e_avg,
                    "a_lane": a_lane,
                    "e_lane": e_lane,
                    "a_wr": a_wr,
                    "e_wr": e_wr,
                    "a_deaths": a_deaths,
                    "e_deaths": e_deaths,
                    "a_tilt": a_tilt,
                    "e_tilt": e_tilt,
                    "edge_diff": a_edge - e_edge,
                    "a_str": a_str,
                    "e_str": e_str,
                }
            )

        mean_prior = sum(r["avg_prior"] for r in rows) / max(1, len(rows))
        wins_total = sum(1 for r in rows if r["my_win"])
        print(f"\n================ {title} (N={len(rows)} 局, 实际胜率 {wins_total}/{len(rows)}={100*wins_total/max(1,len(rows)):.1f}%, 人均前置样本={mean_prior:.1f}场) ================")

        def report(name: str, pred_fn: Any) -> None:
            decided = [(pred_fn(r), r["my_win"]) for r in rows if pred_fn(r) is not None]
            correct = sum(1 for pred, act in decided if pred == act)
            ties = len(rows) - len(decided)
            acc = (100.0 * correct / len(decided)) if decided else 0.0
            print(f"  {name:<36s}: {correct:2d}/{len(decided):2d} ({acc:5.1f}%)  [平局/跳过: {ties}]")

        report("1. S级数量多的一方赢 (S_我 > S_敌)", lambda r: None if r["a_S"] == r["e_S"] else (r["a_S"] > r["e_S"]))
        report("2. (S+A)数量多的一方赢", lambda r: None if r["a_SA"] == r["e_SA"] else (r["a_SA"] > r["e_SA"]))
        report("3. C级数量少的一方赢 (少坑理论)", lambda r: None if r["a_C"] == r["e_C"] else (r["a_C"] < r["e_C"]))
        report("4. 评级总分高的一方赢 (S=3,A=2,B=1,C=0)", lambda r: None if r["a_pts"] == r["e_pts"] else (r["a_pts"] > r["e_pts"]))
        report("5. 全队平均综合分高的一方赢", lambda r: None if abs(r["a_avg"] - r["e_avg"]) < 0.1 else (r["a_avg"] > r["e_avg"]))
        report("6. 全队平均分优势明显 (|分差| >= 5)", lambda r: None if abs(r["a_avg"] - r["e_avg"]) < 5.0 else (r["a_avg"] > r["e_avg"]))
        report("7. 仅看近期胜率均值 (Pure WR)", lambda r: None if abs(r["a_wr"] - r["e_wr"]) < 0.1 else (r["a_wr"] > r["e_wr"]))
        report("8. 仅看对位数据差均值 (Pure Lane Diff)", lambda r: None if abs(r["a_lane"] - r["e_lane"]) < 0.1 else (r["a_lane"] > r["e_lane"]))
        report("9. 仅看场均死亡率更低 (Low Deaths)", lambda r: None if abs(r["a_deaths"] - r["e_deaths"]) < 0.002 else (r["a_deaths"] < r["e_deaths"]))
        report("10. 红温3连败人数更少的一方赢", lambda r: None if r["a_tilt"] == r["e_tilt"] else (r["a_tilt"] < r["e_tilt"]))
        report("11. 综合策略 (2S+A-红温-0.5补位 |差|>=0.5)", lambda r: None if abs(r["edge_diff"]) < 0.5 else (r["edge_diff"] > 0))
        report("12. 综合策略-高置信度 (|差|>=2.5)", lambda r: None if abs(r["edge_diff"]) < 2.5 else (r["edge_diff"] > 0))
        report("13. 综合策略-极高置信度 (|差|>=3.5)", lambda r: None if abs(r["edge_diff"]) < 3.5 else (r["edge_diff"] > 0))

        print("\n  --- 按赛前预测评级统计：该玩家在「本局」的实际表现（零泄露） ---")
        for g in ["S", "A", "B", "C"]:
            arr = by_grade[g]
            if not arr:
                continue
            n = len(arr)
            wr = 100.0 * sum(1 for x in arr if x["win"]) / n
            kda = sum(x["kda"] for x in arr) / n
            gpm = sum(x["gpm_diff"] for x in arr) / n
            dpm = sum(x["dpm_diff"] for x in arr) / n
            dth = sum(x["deaths"] for x in arr) / n
            print(f"    预测 {g} 级 (n={n:3d}): 实际胜率 {wr:5.1f}% | KDA {kda:4.2f} | 金差 {gpm:+5.1f} | 伤差 {dpm:+6.1f} | 场均死 {dth:4.2f}")

        if top2_hits["ally_n"] and top2_hits["enemy_n"]:
            a_rate = 100.0 * top2_hits["ally_hit"] / top2_hits["ally_n"]
            e_rate = 100.0 * top2_hits["enemy_hit"] / top2_hits["enemy_n"]
            print(f"    Top-2 命中本局真实头号Carry率: 我方 {top2_hits['ally_hit']}/{top2_hits['ally_n']} ({a_rate:.1f}%, 随机=50%) | 敌方 {top2_hits['enemy_hit']}/{top2_hits['enemy_n']} ({e_rate:.1f}%, 随机=40%)")

        if show_table:
            print("\n  --- 逐局明细（严格按对局开始前时间戳截断，零未来信息泄露） ---")
            for idx, r in enumerate(rows, 1):
                res = "胜" if r["my_win"] else "负"
                s_tag = "平" if r["a_S"] == r["e_S"] else ("✓" if (r["a_S"] > r["e_S"]) == r["my_win"] else "✗")
                c_tag = "平" if r["a_C"] == r["e_C"] else ("✓" if (r["a_C"] < r["e_C"]) == r["my_win"] else "✗")
                avg_tag = "✓" if (r["a_avg"] > r["e_avg"]) == r["my_win"] else "✗"
                print(
                    f"  #{idx:2d} {r['mid']} [{res}] | 我方 [{r['a_str']}] {r['a_avg']:4.1f} vs 敌方 [{r['e_str']}] {r['e_avg']:4.1f}"
                    f" | S多:{s_tag} | C少:{c_tag} | 均分:{avg_tag}"
                )

    evaluate_set(recent_mids, f"最近 {limit_recent} 场单双排", show_table=True)
    evaluate_set(my_all_games, "SQLite 全部有效历史单双排", show_table=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="lol-strongside 历史对局零泄露回测脚本")
    parser.add_argument("--games", type=int, default=20, help="回测最近多少场单双排（默认 20）")
    parser.add_argument("--prior", type=int, default=10, help="每人向前追溯多少场前置排位（默认 10）")
    parser.add_argument("--fetch-missing", action="store_true", help="联网补齐本地缓存不足的历史前置对局")
    args = parser.parse_args()
    asyncio.run(run_backtest(limit_recent=args.games, prior_window=args.prior, fetch_missing=args.fetch_missing))


if __name__ == "__main__":
    main()
