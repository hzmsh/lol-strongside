"""Unit & API integration tests for lol-strongside."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.cache import LocalCache
from app.ddragon import DataDragon
from app.mock_data import _build_series, generate_demo_brief
from app.scoring import (
    RawPlayerInput,
    apply_lobby_mmr_smurf_check,
    bayesian_wr,
    detect_duos,
    exp_time_weight,
    extract_player_match_features,
    mastery_to_score,
    score_player,
    score_to_tier,
    smooth_score,
)
from app.server import app


def test_mmr_smurf_detection_promotes_low_rank_high_wr_to_s(tmp_path) -> None:
    cache = LocalCache(tmp_path / "mmr.db")
    dd = DataDragon(cache)
    dd._loaded = True
    # 5 Emerald players + 1 Silver player with 65% WR in same lobby -> Silver player flagged MMR Smurf & promoted to S
    players = []
    for i in range(5):
        p = RawPlayerInput(
            puuid=f"em-{i}", riot_id=f"Em{i}#NA1", team_id=100, is_ally=True, is_self=False,
            champion_id=58, spell1_id=4, spell2_id=12,
            ranked_solo={"tier": "EMERALD", "rank": "II", "leaguePoints": 40, "wins": 50, "losses": 50},
            mastery={"championLevel": 7, "championPoints": 30000},
        )
        players.append(score_player(p, "TOP", [], [], dd))
    smurf_in = RawPlayerInput(
        puuid="smurf-1", riot_id="LowRankSmurf#NA1", team_id=200, is_ally=False, is_self=False,
        champion_id=134, spell1_id=4, spell2_id=14,
        ranked_solo={"tier": "SILVER", "rank": "I", "leaguePoints": 75, "wins": 13, "losses": 7},
        mastery={"championLevel": 5, "championPoints": 12000},
    )
    smurf_sc = score_player(smurf_in, "MIDDLE", [], [], dd)
    players.append(smurf_sc)
    apply_lobby_mmr_smurf_check(players)
    assert smurf_sc["rank"]["is_mmr_smurf"] is True
    assert smurf_sc["scores"]["grade"] == "S"


def test_duo_shared_win_loss_tracking() -> None:
    shared_ids = ["NA1_DUO_1", "NA1_DUO_2", "NA1_DUO_3"]
    mids_a, matches_a = _build_series("da", "pa", "JUNGLE", 64, [True, True, False], profile="strong", shared_ids=shared_ids)
    mids_b, matches_b = _build_series("db", "pb", "MIDDLE", 134, [True, True, False], profile="strong", shared_ids=shared_ids)
    pa = RawPlayerInput("pa", "A#NA1", 200, False, False, 64, 4, 11, match_ids=mids_a, matches=matches_a)
    pb = RawPlayerInput("pb", "B#NA1", 200, False, False, 134, 4, 14, match_ids=mids_b, matches=matches_b)
    duos = detect_duos([pa, pb])
    assert len(duos["pa"]) == 1
    assert duos["pa"][0]["shared_games"] == 3
    assert duos["pa"][0]["shared_wins"] == 2
    assert duos["pa"][0]["shared_losses"] == 1


def test_excludes_aram_and_normal_matches() -> None:
    _, matches = _build_series("qtest", "p_q", "MIDDLE", 103, [True, True, True], profile="carry")
    matches[0]["info"]["queueId"] = 450  # ARAM -> must be ignored
    matches[1]["info"]["queueId"] = 400  # Normal Draft -> must be ignored
    matches[2]["info"]["queueId"] = 420  # Ranked Solo/Duo -> kept
    perfs = extract_player_match_features("p_q", matches)
    assert len(perfs) == 1
    assert perfs[0].match_id == matches[2]["metadata"]["matchId"]


def test_recent_winrate_smurf_overrides(tmp_path) -> None:
    cache = LocalCache(tmp_path / "wr.db")
    dd = DataDragon(cache)
    dd._loaded = True

    # 5/7 recent wins (71.4% >= 70%) WITH positive impact -> guaranteed S
    mids_s, matches_s = _build_series("wr_s", "p_s", "TOP", 58, [True, True, True, False, True, False, True], profile="strong")
    p_s = RawPlayerInput(
        puuid="p_s", riot_id="Smurf70#NA1", team_id=100, is_ally=True, is_self=False,
        champion_id=58, spell1_id=4, spell2_id=12,
        ranked_solo={"tier": "GOLD", "rank": "II", "leaguePoints": 50, "wins": 10, "losses": 10},
        mastery={"championLevel": 6, "championPoints": 20000},
        match_ids=mids_s, matches=matches_s,
    )
    res_s = score_player(p_s, "TOP", extract_player_match_features("p_s", matches_s), [], dd)
    assert res_s["scores"]["grade"] == "S"
    assert res_s["scores"]["ally_grade"] == "S"
    assert res_s["scores"]["enemy_grade"] == "S"

    # 5/7 recent wins (71.4%) BUT negative lane ("lucky passenger" getting carried) -> must NOT get S!
    mids_pass, matches_pass = _build_series("wr_p", "p_p", "TOP", 58, [True, True, True, False, True, False, True], profile="tilted")
    p_pass = RawPlayerInput(
        puuid="p_p", riot_id="Passenger70#NA1", team_id=100, is_ally=True, is_self=False,
        champion_id=58, spell1_id=4, spell2_id=12,
        ranked_solo={"tier": "GOLD", "rank": "II", "leaguePoints": 50, "wins": 10, "losses": 10},
        mastery={"championLevel": 6, "championPoints": 20000},
        match_ids=mids_pass, matches=matches_pass,
    )
    res_pass = score_player(p_pass, "TOP", extract_player_match_features("p_p", matches_pass), [], dd)
    assert res_pass["scores"]["grade"] != "S"

    # 4/7 recent wins (57.1% >= 55%) WITH strong econ/damage output -> guaranteed A ("strong carry with good econ")
    mids_a, matches_a = _build_series("wr_a", "p_a", "MIDDLE", 103, [True, False, True, False, True, False, True], profile="strong")
    p_a = RawPlayerInput(
        puuid="p_a", riot_id="CarryEcon#NA1", team_id=100, is_ally=True, is_self=False,
        champion_id=103, spell1_id=4, spell2_id=14,
        ranked_solo={"tier": "GOLD", "rank": "II", "leaguePoints": 50, "wins": 10, "losses": 10},
        mastery={"championLevel": 6, "championPoints": 20000},
        match_ids=mids_a, matches=matches_a,
    )
    res_a = score_player(p_a, "MIDDLE", extract_player_match_features("p_a", matches_a), [], dd)
    assert res_a["scores"]["grade"] == "A"

    # Tiny sample 2/2 (< 5 games) must NOT auto-promote to S
    mids_2, matches_2 = _build_series("wr_2", "p_2", "TOP", 58, [True, True], profile="strong")
    p_2 = RawPlayerInput(
        puuid="p_2", riot_id="Tiny2#NA1", team_id=100, is_ally=True, is_self=False,
        champion_id=58, spell1_id=4, spell2_id=12,
        ranked_solo={"tier": "GOLD", "rank": "II", "leaguePoints": 50, "wins": 5, "losses": 5},
        mastery={"championLevel": 5, "championPoints": 15000},
        match_ids=mids_2, matches=matches_2,
    )
    res_2 = score_player(p_2, "TOP", extract_player_match_features("p_2", matches_2), [], dd)
    assert res_2["scores"]["grade"] != "S"


def test_missing_data_defaults_to_neutral_b_not_c(tmp_path) -> None:
    cache = LocalCache(tmp_path / "neutral.db")
    dd = DataDragon(cache)
    dd._loaded = True
    player = RawPlayerInput(
        puuid="self-empty",
        riot_id="Fresh#NA1",
        team_id=100,
        is_ally=True,
        is_self=True,
        champion_id=254,
        spell1_id=4,
        spell2_id=11,
        ranked_solo=None,
        mastery=None,
        match_ids=[],
        matches=[],
    )
    scored = score_player(player, "JUNGLE", [], [], dd)
    assert scored["scores"]["overall_grade"] == "B"
    assert scored["mastery"]["is_first_time"] is False


def test_score_to_tier_boundaries() -> None:
    assert score_to_tier(92.0, allow_s=True) == "S"
    assert score_to_tier(92.0, allow_s=False) == "A"
    assert score_to_tier(72.0) == "A"
    assert score_to_tier(55.0) == "B"
    assert score_to_tier(32.0) == "C"


def test_bayesian_shrinkage_prevents_small_sample_bias() -> None:
    # A 2-0 player (100% raw WR) must NOT beat a 65-35 player (65% raw WR) after shrinkage
    small_sample = bayesian_wr(2, 2, prior_strength=15.0)
    solid_main = bayesian_wr(65, 100, prior_strength=15.0)
    assert solid_main > small_sample
    assert 0.50 < small_sample < 0.60
    assert 0.60 < solid_main < 0.65


def test_exponential_decay_is_monotonic() -> None:
    w_now = exp_time_weight(0.5)
    w_day = exp_time_weight(24.0)
    w_week = exp_time_weight(168.0)
    assert 1.0 >= w_now > w_day > w_week > 0.0


def test_mastery_curve_bounds_and_order() -> None:
    assert mastery_to_score(0) == 15.0
    assert mastery_to_score(3000) < mastery_to_score(30000) < mastery_to_score(250000)
    assert mastery_to_score(1_000_000) == 100.0


def test_smooth_score_bounds() -> None:
    assert smooth_score(0.0, 100.0) == pytest.approx(50.0)
    assert 95.0 < smooth_score(1000.0, 100.0) <= 100.0
    assert 0.0 <= smooth_score(-1000.0, 100.0) < 5.0


def test_demo_brief_identifies_correct_allies_enemies_duos_and_gank_plan(tmp_path) -> None:
    cache = LocalCache(tmp_path / "test.db")
    dd = DataDragon(cache)
    # Force offline mode for fast deterministic test without hitting network
    dd._loaded = True

    brief = asyncio.run(generate_demo_brief(dd, viewer_role="jungle"))

    # Top ally to assist should be Jinx (HyperJinx#NA1, champId 222) and Renekton (BladeMaster#NA1, champId 58)
    top_allies = brief["top_allies_to_assist"]
    assert len(top_allies) == 2
    assert top_allies[0]["display_name"] == "HyperJinx"
    assert top_allies[0]["scores"]["grade"] == "S"
    assert top_allies[1]["display_name"] == "BladeMaster"
    assert top_allies[1]["scores"]["grade"] == "A"

    # Top enemies to block should be Syndra (DarkSphere#NA1) and Lee Sin (KickGod#NA1)
    top_enemies = brief["top_enemies_to_block"]
    assert len(top_enemies) == 2
    assert top_enemies[0]["display_name"] == "DarkSphere"
    assert top_enemies[0]["scores"]["grade"] == "S"
    enemy_names = {p["display_name"] for p in top_enemies}
    assert "KickGod" in enemy_names

    # Consistency invariant: EVERY player's top-card grade MUST equal their table grade!
    for p in brief["allies"] + brief["enemies"]:
        assert p["scores"]["grade"] == p["scores"]["ally_grade"] == p["scores"]["enemy_grade"] == p["scores"]["overall_grade"]

    # Ordering invariant: top 2 must never be outranked in tier by someone excluded!
    tier_rank = {"C": 0, "B": 1, "A": 2, "S": 3}
    top_ally_min_tier = min(tier_rank[p["scores"]["grade"]] for p in top_allies)
    for other in [p for p in brief["allies"] if not p["is_self"] and p not in top_allies]:
        assert tier_rank[other["scores"]["grade"]] <= top_ally_min_tier
    top_enemy_min_tier = min(tier_rank[p["scores"]["grade"]] for p in top_enemies)
    for other in [p for p in brief["enemies"] if p not in top_enemies]:
        assert tier_rank[other["scores"]["grade"]] <= top_enemy_min_tier

    # Intel bullets should include 2S+A overall score, duos, enemy weak links, ally risks, and lane priority
    labels = [b["label"] for b in brief["intel_bullets"]]
    assert labels[0] == "对局评分"
    assert "双排开黑" in labels
    assert "敌方突破口" in labels
    assert "我方隐患" in labels
    assert "抓人顺位" in labels

    # Verify exact 2S + A arithmetic in match_edge
    me = brief["match_edge"]
    assert me["our_power"] == 2 * me["our_s"] + me["our_a"]
    assert me["enemy_power"] == 2 * me["enemy_s"] + me["enemy_a"]
    assert me["power_diff"] == me["our_power"] - me["enemy_power"]

    # Duo detection should catch Enemy JG + Mid duo
    assert any("双排" in alert for alert in brief["duo_alerts"])
    mid_plan = next(lp for lp in brief["lane_plans"] if lp["lane"] == "MIDDLE")
    assert mid_plan["enemy_jg_duo"] is True

    # Enemy Darius (no flash, 4-loss streak, autofill) should have very high vulnerability
    enemy_top = next(p for p in brief["enemies"] if p["display_name"] == "NoxusTilt")
    assert enemy_top["has_flash"] is False
    assert enemy_top["mastery"]["is_autofill"] is True
    assert enemy_top["scores"]["vulnerability"] >= 70.0

    # Support mode should change headline & perspective cleanly
    sup_brief = asyncio.run(generate_demo_brief(dd, viewer_role="support"))
    assert sup_brief["viewer_role"] == "support"
    assert "辅助开局策略" in sup_brief["headline"]


def test_fastapi_routes() -> None:
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "LOL-STRONGSIDE" in r_root.text

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert "platforms" in r_cfg.json()

    r_demo = client.get("/api/demo?role=jungle")
    assert r_demo.status_code == 200
    body = r_demo.json()
    assert len(body["top_allies_to_assist"]) == 2
    assert len(body["top_enemies_to_block"]) == 2
    assert len(body["lane_plans"]) == 3
