"""Unit & API integration tests for lol-strongside."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.cache import LocalCache
from app.ddragon import DataDragon
from app.mock_data import generate_demo_brief
from app.scoring import (
    bayesian_wr,
    exp_time_weight,
    mastery_to_score,
    smooth_score,
)
from app.server import app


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
    assert top_allies[0]["scores"]["ally_assist"] > 65.0
    assert top_allies[1]["display_name"] == "BladeMaster"

    # Top enemies to block should be Syndra (DarkSphere#NA1) and Lee Sin (KickGod#NA1)
    top_enemies = brief["top_enemies_to_block"]
    assert len(top_enemies) == 2
    enemy_names = {p["display_name"] for p in top_enemies}
    assert "DarkSphere" in enemy_names
    assert "KickGod" in enemy_names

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
