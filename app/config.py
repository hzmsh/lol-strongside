"""Configuration management for lol-strongside."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "strongside_cache.db"

PLATFORM_TO_REGION: dict[str, str] = {
    "na1": "americas",
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
    "euw1": "europe",
    "eun1": "europe",
    "tr1": "europe",
    "ru": "europe",
    "me1": "europe",
    "kr": "asia",
    "jp1": "asia",
    "oc1": "sea",
    "ph2": "sea",
    "sg2": "sea",
    "th2": "sea",
    "tw2": "sea",
    "vn2": "sea",
}

SUPPORTED_PLATFORMS: dict[str, str] = {
    "na1": "美服 (NA1)",
    "euw1": "欧西 (EUW1)",
    "eun1": "欧北 (EUN1)",
    "kr": "韩服 (KR)",
    "jp1": "日服 (JP1)",
    "oc1": "澳服 (OC1)",
    "tw2": "台服 (TW2)",
    "sg2": "新加坡 (SG2)",
    "br1": "巴西 (BR1)",
    "la1": "拉美北 (LA1)",
    "la2": "拉美南 (LA2)",
}


@dataclass
class AppConfig:
    riot_api_key: str = ""
    riot_game_name: str = ""
    riot_tag_line: str = "NA1"
    riot_platform: str = "na1"
    default_role: str = "jungle"
    matches_per_player: int = 7
    app_host: str = "127.0.0.1"
    app_port: int = 8765

    @property
    def regional_routing(self) -> str:
        return PLATFORM_TO_REGION.get(self.riot_platform.lower(), "americas")

    @property
    def has_api_key(self) -> bool:
        key = self.riot_api_key.strip()
        return bool(key) and key != "RGAPI-your-key-here"

    @property
    def masked_api_key(self) -> str:
        key = self.riot_api_key.strip()
        if not key or key == "RGAPI-your-key-here":
            return ""
        if len(key) <= 12:
            return "*" * len(key)
        return f"{key[:10]}...{key[-4:]}"


def load_config() -> AppConfig:
    """Load configuration from .env (preferred) and environment variables."""
    file_vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}

    def get(key: str, default: str) -> str:
        val = file_vals.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
        env_val = os.getenv(key)
        if env_val is not None and env_val.strip() != "":
            return env_val.strip()
        return default

    platform = get("RIOT_PLATFORM", "na1").lower()
    if platform not in PLATFORM_TO_REGION:
        platform = "na1"

    role = get("DEFAULT_ROLE", "jungle").lower()
    if role not in ("jungle", "support"):
        role = "jungle"

    try:
        matches_per_player = max(3, min(10, int(get("MATCHES_PER_PLAYER", "7"))))
    except ValueError:
        matches_per_player = 7

    try:
        app_port = int(get("APP_PORT", "8765"))
    except ValueError:
        app_port = 8765

    return AppConfig(
        riot_api_key=get("RIOT_API_KEY", ""),
        riot_game_name=get("RIOT_GAME_NAME", ""),
        riot_tag_line=get("RIOT_TAG_LINE", "NA1"),
        riot_platform=platform,
        default_role=role,
        matches_per_player=matches_per_player,
        app_host=get("APP_HOST", "127.0.0.1"),
        app_port=app_port,
    )


def save_config(
    *,
    riot_api_key: str | None = None,
    riot_game_name: str | None = None,
    riot_tag_line: str | None = None,
    riot_platform: str | None = None,
    default_role: str | None = None,
    matches_per_player: int | None = None,
) -> AppConfig:
    """Persist user settings safely into local .env (which is gitignored)."""
    current = load_config()

    new_key = current.riot_api_key if riot_api_key is None or riot_api_key == "" else riot_api_key.strip()
    new_game_name = current.riot_game_name if riot_game_name is None else riot_game_name.strip()
    new_tag = current.riot_tag_line if riot_tag_line is None else riot_tag_line.strip().lstrip("#")
    new_platform = (
        current.riot_platform
        if riot_platform is None or riot_platform.lower() not in PLATFORM_TO_REGION
        else riot_platform.lower()
    )
    new_role = (
        current.default_role
        if default_role is None or default_role.lower() not in ("jungle", "support")
        else default_role.lower()
    )
    new_matches = (
        current.matches_per_player
        if matches_per_player is None
        else max(3, min(10, int(matches_per_player)))
    )

    lines = [
        "# lol-strongside 本地配置（已在 .gitignore 中忽略，不会上传 GitHub）",
        f"RIOT_API_KEY={new_key}",
        f"RIOT_GAME_NAME={new_game_name}",
        f"RIOT_TAG_LINE={new_tag}",
        f"RIOT_PLATFORM={new_platform}",
        f"DEFAULT_ROLE={new_role}",
        f"MATCHES_PER_PLAYER={new_matches}",
        f"APP_HOST={current.app_host}",
        f"APP_PORT={current.app_port}",
        "",
    ]
    ENV_PATH.write_text("\n".join(lines), encoding="utf-8")
    return load_config()
