"""Riot Data Dragon helper: champion names (CN + EN), icons, classes, and summoner spells."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from app.cache import LocalCache

DDRAGON_BASE = "https://ddragon.leagueoflegends.com"

# Static fallback for summoner spells (always available offline)
SPELL_MAP: dict[int, dict[str, str]] = {
    1: {"id": "SummonerBoost", "en": "Cleanse", "cn": "净化"},
    3: {"id": "SummonerExhaust", "en": "Exhaust", "cn": "虚弱"},
    4: {"id": "SummonerFlash", "en": "Flash", "cn": "闪现"},
    6: {"id": "SummonerHaste", "en": "Ghost", "cn": "疾跑"},
    7: {"id": "SummonerHeal", "en": "Heal", "cn": "治疗"},
    11: {"id": "SummonerSmite", "en": "Smite", "cn": "惩戒"},
    12: {"id": "SummonerTeleport", "en": "Teleport", "cn": "传送"},
    14: {"id": "SummonerDot", "en": "Ignite", "cn": "引燃"},
    21: {"id": "SummonerBarrier", "en": "Barrier", "cn": "屏障"},
    32: {"id": "SummonerSnowball", "en": "Mark", "cn": "雪球"},
}


@dataclass
class ChampionInfo:
    champ_id: int
    key: str  # e.g. "LeeSin"
    en_name: str  # e.g. "Lee Sin"
    cn_name: str  # e.g. "盲僧"
    cn_title: str  # e.g. "李青"
    tags: list[str]  # e.g. ["Fighter", "Assassin"]
    icon_url: str


class DataDragon:
    """Loads and caches Data Dragon metadata (bilingual CN + EN)."""

    def __init__(self, cache: LocalCache) -> None:
        self.cache = cache
        self._version: str = "15.1.1"
        self._champions: dict[int, ChampionInfo] = {}
        self._loaded: bool = False

    @property
    def version(self) -> str:
        return self._version

    async def ensure_loaded(self) -> None:
        if self._loaded:
            return

        cached = self.cache.get_kv("ddragon_champions_v2")
        if cached:
            self._hydrate(cached)
            return

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                versions_resp = await client.get(f"{DDRAGON_BASE}/api/versions.json")
                versions_resp.raise_for_status()
                version = versions_resp.json()[0]

                en_resp = await client.get(f"{DDRAGON_BASE}/cdn/{version}/data/en_US/champion.json")
                en_resp.raise_for_status()
                en_data = en_resp.json()["data"]

                cn_resp = await client.get(f"{DDRAGON_BASE}/cdn/{version}/data/zh_CN/champion.json")
                cn_resp.raise_for_status()
                cn_data = cn_resp.json()["data"]

            bundle: dict[str, Any] = {"version": version, "champions": {}}
            for champ_key, info in en_data.items():
                cid = int(info["key"])
                cn_info = cn_data.get(champ_key, {})
                bundle["champions"][str(cid)] = {
                    "key": champ_key,
                    "en_name": info.get("name", champ_key),
                    "cn_name": cn_info.get("name", info.get("name", champ_key)),
                    "cn_title": cn_info.get("title", ""),
                    "tags": info.get("tags", []),
                }

            self.cache.set_kv("ddragon_champions_v2", bundle, ttl_sec=86400)
            self._hydrate(bundle)
        except Exception:
            # Graceful fallback if offline
            self._loaded = True

    def _hydrate(self, bundle: dict[str, Any]) -> None:
        self._version = bundle.get("version", self._version)
        champs: dict[int, ChampionInfo] = {}
        for cid_str, item in bundle.get("champions", {}).items():
            cid = int(cid_str)
            key = item["key"]
            champs[cid] = ChampionInfo(
                champ_id=cid,
                key=key,
                en_name=item["en_name"],
                cn_name=item.get("cn_name", item["en_name"]),
                cn_title=item.get("cn_title", ""),
                tags=item.get("tags", []),
                icon_url=f"{DDRAGON_BASE}/cdn/{self._version}/img/champion/{key}.png",
            )
        self._champions = champs
        self._loaded = True

    def get_champion(self, champ_id: int) -> ChampionInfo:
        if champ_id in self._champions:
            return self._champions[champ_id]
        return ChampionInfo(
            champ_id=champ_id,
            key=f"Champion{champ_id}",
            en_name=f"Champion #{champ_id}",
            cn_name=f"英雄#{champ_id}",
            cn_title="",
            tags=[],
            icon_url="",
        )

    def get_spell(self, spell_id: int) -> dict[str, str]:
        base = SPELL_MAP.get(spell_id, {"id": "SummonerFlash", "en": f"Spell{spell_id}", "cn": f"技能{spell_id}"})
        return {
            **base,
            "icon_url": f"{DDRAGON_BASE}/cdn/{self._version}/img/spell/{base['id']}.png",
        }
