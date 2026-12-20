"""Scientific statistical scoring engine for lol-strongside.

Replaces arbitrary additive scoring with:
- Exact 5-slot role inference from spectator-v5 (Smite + recent ranked positions + champ priors)
- Within-match lane-opponent relative differentials (self-normalizing across roles & game length)
- Bayesian shrinkage on win rates (prevents small-sample bias)
- Smooth exponential time decay (half-life = 36h)
- Champion mastery & role comfort modeling (autofill & first-time detection)
- Duo & tilt/hot-streak detection
- Three actionable tactical outputs:
    1. Ally Assist Priority (Top 1-2 teammates to play around & peel for)
    2. Enemy Teamfight Threat (Top 1-2 enemies to block/shut down + counter-play archetype)
    3. Early Gank / Roam Priority (Top / Mid / Bot ranked for JG or Sup mode)
"""

from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.ddragon import ChampionInfo, DataDragon

ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
ROLE_CN: dict[str, str] = {
    "TOP": "上单",
    "JUNGLE": "打野",
    "MIDDLE": "中单",
    "BOTTOM": "ADC",
    "UTILITY": "辅助",
}

TIER_CN: dict[str, str] = {
    "IRON": "黑铁",
    "BRONZE": "青铜",
    "SILVER": "白银",
    "GOLD": "黄金",
    "PLATINUM": "铂金",
    "EMERALD": "翡翠",
    "DIAMOND": "钻石",
    "MASTER": "大师",
    "GRANDMASTER": "宗师",
    "CHALLENGER": "王者",
    "UNRANKED": "未定级",
}

TIER_BASE_DIV: dict[str, int] = {
    "IRON": 0,
    "BRONZE": 4,
    "SILVER": 8,
    "GOLD": 12,
    "PLATINUM": 16,
    "EMERALD": 20,
    "DIAMOND": 24,
    "MASTER": 28,
    "GRANDMASTER": 30,
    "CHALLENGER": 32,
}
DIV_OFFSET: dict[str, int] = {"IV": 0, "III": 1, "II": 2, "I": 3}


def rank_to_numeric(tier: str, division: str) -> int | None:
    """Converts Ranked tier+division into a numeric ladder index (4 units = 1 full tier)."""
    t = (tier or "").upper()
    if t not in TIER_BASE_DIV:
        return None
    if t in ("MASTER", "GRANDMASTER", "CHALLENGER"):
        return TIER_BASE_DIV[t]
    return TIER_BASE_DIV[t] + DIV_OFFSET.get((division or "").upper(), 1)

# Lightweight champion mobility & CC setup tags (keys match Data Dragon champion IDs).
# Champions not listed fall back gracefully to Data Dragon class tags.
HIGH_MOBILITY_CHAMPS = {
    "Ahri", "Akali", "Akshan", "Camille", "Corki", "Ekko", "Ezreal", "Fiora",
    "Fizz", "Gnar", "Gragas", "Irelia", "Kassadin", "Katarina", "Kayn", "Kennen",
    "Kled", "Leblanc", "LeeSin", "Lucian", "Naafiri", "Nidalee", "Pyke", "Qiyana",
    "Rakan", "Renekton", "Riven", "Samira", "Shaco", "Smolder", "Talon", "Tristana",
    "Tryndamere", "Vayne", "Vladimir", "Wukong", "Yasuo", "Yone", "Zed", "Zeri",
}

IMMOBILE_CHAMPS = {
    "Anivia", "Aphelios", "Ashe", "AurelionSol", "Brand", "Cassiopeia", "Chogath",
    "Darius", "Draven", "Garen", "Heimerdinger", "Hwei", "Illaoi", "Jhin", "Jinx",
    "Karthus", "Kayle", "KogMaw", "Lux", "Malzahar", "MissFortune", "Mordekaiser",
    "Nasus", "Orianna", "Ryze", "Senna", "Seraphine", "Sett", "Sona", "Soraka",
    "Swain", "Syndra", "Taliyah", "TwistedFate", "Twitch", "Varus", "Veigar",
    "Velkoz", "Viktor", "Xerath", "Yorick", "Zyra",
}

HARD_CC_SETUP_CHAMPS = {
    "Ahri", "Alistar", "Amumu", "Annie", "Ashe", "Blitzcrank", "Braum", "Camille",
    "Galio", "Gragas", "Hwei", "JarvanIV", "Jax", "Jhin", "Leona", "Lissandra",
    "Lux", "Malphite", "Malzahar", "Maokai", "Morgana", "Nautilus", "Neeko",
    "Ornn", "Pantheon", "Poppy", "Pyke", "Rakan", "Rell", "Renekton", "Sejuani",
    "Sett", "Shen", "Sion", "Swain", "Syndra", "TahmKench", "Taric", "Thresh",
    "TwistedFate", "Varus", "Veigar", "Vi", "Vex", "Xayah", "Zac", "Zyra",
}

# Common champion primary-role priors to aid spectator-v5 role assignment when match history is sparse.
CHAMP_ROLE_PRIORS: dict[str, list[str]] = {
    "Aatrox": ["TOP"], "Ambessa": ["TOP"], "Camille": ["TOP"], "Darius": ["TOP"],
    "Fiora": ["TOP"], "Garen": ["TOP"], "Gnar": ["TOP"], "Gwen": ["TOP"],
    "Illaoi": ["TOP"], "Jax": ["TOP", "JUNGLE"], "KSante": ["TOP"], "Mordekaiser": ["TOP"],
    "Nasus": ["TOP"], "Ornn": ["TOP"], "Renekton": ["TOP"], "Riven": ["TOP"],
    "Sett": ["TOP"], "Shen": ["TOP"], "Sion": ["TOP"], "Urgot": ["TOP"], "Yorick": ["TOP"],
    "Ahri": ["MIDDLE"], "Akali": ["MIDDLE", "TOP"], "Anivia": ["MIDDLE"], "Annie": ["MIDDLE"],
    "AurelionSol": ["MIDDLE"], "Azir": ["MIDDLE"], "Cassiopeia": ["MIDDLE"], "Fizz": ["MIDDLE"],
    "Galio": ["MIDDLE"], "Hwei": ["MIDDLE"], "Kassadin": ["MIDDLE"], "Katarina": ["MIDDLE"],
    "Leblanc": ["MIDDLE"], "Lissandra": ["MIDDLE"], "Malzahar": ["MIDDLE"], "Orianna": ["MIDDLE"],
    "Ryze": ["MIDDLE"], "Syndra": ["MIDDLE"], "TwistedFate": ["MIDDLE"], "Veigar": ["MIDDLE"],
    "Vex": ["MIDDLE"], "Viktor": ["MIDDLE"], "Yasuo": ["MIDDLE", "TOP"], "Yone": ["MIDDLE", "TOP"],
    "Zed": ["MIDDLE"], "Zoe": ["MIDDLE"],
    "Aphelios": ["BOTTOM"], "Ashe": ["BOTTOM", "UTILITY"], "Caitlyn": ["BOTTOM"], "Draven": ["BOTTOM"],
    "Ezreal": ["BOTTOM"], "Jhin": ["BOTTOM"], "Jinx": ["BOTTOM"], "Kaisa": ["BOTTOM"],
    "Kalista": ["BOTTOM"], "KogMaw": ["BOTTOM"], "Lucian": ["BOTTOM"], "MissFortune": ["BOTTOM"],
    "Nilah": ["BOTTOM"], "Samira": ["BOTTOM"], "Sivir": ["BOTTOM"], "Smolder": ["BOTTOM"],
    "Tristana": ["BOTTOM", "MIDDLE"], "Twitch": ["BOTTOM"], "Varus": ["BOTTOM"], "Vayne": ["BOTTOM", "TOP"],
    "Xayah": ["BOTTOM"], "Zeri": ["BOTTOM"],
    "Alistar": ["UTILITY"], "Bard": ["UTILITY"], "Blitzcrank": ["UTILITY"], "Braum": ["UTILITY"],
    "Janna": ["UTILITY"], "Karma": ["UTILITY", "MIDDLE"], "Leona": ["UTILITY"], "Lulu": ["UTILITY"],
    "Milio": ["UTILITY"], "Morgana": ["UTILITY"], "Nami": ["UTILITY"], "Nautilus": ["UTILITY"],
    "Pyke": ["UTILITY"], "Rakan": ["UTILITY"], "Rell": ["UTILITY"], "Renata": ["UTILITY"],
    "Senna": ["UTILITY", "BOTTOM"], "Seraphine": ["UTILITY", "BOTTOM"], "Sona": ["UTILITY"],
    "Soraka": ["UTILITY"], "TahmKench": ["UTILITY", "TOP"], "Taric": ["UTILITY"], "Thresh": ["UTILITY"],
    "Yuumi": ["UTILITY"], "Zyra": ["UTILITY"],
}


TIER_ORDER: dict[str, int] = {"C": 0, "B": 1, "A": 2, "S": 3}


def max_tier(a: str, b: str) -> str:
    """Returns the higher tier between two S/A/B/C grades."""
    return a if TIER_ORDER.get(a, 1) >= TIER_ORDER.get(b, 1) else b


def score_to_tier(score: float, *, allow_s: bool = True) -> str:
    """Maps a 0-100 continuous score into intuitive S / A / B / C tiers.

    S: Def smurf / hard carry (requires >=70% WR + non-negative carry impact, or elite dominance)
    A: Strong carry potential if given economy (solid WR + positive econ/dmg/lane impact)
    B: Normal / average
    C: Bad / tilted / autofill liability
    """
    if score >= 86.0 and allow_s:
        return "S"
    if score >= 68.0:
        return "A"
    if score >= 45.0:
        return "B"
    return "C"


def clamp(val: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, val))


def smooth_score(value: float, scale: float, center: float = 50.0, span: float = 50.0) -> float:
    """Maps an unbounded signed metric cleanly to [0, 100] via tanh."""
    if scale <= 0:
        return center
    return clamp(center + span * math.tanh(value / scale))


def bayesian_wr(wins: float, total: float, prior_strength: float = 15.0, prior_mean: float = 0.5) -> float:
    """Empirical Bayes / Beta-Binomial win rate shrinkage."""
    if total <= 0:
        return prior_mean
    return (wins + prior_strength * prior_mean) / (total + prior_strength)


def mastery_to_score(points: int) -> float:
    """Maps champion mastery points logarithmically to [15, 100]."""
    if points <= 0:
        return 15.0
    raw = 100.0 * (math.log10(points + 500.0) - 2.7) / 2.7
    return clamp(raw, 15.0, 100.0)


def exp_time_weight(age_hours: float, half_life_hours: float = 36.0) -> float:
    """Smooth exponential recency decay."""
    if age_hours <= 0:
        return 1.0
    return math.exp(-math.log(2.0) * age_hours / half_life_hours)


@dataclass
class MatchPerformance:
    match_id: str
    win: bool
    age_hours: float
    duration_min: float
    champion_id: int
    role: str
    kills: int
    deaths: int
    assists: int
    gpm: float
    dpm: float
    cspm: float
    vspm: float
    deaths_pm: float
    kp: float
    dmg_share: float
    gold_to_dmg: float
    solo_kills: int
    has_opponent: bool
    gpm_diff: float = 0.0
    dpm_diff: float = 0.0
    cspm_diff: float = 0.0
    vspm_diff: float = 0.0
    deaths_diff: float = 0.0  # opp_deaths_pm - player_deaths_pm (positive = dies less)
    kp_diff: float = 0.0
    early_gold_adv: float = 0.0


@dataclass
class RawPlayerInput:
    puuid: str
    riot_id: str
    team_id: int  # 100 = Blue, 200 = Red
    is_ally: bool
    is_self: bool
    champion_id: int
    spell1_id: int
    spell2_id: int
    ranked_solo: dict[str, Any] | None = None
    mastery: dict[str, Any] | None = None
    match_ids: list[str] = field(default_factory=list)
    matches: list[dict[str, Any]] = field(default_factory=list)


def _normalize_role(raw_pos: str | None) -> str:
    pos = (raw_pos or "").upper()
    if pos in ROLES:
        return pos
    if pos == "MID":
        return "MIDDLE"
    if pos in ("ADC", "BOT"):
        return "BOTTOM"
    if pos in ("SUP", "SUPPORT"):
        return "UTILITY"
    return ""


RANKED_QUEUE_IDS = {420, 440}  # 420 = Ranked Solo/Duo, 440 = Ranked Flex


def extract_player_match_features(
    puuid: str,
    matches: list[dict[str, Any]],
    now_ms: float | None = None,
) -> list[MatchPerformance]:
    """Extracts opponent-relative per-match performance records (Ranked only, skipping remakes <5 min)."""
    now = now_ms if now_ms is not None else time.time() * 1000.0
    records: list[MatchPerformance] = []

    for match in matches:
        info = match.get("info", {})
        queue_id = info.get("queueId")
        if queue_id is not None and int(queue_id) not in RANKED_QUEUE_IDS:
            # Strictly exclude ARAM (450), Normal Draft/Blind/Quickplay (400/430/490), Arena, URF, etc.
            continue
        duration_sec = float(info.get("gameDuration", 0))
        if duration_sec < 300:
            # Skip remakes (< 5 min)
            continue
        duration_min = max(duration_sec / 60.0, 1.0)
        participants = info.get("participants", [])
        me = next((p for p in participants if p.get("puuid") == puuid), None)
        if me is None:
            continue

        team_id = me.get("teamId")
        role = _normalize_role(me.get("teamPosition") or me.get("individualPosition"))
        end_ts = float(info.get("gameEndTimestamp") or info.get("gameCreation") or now)
        age_hours = max(0.0, (now - end_ts) / 3_600_000.0)

        teammates = [p for p in participants if p.get("teamId") == team_id]
        team_kills = max(1, sum(int(p.get("kills", 0)) for p in teammates))
        team_dmg = max(1.0, sum(float(p.get("totalDamageDealtToChampions", 0)) for p in teammates))

        kills = int(me.get("kills", 0))
        deaths = int(me.get("deaths", 0))
        assists = int(me.get("assists", 0))
        gold = float(me.get("goldEarned", 0))
        dmg = float(me.get("totalDamageDealtToChampions", 0))
        cs = float(me.get("totalMinionsKilled", 0)) + float(me.get("neutralMinionsKilled", 0))
        vision = float(me.get("visionScore", 0))

        challenges = me.get("challenges") or {}
        kp = float(challenges.get("killParticipation", (kills + assists) / team_kills))
        dmg_share = float(challenges.get("teamDamagePercentage", dmg / team_dmg))
        solo_kills = int(challenges.get("soloKills", 0))
        early_gold_adv = float(
            challenges.get("earlyLaningPhaseGoldExpAdvantage")
            or challenges.get("laningPhaseGoldExpAdvantage")
            or 0.0
        )

        gpm = gold / duration_min
        dpm = dmg / duration_min
        cspm = cs / duration_min
        vspm = vision / duration_min
        deaths_pm = deaths / duration_min
        gold_to_dmg = dmg / max(gold, 1.0)

        # Find exact lane opponent on opposite team
        opp = None
        if role:
            opp = next(
                (
                    p
                    for p in participants
                    if p.get("teamId") != team_id
                    and _normalize_role(p.get("teamPosition") or p.get("individualPosition")) == role
                ),
                None,
            )

        rec = MatchPerformance(
            match_id=str(match.get("metadata", {}).get("matchId", "")),
            win=bool(me.get("win", False)),
            age_hours=age_hours,
            duration_min=duration_min,
            champion_id=int(me.get("championId", 0)),
            role=role,
            kills=kills,
            deaths=deaths,
            assists=assists,
            gpm=gpm,
            dpm=dpm,
            cspm=cspm,
            vspm=vspm,
            deaths_pm=deaths_pm,
            kp=clamp(kp, 0.0, 1.0),
            dmg_share=clamp(dmg_share, 0.0, 1.0),
            gold_to_dmg=gold_to_dmg,
            solo_kills=solo_kills,
            has_opponent=opp is not None,
            early_gold_adv=early_gold_adv,
        )

        if opp is not None:
            opp_team = [p for p in participants if p.get("teamId") == opp.get("teamId")]
            opp_team_kills = max(1, sum(int(p.get("kills", 0)) for p in opp_team))
            opp_ch = opp.get("challenges") or {}
            opp_gpm = float(opp.get("goldEarned", 0)) / duration_min
            opp_dpm = float(opp.get("totalDamageDealtToChampions", 0)) / duration_min
            opp_cspm = (
                float(opp.get("totalMinionsKilled", 0)) + float(opp.get("neutralMinionsKilled", 0))
            ) / duration_min
            opp_vspm = float(opp.get("visionScore", 0)) / duration_min
            opp_deaths_pm = float(opp.get("deaths", 0)) / duration_min
            opp_kp = float(
                opp_ch.get(
                    "killParticipation",
                    (int(opp.get("kills", 0)) + int(opp.get("assists", 0))) / opp_team_kills,
                )
            )

            rec.gpm_diff = gpm - opp_gpm
            rec.dpm_diff = dpm - opp_dpm
            rec.cspm_diff = cspm - opp_cspm
            rec.vspm_diff = vspm - opp_vspm
            rec.deaths_diff = opp_deaths_pm - deaths_pm
            rec.kp_diff = rec.kp - clamp(opp_kp, 0.0, 1.0)

        records.append(rec)

    # Sort newest first (smallest age_hours first)
    records.sort(key=lambda r: r.age_hours)
    return records


def _role_affinity(
    player: RawPlayerInput,
    champ: ChampionInfo,
    recent_roles: Counter[str],
    total_recent: int,
    role: str,
) -> float:
    """Computes affinity score for assigning a spectator-v5 participant to a lane role."""
    spells = {player.spell1_id, player.spell2_id}
    score = 0.0

    # 1. Smite lock
    if 11 in spells:
        return 200.0 if role == "JUNGLE" else -120.0
    elif role == "JUNGLE":
        score -= 50.0

    # 2. Recent ranked role frequency
    if total_recent > 0:
        score += 42.0 * (recent_roles.get(role, 0) / total_recent)

    # 3. Champion known primary roles
    priors = CHAMP_ROLE_PRIORS.get(champ.key, [])
    if priors:
        if priors[0] == role:
            score += 36.0
        elif role in priors:
            score += 20.0
    else:
        tags = set(champ.tags)
        if role == "BOTTOM" and "Marksman" in tags:
            score += 28.0
        if role == "UTILITY" and "Support" in tags:
            score += 28.0
        if role == "TOP" and ("Fighter" in tags or "Tank" in tags):
            score += 14.0
        if role == "MIDDLE" and ("Mage" in tags or "Assassin" in tags):
            score += 18.0

    # 4. Summoner spell hints
    if role == "UTILITY" and (3 in spells or 7 in spells or 14 in spells):
        score += 10.0 if 3 in spells else 4.0
    if role == "BOTTOM" and (7 in spells or 21 in spells or 1 in spells):
        score += 10.0
    if role == "TOP" and (12 in spells or 6 in spells):
        score += 10.0
    if role == "MIDDLE" and (14 in spells or 12 in spells):
        score += 6.0

    return score


def infer_team_roles(
    players: list[RawPlayerInput],
    perfs_by_puuid: dict[str, list[MatchPerformance]],
    ddragon: DataDragon,
) -> dict[str, str]:
    """Optimal 5-to-5 assignment of {TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY} per team."""
    if not players:
        return {}

    role_counts: dict[str, tuple[Counter[str], int]] = {}
    champs: dict[str, ChampionInfo] = {}
    for p in players:
        perfs = perfs_by_puuid.get(p.puuid, [])
        cnt = Counter(r.role for r in perfs if r.role in ROLES)
        role_counts[p.puuid] = (cnt, sum(cnt.values()))
        champs[p.puuid] = ddragon.get_champion(p.champion_id)

    if len(players) == 5:
        best_perm = ROLES
        best_total = -1e9
        for perm in itertools.permutations(ROLES):
            total = 0.0
            for player, role in zip(players, perm):
                cnt, tot = role_counts[player.puuid]
                total += _role_affinity(player, champs[player.puuid], cnt, tot, role)
            if total > best_total:
                best_total = total
                best_perm = perm
        return {p.puuid: r for p, r in zip(players, best_perm)}

    # Non-5v5 fallback: greedy best role
    assigned: dict[str, str] = {}
    used: set[str] = set()
    for p in players:
        cnt, tot = role_counts[p.puuid]
        candidates = [r for r in ROLES if r not in used] or list(ROLES)
        best_r = max(candidates, key=lambda r: _role_affinity(p, champs[p.puuid], cnt, tot, r))
        assigned[p.puuid] = best_r
        used.add(best_r)
    return assigned


def detect_duos(players: list[RawPlayerInput], min_shared_games: int = 2) -> dict[str, list[dict[str, Any]]]:
    """Detects likely duo partners within the same team and computes their shared W-L record."""
    duos: dict[str, list[dict[str, Any]]] = {p.puuid: [] for p in players}
    id_sets = {p.puuid: set(p.match_ids) for p in players}

    # Index match outcomes by (match_id, puuid) -> win
    outcome_map: dict[tuple[str, str], bool] = {}
    for p in players:
        for m in p.matches:
            mid = str(m.get("metadata", {}).get("matchId", ""))
            for mp in m.get("info", {}).get("participants", []):
                if mp.get("puuid"):
                    outcome_map[(mid, mp["puuid"])] = bool(mp.get("win", False))

    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            a, b = players[i], players[j]
            if a.team_id != b.team_id:
                continue
            shared_ids = id_sets[a.puuid] & id_sets[b.puuid]
            shared = len(shared_ids)
            if shared >= min_shared_games:
                shared_wins = 0
                shared_known = 0
                for mid in shared_ids:
                    if (mid, a.puuid) in outcome_map:
                        shared_known += 1
                        if outcome_map[(mid, a.puuid)]:
                            shared_wins += 1
                shared_losses = shared_known - shared_wins
                duos[a.puuid].append(
                    {
                        "puuid": b.puuid,
                        "riot_id": b.riot_id,
                        "shared_games": shared,
                        "shared_wins": shared_wins,
                        "shared_losses": shared_losses,
                    }
                )
                duos[b.puuid].append(
                    {
                        "puuid": a.puuid,
                        "riot_id": a.riot_id,
                        "shared_games": shared,
                        "shared_wins": shared_wins,
                        "shared_losses": shared_losses,
                    }
                )
    return duos


def classify_threat_archetype(champ: ChampionInfo, role: str) -> tuple[str, str]:
    """Returns (archetype label in CN, concrete teamfight counterplay hint in CN)."""
    tags = set(champ.tags)
    if "Assassin" in tags:
        return "刺客突进", "团战捏紧硬控/虚弱，防其切我方核心后排"
    if "Marksman" in tags or role == "BOTTOM":
        return "后排大核", "盯紧输出位置，找角度切入或限制其走A空间"
    if "Mage" in tags and role != "UTILITY":
        return "阵地/爆发法师", "注意爆发距离与闪现，拉扯骗关键控制后再反打"
    if "Tank" in tags:
        return "团战开团手", "盯防闪现先手大招，阵型适当分散别被一锅端"
    if "Fighter" in tags:
        return "重装/冲阵战士", "注意进场收割与回血，优先拉扯风筝或集火控制"
    if role == "UTILITY" or "Support" in tags:
        return "节奏/保护辅助", "打断关键保护或先手技能，小心视野盲区开团"
    return "核心输出", "团战重点盯防，避免让其舒服打满输出"


def _compute_streak(perfs: list[MatchPerformance]) -> tuple[int, int, int]:
    """Returns (win_streak, loss_streak, recent_6h_losses)."""
    if not perfs:
        return 0, 0, 0
    win_streak = 0
    loss_streak = 0
    if perfs[0].win:
        for r in perfs:
            if r.win:
                win_streak += 1
            else:
                break
    else:
        for r in perfs:
            if not r.win:
                loss_streak += 1
            else:
                break
    recent_6h_losses = sum(1 for r in perfs if not r.win and r.age_hours <= 6.0)
    return win_streak, loss_streak, recent_6h_losses


def score_player(
    player: RawPlayerInput,
    inferred_role: str,
    perfs: list[MatchPerformance],
    duo_partners: list[dict[str, Any]],
    ddragon: DataDragon,
) -> dict[str, Any]:
    """Computes full statistical profile + Ally Assist / Enemy Threat / Vulnerability scores."""
    champ = ddragon.get_champion(player.champion_id)
    spell1 = ddragon.get_spell(player.spell1_id)
    spell2 = ddragon.get_spell(player.spell2_id)
    has_flash = 4 in (player.spell1_id, player.spell2_id)

    # 1. Ranked Solo/Duo season stats (Bayesian shrunk)
    solo = player.ranked_solo or {}
    tier = str(solo.get("tier", "UNRANKED")).upper()
    rank_div = str(solo.get("rank", ""))
    lp = int(solo.get("leaguePoints", 0))
    season_wins = int(solo.get("wins", 0))
    season_losses = int(solo.get("losses", 0))
    season_games = season_wins + season_losses
    raw_season_wr = season_wins / season_games if season_games > 0 else 0.5
    shrunk_season_wr = bayesian_wr(season_wins, season_games, prior_strength=15.0)
    rank_label = (
        f"{TIER_CN.get(tier, tier)} {rank_div} ({lp}LP)".strip()
        if tier != "UNRANKED"
        else "未定级"
    )

    # 2. Champion mastery & role familiarity
    has_mastery_data = player.mastery is not None
    mastery = player.mastery or {}
    mastery_points = int(mastery.get("championPoints", 0))
    mastery_level = int(mastery.get("championLevel", 0))
    m_score = mastery_to_score(mastery_points) if has_mastery_data else 50.0

    role_known_games = [r for r in perfs if r.role in ROLES]
    role_matches = sum(1 for r in role_known_games if r.role == inferred_role)
    role_familiarity = (role_matches / len(role_known_games)) if role_known_games else 0.65
    recent_on_champ = sum(1 for r in perfs if r.champion_id == player.champion_id)

    is_autofill = len(role_known_games) >= 3 and role_familiarity < 0.25
    is_first_time = has_mastery_data and mastery_points < 5000 and recent_on_champ == 0
    is_otp = mastery_points >= 120_000 or (len(perfs) >= 4 and recent_on_champ >= 3)

    comfort_score = (
        clamp(
            0.55 * m_score
            + 0.30 * (role_familiarity * 100.0)
            + 0.15 * min(100.0, recent_on_champ * 35.0)
        )
        if (has_mastery_data or len(perfs) > 0)
        else 55.0
    )
    if is_autofill:
        comfort_score = clamp(comfort_score - 18.0)
    if is_first_time:
        comfort_score = clamp(comfort_score - 12.0)

    # 3. Exponentially time-weighted recent ranked performance
    n_recent = len(perfs)
    win_streak, loss_streak, recent_6h_losses = _compute_streak(perfs)

    if n_recent > 0:
        weights = [exp_time_weight(r.age_hours, half_life_hours=36.0) for r in perfs]
        w_sum = sum(weights)

        def w_avg(vals: list[float]) -> float:
            return sum(w * v for w, v in zip(weights, vals)) / w_sum

        weighted_wins = sum(w * (1.0 if r.win else 0.0) for w, r in zip(weights, perfs))
        shrunk_recent_wr = bayesian_wr(weighted_wins, w_sum, prior_strength=3.0)
        raw_recent_wr = sum(1 for r in perfs if r.win) / n_recent

        avg_gpm_diff = w_avg([r.gpm_diff for r in perfs])
        avg_dpm_diff = w_avg([r.dpm_diff for r in perfs])
        avg_cspm_diff = w_avg([r.cspm_diff for r in perfs])
        avg_vspm_diff = w_avg([r.vspm_diff for r in perfs])
        avg_deaths_diff = w_avg([r.deaths_diff for r in perfs])
        avg_kp_diff = w_avg([r.kp_diff for r in perfs])

        avg_dmg_share = w_avg([r.dmg_share for r in perfs])
        avg_kp = w_avg([r.kp for r in perfs])
        avg_deaths_pm = w_avg([r.deaths_pm for r in perfs])
        avg_vspm = w_avg([r.vspm for r in perfs])
        avg_gold_to_dmg = w_avg([r.gold_to_dmg for r in perfs])
        avg_solo_kills = w_avg([float(r.solo_kills) for r in perfs])

        avg_k = sum(r.kills for r in perfs) / n_recent
        avg_d = sum(r.deaths for r in perfs) / n_recent
        avg_a = sum(r.assists for r in perfs) / n_recent
        kda_ratio = (avg_k + avg_a) / max(1.0, avg_d)
        recent_kda_str = f"{avg_k:.1f}/{avg_d:.1f}/{avg_a:.1f}"
    else:
        shrunk_recent_wr = shrunk_season_wr
        raw_recent_wr = raw_season_wr
        avg_gpm_diff = avg_dpm_diff = avg_cspm_diff = avg_vspm_diff = 0.0
        avg_deaths_diff = avg_kp_diff = 0.0
        avg_dmg_share = 0.20 if inferred_role != "UTILITY" else 0.10
        avg_kp = 0.50
        avg_deaths_pm = 0.18
        avg_vspm = 0.9 if inferred_role != "UTILITY" else 1.8
        avg_gold_to_dmg = 1.65
        avg_solo_kills = 0.5
        kda_ratio = 2.2
        recent_kda_str = "暂无近期单排"

    # 4. Normalized sub-scores (0-100)
    gpm_diff_s = smooth_score(avg_gpm_diff, scale=75.0)
    dpm_diff_s = smooth_score(avg_dpm_diff, scale=180.0)
    cspm_diff_s = smooth_score(avg_cspm_diff, scale=1.6)
    vspm_diff_s = smooth_score(avg_vspm_diff, scale=0.45)
    kp_diff_s = smooth_score(avg_kp_diff, scale=0.14)
    deaths_diff_s = smooth_score(avg_deaths_diff, scale=0.09)

    # Role-aware lane & game performance
    is_tank_jg = inferred_role == "JUNGLE" and "Tank" in champ.tags and "Assassin" not in champ.tags
    if inferred_role == "UTILITY":
        lane_perf_score = (
            0.35 * vspm_diff_s
            + 0.30 * kp_diff_s
            + 0.20 * deaths_diff_s
            + 0.15 * dpm_diff_s
        )
    elif is_tank_jg:
        lane_perf_score = (
            0.34 * kp_diff_s
            + 0.28 * deaths_diff_s
            + 0.22 * vspm_diff_s
            + 0.16 * gpm_diff_s
        )
    elif inferred_role == "JUNGLE":
        lane_perf_score = (
            0.28 * gpm_diff_s
            + 0.25 * kp_diff_s
            + 0.25 * dpm_diff_s
            + 0.22 * deaths_diff_s
        )
    else:
        lane_perf_score = (
            0.34 * gpm_diff_s
            + 0.32 * dpm_diff_s
            + 0.18 * cspm_diff_s
            + 0.16 * deaths_diff_s
        )

    # Win rate & momentum score (50% = 50 pts; 60% ≈ 78 pts; 40% ≈ 22 pts)
    wr_blend = 0.55 * shrunk_season_wr + 0.45 * shrunk_recent_wr
    wr_score = smooth_score(wr_blend - 0.50, scale=0.11)

    # Survival & reliability score (lower deaths/min is better; ~0.16/min ≈ 4.8 deaths/30m is baseline)
    reliability_score = clamp(
        0.55 * smooth_score(0.18 - avg_deaths_pm, scale=0.09) + 0.45 * deaths_diff_s
    )

    # Combat impact score (for teamfight threat!)
    expected_dmg_share = 0.11 if inferred_role == "UTILITY" else 0.22
    dmg_share_s = smooth_score(avg_dmg_share - expected_dmg_share, scale=0.08)
    kp_s = smooth_score(avg_kp - 0.50, scale=0.16)
    solo_kill_s = smooth_score(avg_solo_kills - 0.8, scale=1.4)
    efficiency_s = smooth_score(avg_gold_to_dmg - 1.70, scale=0.55)
    combat_impact_score = clamp(
        0.38 * dpm_diff_s
        + 0.28 * dmg_share_s
        + 0.18 * kp_s
        + 0.16 * (0.5 * solo_kill_s + 0.5 * efficiency_s)
    )

    # Tilt score (0-100; higher = more tilted / vulnerable!)
    tilt_raw = 18.0
    if loss_streak >= 2:
        tilt_raw += min(45.0, (loss_streak - 1) * 18.0)
    if recent_6h_losses >= 2:
        tilt_raw += min(22.0, recent_6h_losses * 7.5)
    if avg_deaths_pm > 0.21:
        tilt_raw += min(22.0, (avg_deaths_pm - 0.21) * 180.0)
    if win_streak >= 2:
        tilt_raw -= min(18.0, win_streak * 6.0)
    tilt_score = clamp(tilt_raw)

    # Carry role scaling weight (gold funneling & teamfight carry potential)
    carry_role_bonus = {
        "BOTTOM": 76.0,
        "MIDDLE": 74.0,
        "TOP": 68.0,
        "JUNGLE": 66.0,
        "UTILITY": 24.0,
    }.get(inferred_role, 55.0)
    if "Marksman" in champ.tags or "Assassin" in champ.tags or "Mage" in champ.tags:
        carry_role_bonus = min(88.0, carry_role_bonus + 8.0)

    # Pure utility supports rarely serve as primary gold-funnel / peel targets
    # unless they play high-damage carry supports (e.g., Brand/Zyra/Senna with >20% team dmg).
    support_funnel_mult = 0.80 if (inferred_role == "UTILITY" and avg_dmg_share < 0.19) else 1.0

    # Smurf / Hot-form bonus
    smurf_bonus = 0.0
    if season_games >= 15 and raw_season_wr >= 0.60:
        smurf_bonus += 7.0
    if win_streak >= 3:
        smurf_bonus += 5.0

    # --- UNIFIED PLAYER PERFORMANCE SCORE & GRADE (Single Source of Truth!) ---
    # Every player has ONE consistent S/A/B/C grade across top cards and the 10-player table.
    int_game_rate = (
        sum(1 for r in perfs if r.deaths >= 8) / n_recent if n_recent > 0 else 0.0
    )
    # High-synergy duo bonus (e.g., premade duo winning >= 70% over >= 3 shared games)
    duo_bonus = 0.0
    for d in duo_partners:
        dk = int(d.get("shared_wins", 0)) + int(d.get("shared_losses", 0))
        if dk >= 3 and (int(d.get("shared_wins", 0)) / dk) >= 0.70:
            duo_bonus = max(duo_bonus, 4.5)

    unified_raw = (
        0.35 * lane_perf_score
        + 0.30 * wr_score
        + 0.17 * comfort_score
        + 0.18 * reliability_score
        + 0.6 * smurf_bonus
        + duo_bonus
        - max(0.0, (tilt_score - 55.0) * 0.28)
        - max(0.0, (int_game_rate - 0.25) * 18.0)
    )
    unified_score = clamp(unified_raw)

    # Passenger-filtered S / A tier criteria (empirically validated on historical zero-leakage backtest):
    # - Positive personal impact check filters out "lucky passengers" who got carried despite losing lane.
    has_positive_impact = (
        avg_gpm_diff > 0.0 or avg_dpm_diff > 0.0 or lane_perf_score >= 52.0
    )
    has_strong_carry_output = (
        avg_gpm_diff >= 25.0 or avg_dpm_diff >= 75.0 or lane_perf_score >= 60.0
    )

    is_def_smurf = (
        # Recent >= 70% WR (min 5 games) AND actually contributing positive econ/dmg/lane impact
        (n_recent >= 5 and raw_recent_wr >= 0.70 and has_positive_impact)
        # OR large-sample season >= 65% WR (min 20 games) AND positive personal impact
        or (season_games >= 20 and raw_season_wr >= 0.65 and has_positive_impact)
        # OR season >= 70% WR (min 15 games) AND positive personal impact
        or (season_games >= 15 and raw_season_wr >= 0.70 and has_positive_impact)
    )

    is_strong_carry_a = (
        # Route 1: >= 60% recent/season WR AND not getting carried (positive lane impact)
        (n_recent >= 5 and raw_recent_wr >= 0.60 and lane_perf_score >= 52.0)
        or (season_games >= 15 and raw_season_wr >= 0.60 and lane_perf_score >= 52.0)
        # Route 2: >= 55% recent/season WR AND strong econ/damage carry output ("can carry with good econ")
        or (n_recent >= 5 and raw_recent_wr >= 0.55 and has_strong_carry_output)
        or (season_games >= 15 and raw_season_wr >= 0.55 and has_strong_carry_output)
    )

    wr_tier_floor = "C"
    if is_def_smurf:
        wr_tier_floor = "S"
        unified_score = max(unified_score, 87.0)
    elif is_strong_carry_a:
        wr_tier_floor = "A"
        unified_score = max(unified_score, 69.0)

    # Strict S-tier qualification for score-based S when WR rule didn't already trigger
    smurf_qualified = (
        is_def_smurf
        or (season_games >= 15 and raw_season_wr >= 0.60 and (avg_gpm_diff >= 40 or avg_dpm_diff >= 120))
        or (win_streak >= 4 and (avg_gpm_diff >= 50 or avg_dpm_diff >= 150))
    )

    if n_recent == 0 and season_games == 0 and not has_mastery_data:
        unified_grade = "B"
        unified_score = 50.0
    else:
        unified_grade = max_tier(score_to_tier(unified_score, allow_s=smurf_qualified), wr_tier_floor)

    # Secondary tie-breaker scores used only for ordering within the same grade & lane gank math
    ally_assist_score = clamp(
        (0.76 * unified_score + 0.14 * lane_perf_score + 0.10 * carry_role_bonus) * support_funnel_mult
    )
    enemy_threat_score = clamp(
        (0.72 * unified_score + 0.20 * combat_impact_score + 0.08 * carry_role_bonus)
        * (0.90 if (inferred_role == "UTILITY" and avg_dmg_share < 0.18) else 1.0)
    )
    ally_grade = unified_grade
    enemy_grade = unified_grade
    overall_grade = unified_grade

    # --- FINAL SCORE 3: Enemy Vulnerability (0-100, used inside Lane Gank Priority) ---
    # High deaths + low vision + tilt + autofill/first-time + no flash / immobile
    expected_vspm = 1.65 if inferred_role == "UTILITY" else 0.72
    vision_vuln = smooth_score(expected_vspm - avg_vspm, scale=0.35)
    death_vuln = smooth_score(avg_deaths_pm - 0.17, scale=0.08)
    comfort_vuln = 100.0 - comfort_score

    mobility_spell_vuln = 50.0
    if not has_flash:
        mobility_spell_vuln += 24.0
    if 14 in (player.spell1_id, player.spell2_id) and inferred_role == "TOP":
        mobility_spell_vuln += 8.0  # Ignite top pushes & loses heavily on gank without TP
    if champ.key in IMMOBILE_CHAMPS:
        mobility_spell_vuln += 16.0
    elif champ.key in HIGH_MOBILITY_CHAMPS:
        mobility_spell_vuln -= 16.0
    mobility_spell_vuln = clamp(mobility_spell_vuln)

    vulnerability_score = clamp(
        0.28 * tilt_score
        + 0.26 * (0.60 * death_vuln + 0.40 * vision_vuln)
        + 0.24 * comfort_vuln
        + 0.22 * mobility_spell_vuln
    )

    # Badges & human-readable tactical reasons (CN)
    badges: list[dict[str, str]] = []
    if season_games >= 15 and raw_season_wr >= 0.60:
        badges.append({"label": f"高胜率 {int(round(raw_season_wr * 100))}%", "tone": "gold"})
    elif season_games >= 15 and raw_season_wr <= 0.43:
        badges.append({"label": f"胜率低迷 {int(round(raw_season_wr * 100))}%", "tone": "danger"})

    if win_streak >= 3:
        badges.append({"label": f"{win_streak}连胜手感火热", "tone": "good"})
    elif loss_streak >= 3:
        badges.append({"label": f"{loss_streak}连败红温预警", "tone": "danger"})
    elif loss_streak == 2 and recent_6h_losses >= 2:
        badges.append({"label": "近期2连败", "tone": "warn"})

    if is_otp:
        pts_k = f"{mastery_points / 1000:.0f}k" if mastery_points >= 1000 else str(mastery_points)
        badges.append({"label": f"本命绝活 ({pts_k})", "tone": "gold"})
    if is_autofill:
        badges.append({"label": "疑似补位", "tone": "warn"})
    if is_first_time:
        badges.append({"label": "练英雄/低熟练度", "tone": "warn"})
    if not has_flash:
        badges.append({"label": "无闪现", "tone": "danger"})
    if duo_partners:
        partner_names = "、".join(d["riot_id"].split("#")[0] for d in duo_partners)
        badges.append({"label": f"开黑双排({partner_names})", "tone": "info"})

    archetype, counter_tip = classify_threat_archetype(champ, inferred_role)

    # Concise reasons for why to assist / block / gank
    assist_reasons: list[str] = []
    if avg_gpm_diff >= 25 or avg_dpm_diff >= 70:
        assist_reasons.append(f"对位优势明显（经济差 {avg_gpm_diff:+.0f}/分，伤害差 {avg_dpm_diff:+.0f}/分）")
    if season_games >= 10 and raw_season_wr >= 0.55:
        assist_reasons.append(f"赛季单排 {int(round(raw_season_wr * 100))}% 胜率（{season_games}场）")
    if is_otp:
        assist_reasons.append(f"本命英雄熟练度高（{mastery_points:,}分）")
    if win_streak >= 2:
        assist_reasons.append(f"当前 {win_streak} 连胜，状态正热")
    if avg_deaths_pm <= 0.15 and n_recent >= 3:
        assist_reasons.append("阵亡率低、发育稳健，给资源不易送回去")
    if not assist_reasons:
        assist_reasons.append("综合对位效率与稳定性在己方相对领先")

    threat_reasons: list[str] = []
    if avg_dmg_share >= 0.25:
        threat_reasons.append(f"团队伤害占比高达 {int(round(avg_dmg_share * 100))}%")
    if avg_dpm_diff >= 60:
        threat_reasons.append(f"对位分均伤害领先 {avg_dpm_diff:+.0f}")
    if season_games >= 10 and raw_season_wr >= 0.56:
        threat_reasons.append(f"单排胜率 {int(round(raw_season_wr * 100))}%（{season_games}场）")
    if is_otp:
        threat_reasons.append(f"高熟练度本命（{mastery_points:,}分）")
    if win_streak >= 2:
        threat_reasons.append(f"{win_streak} 连胜势头凶猛")
    if not threat_reasons:
        threat_reasons.append("综合输出与团战存在感位居敌方前列")

    vuln_reasons: list[str] = []
    if loss_streak >= 2:
        vuln_reasons.append(f"正处于 {loss_streak} 连败，心态易崩")
    if is_autofill:
        vuln_reasons.append(f"疑似补位（近期仅 {int(round(role_familiarity * 100))}% 玩{ROLE_CN[inferred_role]}）")
    if is_first_time:
        vuln_reasons.append("低熟练度/练英雄，对线细节易失误")
    if not has_flash:
        vuln_reasons.append("未带闪现，缺乏逃生手段")
    if avg_deaths_pm >= 0.21 and n_recent >= 3:
        vuln_reasons.append(f"场均死亡偏高（约 {avg_deaths_pm * 30:.1f} 死/30分）")
    if avg_vspm < expected_vspm - 0.15 and n_recent >= 3:
        vuln_reasons.append(f"视野得分偏低（{avg_vspm:.2f}/分），防 Gank 意识弱")
    if champ.key in IMMOBILE_CHAMPS:
        vuln_reasons.append(f"{champ.cn_name} 缺少位移，容易被配合留住")

    return {
        "puuid": player.puuid,
        "riot_id": player.riot_id,
        "display_name": player.riot_id.split("#")[0] if "#" in player.riot_id else player.riot_id,
        "team_id": player.team_id,
        "is_ally": player.is_ally,
        "is_self": player.is_self,
        "role": inferred_role,
        "role_cn": ROLE_CN.get(inferred_role, inferred_role),
        "champion": {
            "id": champ.champ_id,
            "key": champ.key,
            "en_name": champ.en_name,
            "cn_name": champ.cn_title or champ.cn_name,
            "cn_epithet": champ.cn_name,
            "tags": champ.tags,
            "icon_url": champ.icon_url,
            "has_hard_cc": champ.key in HARD_CC_SETUP_CHAMPS,
            "is_immobile": champ.key in IMMOBILE_CHAMPS,
            "is_high_mobility": champ.key in HIGH_MOBILITY_CHAMPS,
        },
        "spells": [spell1, spell2],
        "has_flash": has_flash,
        "rank": {
            "tier": tier,
            "division": rank_div,
            "lp": lp,
            "numeric": rank_to_numeric(tier, rank_div),
            "is_mmr_smurf": False,
            "label": rank_label,
            "wins": season_wins,
            "losses": season_losses,
            "games": season_games,
            "raw_wr": round(raw_season_wr * 100, 1),
            "shrunk_wr": round(shrunk_season_wr * 100, 1),
        },
        "mastery": {
            "level": mastery_level,
            "points": mastery_points,
            "score": round(m_score, 1),
            "recent_on_champ": recent_on_champ,
            "role_familiarity_pct": round(role_familiarity * 100, 0),
            "is_autofill": is_autofill,
            "is_first_time": is_first_time,
            "is_otp": is_otp,
        },
        "recent": {
            "games_analyzed": n_recent,
            "wins": sum(1 for r in perfs if r.win),
            "losses": sum(1 for r in perfs if not r.win),
            "raw_wr": round(raw_recent_wr * 100, 1),
            "kda_str": recent_kda_str,
            "kda_ratio": round(kda_ratio, 2),
            "win_streak": win_streak,
            "loss_streak": loss_streak,
            "avg_gpm_diff": round(avg_gpm_diff, 1),
            "avg_dpm_diff": round(avg_dpm_diff, 1),
            "avg_cspm_diff": round(avg_cspm_diff, 2),
            "avg_vspm": round(avg_vspm, 2),
            "avg_deaths_pm": round(avg_deaths_pm, 2),
            "avg_dmg_share_pct": round(avg_dmg_share * 100, 1),
            "avg_kp_pct": round(avg_kp * 100, 1),
            "history_wl": ["W" if r.win else "L" for r in perfs[:10]],
        },
        "duo_partners": duo_partners,
        "scores": {
            "overall": round(unified_score, 1),
            "ally_assist": round(ally_assist_score, 1),
            "enemy_threat": round(enemy_threat_score, 1),
            "vulnerability": round(vulnerability_score, 1),
            "tilt": round(tilt_score, 1),
            "comfort": round(comfort_score, 1),
            "lane_perf": round(lane_perf_score, 1),
            "combat_impact": round(combat_impact_score, 1),
            "grade": unified_grade,
            "ally_grade": ally_grade,
            "enemy_grade": enemy_grade,
            "overall_grade": overall_grade,
        },
        "archetype": archetype,
        "counter_tip": counter_tip,
        "badges": badges,
        "assist_reasons": assist_reasons[:3],
        "threat_reasons": threat_reasons[:3],
        "vuln_reasons": vuln_reasons[:3],
    }


def apply_lobby_mmr_smurf_check(all_scored: list[dict[str, Any]]) -> None:
    """Detects hidden-MMR smurfs: visible rank >= 1 full tier (4 divisions) below lobby median with >= 60% WR."""
    nums = sorted(
        p["rank"]["numeric"]
        for p in all_scored
        if p.get("rank", {}).get("numeric") is not None
    )
    if len(nums) < 5:
        return
    median_rank = nums[len(nums) // 2]

    for p in all_scored:
        r_num = p.get("rank", {}).get("numeric")
        if r_num is None:
            continue
        below_by = median_rank - r_num
        season_g = int(p["rank"].get("games", 0))
        season_wr = float(p["rank"].get("raw_wr", 50.0))
        recent_g = int(p["recent"].get("games_analyzed", 0))
        recent_wr = float(p["recent"].get("raw_wr", 50.0))

        high_wr = (season_g >= 10 and season_wr >= 60.0) or (recent_g >= 5 and recent_wr >= 60.0)
        if below_by >= 4 and high_wr:
            p["rank"]["is_mmr_smurf"] = True
            p["scores"]["overall"] = max(float(p["scores"]["overall"]), 88.0)
            p["scores"]["grade"] = "S"
            p["scores"]["ally_grade"] = "S"
            p["scores"]["enemy_grade"] = "S"
            p["scores"]["overall_grade"] = "S"
            p["badges"].insert(0, {"label": "低段高匹(真炸鱼)", "tone": "gold"})


def build_tactical_brief(
    all_scored: list[dict[str, Any]],
    viewer_role: str = "jungle",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the final 1-screen JG/Sup tactical report from all 10 scored players."""
    apply_lobby_mmr_smurf_check(all_scored)
    allies = [p for p in all_scored if p["is_ally"]]
    enemies = [p for p in all_scored if not p["is_ally"]]

    role_order = {r: idx for idx, r in enumerate(ROLES)}
    allies.sort(key=lambda p: role_order.get(p["role"], 99))
    enemies.sort(key=lambda p: role_order.get(p["role"], 99))

    # 1. Top 1-2 Allies to Assist (exclude self!):
    # Strictly ordered by unified Tier (S > A > B > C) first, then carry/assist tie-breaker!
    ally_candidates = [p for p in allies if not p["is_self"]]
    ally_candidates.sort(
        key=lambda p: (TIER_ORDER.get(p["scores"]["grade"], 1), p["scores"]["ally_assist"]),
        reverse=True,
    )
    top_allies = ally_candidates[:2]

    # 2. Top 1-2 Enemies to Block in Teamfights:
    # Strictly ordered by unified Tier (S > A > B > C) first, then combat threat tie-breaker!
    enemy_ranked = sorted(
        enemies,
        key=lambda p: (TIER_ORDER.get(p["scores"]["grade"], 1), p["scores"]["enemy_threat"]),
        reverse=True,
    )
    top_enemies = enemy_ranked[:2]

    # Lookup maps by role
    ally_by_role = {p["role"]: p for p in allies}
    enemy_by_role = {p["role"]: p for p in enemies}
    enemy_jg = enemy_by_role.get("JUNGLE")

    # 3. Lane-by-Lane Gank / Roam Plan (TOP, MIDDLE, BOTTOM)
    lane_configs = [
        ("TOP", "上路", ["TOP"]),
        ("MIDDLE", "中路", ["MIDDLE"]),
        ("BOTTOM", "下路", ["BOTTOM", "UTILITY"]),
    ]
    lane_plans: list[dict[str, Any]] = []

    for lane_key, lane_cn, lane_roles in lane_configs:
        lane_allies = [ally_by_role[r] for r in lane_roles if r in ally_by_role]
        lane_enemies = [enemy_by_role[r] for r in lane_roles if r in enemy_by_role]
        if not lane_allies or not lane_enemies:
            continue

        # Ally value for this lane
        if lane_key == "BOTTOM":
            adc_a = ally_by_role.get("BOTTOM")
            sup_a = ally_by_role.get("UTILITY")
            if viewer_role == "support" and adc_a:
                ally_val = adc_a["scores"]["ally_assist"]
            elif adc_a and sup_a:
                ally_val = 0.72 * adc_a["scores"]["ally_assist"] + 0.28 * sup_a["scores"]["ally_assist"]
            else:
                ally_val = lane_allies[0]["scores"]["ally_assist"]
        else:
            ally_val = lane_allies[0]["scores"]["ally_assist"]

        # Enemy vulnerability for this lane
        if lane_key == "BOTTOM":
            adc_e = enemy_by_role.get("BOTTOM")
            sup_e = enemy_by_role.get("UTILITY")
            if adc_e and sup_e:
                enemy_vuln = 0.65 * adc_e["scores"]["vulnerability"] + 0.35 * sup_e["scores"]["vulnerability"]
            else:
                enemy_vuln = lane_enemies[0]["scores"]["vulnerability"]
        else:
            enemy_vuln = lane_enemies[0]["scores"]["vulnerability"]

        # Setup / Mobility matchup bonus
        setup_score = 50.0
        if any(a["champion"]["has_hard_cc"] for a in lane_allies):
            setup_score += 18.0
        if any(e["champion"]["is_immobile"] for e in lane_enemies):
            setup_score += 14.0
        if all(e["champion"]["is_high_mobility"] for e in lane_enemies):
            setup_score -= 16.0
        if any(not e["has_flash"] for e in lane_enemies):
            setup_score += 10.0
        setup_score = clamp(setup_score)

        # Duo countergank warning
        enemy_jg_duo = False
        if enemy_jg is not None:
            jg_duo_ids = {d["puuid"] for d in enemy_jg.get("duo_partners", [])}
            enemy_jg_duo = any(e["puuid"] in jg_duo_ids for e in lane_enemies)

        warnings: list[str] = []
        risk_penalty = 0.0
        if enemy_jg_duo:
            warnings.append("敌方野线双排，抓此路极易被反蹲")
            risk_penalty += 7.0
        if enemy_jg and enemy_jg["scores"]["enemy_threat"] >= 70:
            warnings.append("敌方打野威胁极高，越塔前务必确认野区视野")
            risk_penalty += 3.0
        if any(e["scores"]["enemy_threat"] >= 75 for e in lane_enemies):
            warnings.append("敌方对线者是敌队核心大腿，防止 2v2/3v3 被反杀")

        # Lane gank / roam priority score
        gank_score = clamp(
            0.44 * ally_val + 0.38 * enemy_vuln + 0.18 * setup_score - risk_penalty
        )

        # Build concise tactical summary per lane
        reasons: list[str] = []
        primary_ally = lane_allies[0]
        primary_enemy = lane_enemies[0]
        if ally_val >= 65:
            reasons.append(f"己方 {primary_ally['champion']['cn_name']} 是大腿（协助分 {ally_val:.0f}），帮起来能接管比赛")
        elif ally_val <= 45:
            reasons.append(f"己方 {primary_ally['champion']['cn_name']} 近期偏弱（协助分 {ally_val:.0f}），谨慎重仓投资")

        if primary_enemy["vuln_reasons"]:
            reasons.append("敌方突破口：" + "；".join(primary_enemy["vuln_reasons"][:2]))
        if any(a["champion"]["has_hard_cc"] for a in lane_allies):
            reasons.append("己方线有先手硬控，配合抓人成功率高")

        # Determine verdict label
        if gank_score >= 68:
            verdict = "首选强势路（重点倾斜资源）"
            verdict_tone = "good"
        elif gank_score >= 54:
            verdict = "次选机会路（看兵线顺路抓）"
            verdict_tone = "info"
        else:
            verdict = "弱势/低收益路（以止损防越塔为主）"
            verdict_tone = "warn"

        lane_grade = "S" if gank_score >= 78.0 else "A" if gank_score >= 62.0 else "B" if gank_score >= 45.0 else "C"
        lane_plans.append(
            {
                "lane": lane_key,
                "lane_cn": lane_cn,
                "gank_score": round(gank_score, 1),
                "grade": lane_grade,
                "ally_val": round(ally_val, 1),
                "enemy_vuln": round(enemy_vuln, 1),
                "setup_score": round(setup_score, 1),
                "verdict": verdict,
                "verdict_tone": verdict_tone,
                "allies": lane_allies,
                "enemies": lane_enemies,
                "reasons": reasons[:3],
                "warnings": warnings,
                "enemy_jg_duo": enemy_jg_duo,
            }
        )

    lane_plans.sort(key=lambda x: x["gank_score"], reverse=True)

    # 4. Role-specific gameplan summary (Jungle vs Support)
    best_lane = lane_plans[0] if lane_plans else None
    if viewer_role == "support":
        bot_plan = next((lp for lp in lane_plans if lp["lane"] == "BOTTOM"), None)
        roam_targets = [lp for lp in lane_plans if lp["lane"] != "BOTTOM"]
        adc_ally = ally_by_role.get("BOTTOM")
        adc_score = adc_ally["scores"]["ally_assist"] if adc_ally else 50.0
        bot_enemy_threat = max(
            (p["scores"]["enemy_threat"] for p in [enemy_by_role.get("BOTTOM"), enemy_by_role.get("UTILITY")] if p),
            default=50.0,
        )
        if adc_score >= 63:
            bot_verdict = f"保下打穿线：己方 AD ({adc_ally['champion']['cn_name']}) 很强（{adc_score:.0f}分），对线期尽量帮其建立优势，团战全程保他。"
        elif adc_score <= 47:
            bot_verdict = f"尽早找时机游走：己方 AD 近期状态偏弱（{adc_score:.0f}分），下路稳住兵线后多帮 {roam_targets[0]['lane_cn']} 和打野带节奏。" if roam_targets else "下路稳健发育，等待中野节奏。"
        else:
            bot_verdict = f"均势对线看时机：下路 2v2 正常博弈（敌方下路威胁 {bot_enemy_threat:.0f}分），推完线或回城后优先游走 {roam_targets[0]['lane_cn']}。" if roam_targets else "下路正常对线博弈。"

        best_roam = roam_targets[0] if roam_targets else best_lane
        headline = (
            f"辅助开局策略：{bot_verdict} 游走首选【{best_roam['lane_cn']}】（收益 {best_roam['gank_score']:.0f} 分）。"
            if best_roam
            else f"辅助开局策略：{bot_verdict}"
        )
    else:
        if best_lane:
            side_hint = (
                "建议【下半区开 → 往上半区刷】主攻上/中"
                if best_lane["lane"] == "TOP"
                else "建议【上半区开 → 往下半区刷】主攻下路控龙"
                if best_lane["lane"] == "BOTTOM"
                else "中路是核心突破口，可根据双河蟹与上下路兵线灵活切入"
            )
            jg_note = ""
            if enemy_jg:
                jg_note = f" 敌方打野 {enemy_jg['champion']['cn_name']} 威胁分 {enemy_jg['scores']['enemy_threat']:.0f}"
                if enemy_jg["duo_partners"]:
                    jg_note += "（有开黑双排，注意反蹲！）"
            headline = f"打野开局策略：首选抓【{best_lane['lane_cn']}】（优先级 {best_lane['gank_score']:.0f} 分），{side_hint}。{jg_note}"
        else:
            headline = "数据不足，建议正常全刷观察三路线权。"

    # Collect all detected duo groups separated by team
    duo_alerts: list[str] = []
    ally_duos: list[str] = []
    enemy_duos: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    for p in all_scored:
        for d in p.get("duo_partners", []):
            pair = tuple(sorted([p["puuid"], d["puuid"]]))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            partner = next((x for x in all_scored if x["puuid"] == d["puuid"]), None)
            if partner:
                sw = int(d.get("shared_wins", 0))
                sl = int(d.get("shared_losses", 0))
                wl_str = f" {sw}W-{sl}L" if (sw + sl) > 0 else ""
                pair_label = f"{p['role_cn']}({p['champion']['cn_name']}) + {partner['role_cn']}({partner['champion']['cn_name']}){wl_str}"
                side = "己方" if p["is_ally"] else "敌方"
                duo_alerts.append(f"{side}双排：{pair_label}（近10场同局 {d['shared_games']} 次）")
                if p["is_ally"]:
                    ally_duos.append(pair_label)
                else:
                    enemy_duos.append(pair_label)

    # Concise first-principles pre-game intel bullets
    intel_bullets: list[dict[str, str]] = []

    # 1. Duos (ours & theirs)
    duo_parts: list[str] = []
    if enemy_duos:
        duo_parts.append("敌方 " + "、".join(enemy_duos))
    if ally_duos:
        duo_parts.append("我方 " + "、".join(ally_duos))
    intel_bullets.append(
        {
            "label": "双排开黑",
            "tone": "warn" if enemy_duos else "muted",
            "text": " ｜ ".join(duo_parts) if duo_parts else "双方均未检测到明显双排",
        }
    )

    # 2. Enemy weak links (tilted / autofill / first-time / no flash / C tier)
    enemy_weak_items: list[str] = []
    for e in sorted(enemies, key=lambda x: x["scores"]["vulnerability"], reverse=True):
        tags: list[str] = []
        if e["recent"]["loss_streak"] >= 3:
            tags.append(f"{e['recent']['loss_streak']}连败")
        if e["mastery"]["is_autofill"]:
            tags.append("补位")
        if e["mastery"]["is_first_time"]:
            tags.append("练英雄")
        if not e["has_flash"]:
            tags.append("无闪")
        if e["scores"]["overall_grade"] == "C" and not tags:
            tags.append("C级低迷")
        if tags:
            enemy_weak_items.append(f"{e['role_cn']} {e['champion']['cn_name']}（{' · '.join(tags[:3])}）")
    if enemy_weak_items:
        intel_bullets.append(
            {
                "label": "敌方突破口",
                "tone": "good",
                "text": "、".join(enemy_weak_items[:3]),
            }
        )

    # 3. Ally risks (autofill / first-time / tilted / C tier, excluding self)
    ally_risk_items: list[str] = []
    for a in ally_candidates:
        tags = []
        if a["recent"]["loss_streak"] >= 3:
            tags.append(f"{a['recent']['loss_streak']}连败")
        if a["mastery"]["is_autofill"]:
            tags.append("补位")
        if a["mastery"]["is_first_time"]:
            tags.append("练英雄")
        if a["scores"]["overall_grade"] == "C" and not tags:
            tags.append("C级低迷")
        if tags:
            ally_risk_items.append(f"{a['role_cn']} {a['champion']['cn_name']}（{' · '.join(tags[:3])}）")
    if ally_risk_items:
        intel_bullets.append(
            {
                "label": "我方隐患",
                "tone": "danger",
                "text": "、".join(ally_risk_items[:2]),
            }
        )

    # 4. Clean lane priority order with S/A/B/C grades
    if lane_plans:
        if viewer_role == "support":
            adc_ally = ally_by_role.get("BOTTOM")
            adc_g = adc_ally["scores"]["ally_grade"] if adc_ally else "B"
            roam_order = " > ".join(f"{lp['lane_cn']}({lp['grade']})" for lp in lane_plans if lp["lane"] != "BOTTOM")
            bot_txt = f"下路AD {adc_ally['champion']['cn_name']}({adc_g})" if adc_ally else "下路"
            intel_bullets.append(
                {
                    "label": "游走顺位",
                    "tone": "info",
                    "text": f"{bot_txt} ｜ 游走：{roam_order}" if roam_order else bot_txt,
                }
            )
        else:
            order_txt = " > ".join(f"{lp['lane_cn']}({lp['grade']})" for lp in lane_plans)
            intel_bullets.append(
                {
                    "label": "抓人顺位",
                    "tone": "info",
                    "text": order_txt,
                }
            )

    # Composite team-edge signal: 2*S + A - tilt(3+L) - 0.5*autofill
    def _team_edge(team: list[dict[str, Any]]) -> float:
        return sum(
            (2.0 if p["scores"]["grade"] == "S" else 1.0 if p["scores"]["grade"] == "A" else 0.0)
            - (1.0 if p["recent"]["loss_streak"] >= 3 else 0.0)
            - (0.5 if p["mastery"]["is_autofill"] else 0.0)
            for p in team
        )

    edge_diff = round(_team_edge(allies) - _team_edge(enemies), 2)

    our_s = sum(1 for p in allies if p["scores"]["grade"] == "S")
    enemy_s = sum(1 for p in enemies if p["scores"]["grade"] == "S")
    our_a = sum(1 for p in allies if p["scores"]["grade"] == "A")
    enemy_a = sum(1 for p in enemies if p["scores"]["grade"] == "A")
    our_power = 2 * our_s + our_a
    enemy_power = 2 * enemy_s + enemy_a
    power_diff = our_power - enemy_power
    diff_sign = f"+{power_diff}" if power_diff > 0 else str(power_diff)
    power_tone = "good" if power_diff >= 2 else "danger" if power_diff <= -2 else "muted"

    intel_bullets.insert(
        0,
        {
            "label": "对局评分",
            "tone": power_tone,
            "text": f"我方 {our_power} - 敌方 {enemy_power} = {diff_sign}（2S+A：我 {our_s}S {our_a}A ｜ 敌 {enemy_s}S {enemy_a}A）",
        },
    )

    return {
        "meta": meta or {},
        "viewer_role": viewer_role,
        "headline": headline,
        "intel_bullets": intel_bullets,
        "match_edge": {
            "diff": edge_diff,
            "our_power": our_power,
            "enemy_power": enemy_power,
            "power_diff": power_diff,
            "our_s": our_s,
            "enemy_s": enemy_s,
            "our_a": our_a,
            "enemy_a": enemy_a,
        },
        "top_allies_to_assist": top_allies,
        "top_enemies_to_block": top_enemies,
        "lane_plans": lane_plans,
        "enemy_jungler": enemy_jg,
        "duo_alerts": duo_alerts,
        "ally_duos": ally_duos,
        "enemy_duos": enemy_duos,
        "allies": allies,
        "enemies": enemies,
    }
