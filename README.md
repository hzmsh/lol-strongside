# LOL-STRONGSIDE

**English** | [简体中文](./README.zh-CN.md)

A lightweight, **100% Riot-API-compliant** pre-game tactical dashboard for **Jungle** and **Support** players. Scans your live loading screen in ~10 seconds and surfaces only what matters:

- **Duos & Weak Links:** Detects premade duos (both teams), losing-streak tilt, autofills, first-time champions, and missing Flash.
- **Our Side vs. Their Side:** Highlights the top **1–2 allies** to play around and top **1–2 enemies** to shut down in teamfights.
- **Lane Priority:** Clean `TOP / MID / BOT` gank or roam order.

> **Zero ban risk:** Read-only official Riot REST API (`spectator-v5`, `league-v4`, `champion-mastery-v4`, `match-v5`). Never touches the League client, memory, or Vanguard.

---

## Tier Grading (`S / A / B / C`)

| Tier | Meaning |
| :---: | :--- |
| **S** | **Def Smurf / Hard Carry** — ≥ 70% recent WR (≥ 5g) or ≥ 65% season WR (≥ 20g) **with positive econ/damage impact** (filters out carried passengers) |
| **A** | **Strong Carry** — ≥ 60% WR with positive lane impact, or ≥ 55% WR with strong gold/damage advantage (can carry if fed) |
| **B** | **Normal** — Average performance for current elo |
| **C** | **Bad** — Struggling, tilted, autofilled, or high-death liability |

*Under the hood:* Within-match lane-opponent differentials (gold/dmg/CS/vision/deaths vs. direct opponent), Empirical Bayes win-rate shrinkage, exponential time decay (36h half-life), and champion/role mastery scoring.

---

## Quick Start (Windows)

1. **Install dependencies (Python 3.10+)**
   ```bash
   git clone https://github.com/hzmsh/lol-strongside.git
   cd lol-strongside
   pip install -r requirements.txt
   ```
2. **Launch dashboard**
   Double-click `start.bat` (or run `python main.py`). Your browser opens `http://127.0.0.1:8765` (supports **EN / 中文** toggle).
   *Click **Demo** to preview immediately.*
3. **Connect your Riot API Key & Riot ID**
   - Sign in at [developer.riotgames.com](https://developer.riotgames.com/) and copy a free API key.
   - Open **Settings** on the dashboard, enter your API key and Riot ID (e.g., `GameName` + `NA1`), and save (stored only in local `.env`, gitignored).
   - **Auto-scan is enabled by default**—once you enter a loading screen, the dashboard updates automatically.

---

*Disclaimer: `lol-strongside` is not endorsed by Riot Games and does not reflect the views or opinions of Riot Games.*
