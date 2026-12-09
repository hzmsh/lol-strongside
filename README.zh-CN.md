# LOL-STRONGSIDE

[English](./README.md) | **简体中文**

专为**打野（JG）**与**辅助（SUP）**设计的战前决策看板。进入加载界面约 10 秒自动出结果，只保留最关键的信息：

- **双排与突破口：** 自动识别双方双排开黑、连败红温、补位、练英雄与无闪现目标。
- **我方 vs 敌方：** 标出最值得帮的 **1–2 位队友**，以及团战最需要限制的 **1–2 位敌人**。
- **抓人 / 游走顺位：** 极简列出上 / 中 / 下优先级。

> **100% 防封安全：** 仅只读调用拳头官方公开 REST API（`spectator-v5`、`league-v4`、`champion-mastery-v4`、`match-v5`），不接触游戏客户端、内存或 Vanguard。

---

## 评级体系（`S / A / B / C`）

| 评级 | 含义 |
| :---: | :--- |
| **S** | **绝对大腿 / 代练级** — 高胜率 + 明显对位经济/伤害压制 + 本命或连胜 |
| **A** | **强 / 靠谱** — 状态在线，对位数据正向 |
| **B** | **正常** — 符合当前分段平均水平 |
| **C** | **较差 / 易崩** — 状态低迷、连败红温、补位或练英雄 |

*底层模型：* 同局同位置对位差（经济/伤害/补刀/视野/阵亡）、贝叶斯胜率平滑、36 小时半衰期指数时间衰减，以及英雄/分路熟练度评估。

---

## 快速上手（Windows）

1. **安装依赖（Python 3.10+）**
   ```bash
   git clone https://github.com/hzmsh/lol-strongside.git
   cd lol-strongside
   pip install -r requirements.txt
   ```
2. **启动看板**
   双击 `start.bat`（或运行 `python main.py`），浏览器自动打开 `http://127.0.0.1:8765`（右上角支持 **EN / 中文** 切换）。
   *可先点 **Demo / 演示** 体验效果。*
3. **配置 Riot API Key 与账号**
   - 登录 [developer.riotgames.com](https://developer.riotgames.com/) 复制免费 API Key。
   - 点网页右上角 **设置**，填入 API Key 和你的 Riot ID（如 `游戏名` + `NA1`）保存（仅存本地 `.env`，不会上传 GitHub）。
   - **自动扫描默认开启**——进加载界面后会自动刷新看板并提示。

---

*免责声明：本项目为个人开源工具，与 Riot Games 无关，仅以只读方式调用官方公开 API。*
