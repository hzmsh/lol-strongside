"""Entry point for lol-strongside local tactical dashboard."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from app.config import load_config


def _open_browser_later(url: str, delay: float = 1.0) -> None:
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="lol-strongside 本地战前战术看板")
    parser.add_argument("--host", default=cfg.app_host, help="绑定地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=cfg.app_port, help="端口（默认 8765）")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("  LOL-STRONGSIDE · 英雄联盟战前战术决策看板（100% 官方 API）")
    print(f"  本地地址: {url}")
    print("  安全说明: 纯只读官方接口，不接触游戏客户端与 Vanguard")
    print("=" * 60)

    if not args.no_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run("app.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
