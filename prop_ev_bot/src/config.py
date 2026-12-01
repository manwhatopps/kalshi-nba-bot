"""Settings, read from the environment (.env). Every default is the safe one: demo, paper, small caps."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:                      # python-dotenv is optional at import time
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PROPBOT_DATA_DIR", ROOT / "data"))

# Kalshi's own documentation (docs.kalshi.com/getting_started/api_environments): the external-api hosts are the
# recommended ones; the older shared hosts still work and are tried if the first is unreachable.
REST = {
    "prod": ["https://external-api.kalshi.com/trade-api/v2", "https://api.elections.kalshi.com/trade-api/v2"],
    "demo": ["https://external-api.demo.kalshi.co/trade-api/v2", "https://demo-api.kalshi.co/trade-api/v2"],
}
WS = {
    "prod": "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
    "demo": "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2",
}


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _b(name: str, default: bool) -> bool:
    return str(os.environ.get(name, str(default))).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    env: str = "demo"
    live_trading_enabled: bool = False
    paper_mode: bool = True
    api_key_id: str = ""
    private_key_path: str = ""
    read_tokens_per_sec: float = 200.0
    write_tokens_per_sec: float = 100.0
    bankroll_usd: float = 1000.0
    kelly_fraction: float = 0.25
    max_bankroll_per_trade_pct: float = 2.0
    max_exposure_per_game_pct: float = 5.0
    max_exposure_per_player_pct: float = 3.0
    max_daily_loss_pct: float = 6.0
    max_open_orders: int = 20
    min_net_ev_pct: float = 3.0
    min_net_ev_pct_combo: float = 5.0
    min_orderbook_liquidity_usd: float = 50.0
    min_contracts: int = 5
    max_net_ev_pct: float = 25.0          # an "edge" bigger than this is treated as a data error, not an opportunity
    max_spread_for_price: float = 0.06    # a market with a wider bid-ask gap has no usable price
    stale_order_seconds: float = 120.0
    odds_api_key: str = ""
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    @property
    def rest_urls(self) -> list[str]:
        return REST[self.env]

    @property
    def ws_url(self) -> str:
        return WS[self.env]


def load(**override) -> Settings:
    env = str(override.pop("env", None) or os.environ.get("KALSHI_ENV", "demo")).lower()
    if env not in REST:
        raise ValueError(f"KALSHI_ENV must be demo or prod, got {env!r}")
    s = Settings(
        env=env, live_trading_enabled=_b("LIVE_TRADING_ENABLED", False), paper_mode=_b("PAPER_MODE", True),
        api_key_id=os.environ.get("KALSHI_API_KEY_ID", ""), private_key_path=os.path.expanduser(os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")),
        read_tokens_per_sec=_f("KALSHI_READ_TOKENS_PER_SEC", 200), write_tokens_per_sec=_f("KALSHI_WRITE_TOKENS_PER_SEC", 100),
        bankroll_usd=_f("BANKROLL_USD", 1000), kelly_fraction=_f("KELLY_FRACTION", 0.25),
        max_bankroll_per_trade_pct=_f("MAX_BANKROLL_PER_TRADE_PCT", 2.0), max_exposure_per_game_pct=_f("MAX_EXPOSURE_PER_GAME_PCT", 5.0),
        max_exposure_per_player_pct=_f("MAX_EXPOSURE_PER_PLAYER_PCT", 3.0), max_daily_loss_pct=_f("MAX_DAILY_LOSS_PCT", 6.0),
        max_open_orders=int(_f("MAX_OPEN_ORDERS", 20)), min_net_ev_pct=_f("MIN_NET_EV_PCT", 3.0), min_net_ev_pct_combo=_f("MIN_NET_EV_PCT_COMBO", 5.0),
        min_orderbook_liquidity_usd=_f("MIN_ORDERBOOK_LIQUIDITY_USD", 50), min_contracts=int(_f("MIN_CONTRACTS", 5)),
        max_net_ev_pct=_f("MAX_NET_EV_PCT", 25.0), max_spread_for_price=_f("MAX_SPREAD_FOR_PRICE", 0.06),
        stale_order_seconds=_f("STALE_ORDER_SECONDS", 120), odds_api_key=os.environ.get("ODDS_API_KEY", ""),
        discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL", ""), telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""))
    return Settings(**{**s.__dict__, **override}) if override else s


def live_orders_allowed(s: Settings, cli_env: str, confirm_live: bool) -> tuple[bool, str]:
    """Real-money orders need four independent yeses: the CLI env, the CLI confirmation, the .env switch and not paper."""
    if cli_env != "prod":
        return False, "demo environment"
    if not confirm_live:
        return False, "--confirm-live was not given"
    if not s.live_trading_enabled:
        return False, "LIVE_TRADING_ENABLED is not true in .env"
    if s.paper_mode:
        return False, "PAPER_MODE is true in .env"
    if s.env != "prod":
        return False, "KALSHI_ENV is not prod in .env"
    return True, "all four production switches are on"
