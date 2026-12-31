"""Settings: repo defaults, then private local overrides."""

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[2]
Tier = Literal["large", "small", "etf", "inverse"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paper(Strict):
    starting_cash: float = Field(gt=0)
    slippage_pct: float = Field(ge=0)
    borrow_fee_annual_pct: dict[str, float]


class Analyst(Strict):
    model: str
    auth: Literal["subscription", "api_key"]
    max_budget_usd: float = Field(gt=0)
    max_articles: int = Field(gt=0, le=25)
    max_words: int = Field(gt=0)
    timeout_seconds: int = Field(gt=0)


class Limits(Strict):
    position_usd: dict[Tier, float]
    short_usd: float
    max_positions: int
    max_small: int
    max_inverse: int
    max_paper_shorts: int
    max_daily_buys_usd: float
    min_confidence: float = Field(ge=0, le=1)
    stop_pct: dict[Tier, float]
    max_hold_days: dict[Tier, int]
    daily_loss_halt_pct: float
    drawdown_halt_pct: float
    max_news_age_hours: float
    max_event_age_sessions: int = Field(ge=0)
    max_quote_age_seconds: float
    max_spread_pct: dict[Tier, float]
    min_price: float
    broad_min_companies: int


class AfterHours(Strict):
    enabled: bool
    confidence_worth: float = Field(ge=0, le=1.5)
    typical_move_pct: dict[Tier, float]


class Config(Strict):
    mode: Literal["paper", "live"]
    paper: Paper
    analyst: Analyst
    limits: Limits
    after_hours: AfterHours


def state_dir() -> Path:
    """Private data lives outside the repo so it cannot be committed by accident."""
    path = Path(os.environ.get("MOONYZ_HOME", "~/.local/state/moonyz")).expanduser()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def _merge(defaults: dict, overrides: dict) -> dict:
    """The defaults, with any setting that also appears in `overrides` replaced, table by table."""
    merged = dict(defaults)
    for key, value in overrides.items():
        both_tables = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_tables else value
    return merged


def load_config() -> Config:
    settings = tomllib.loads((REPO / "config.toml").read_text())
    # The user's private settings win over the defaults in the repo.
    local = state_dir() / "config.local.toml"
    if local.exists():
        settings = _merge(settings, tomllib.loads(local.read_text()))
    return Config.model_validate(settings)


def load_env() -> dict[str, str]:
    """Read KEY=value lines from the private .env. Values are never logged."""
    path = state_dir() / ".env"
    if not path.exists():
        return {}
    # Skip comments and anything that is not a setting.
    pairs = (
        line.split("=", 1)
        for line in path.read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    return {name.strip(): value.strip().strip("\"'") for name, value in pairs}
