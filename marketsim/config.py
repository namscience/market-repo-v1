"""Simulator configuration.

All market "rules of the game" live in one dataclass so that a run is fully
described by (config, agents, news) -- which is what makes replays deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Optional, Tuple


@dataclass
class SimulatorConfig:
    # Tradable instruments, e.g. ("AAA", "BBB").
    symbols: Tuple[str, ...] = ("AAA",)
    # Opening reference price per symbol for day 0 (default 100.0 for any missing symbol).
    initial_prices: Dict[str, float] = field(default_factory=dict)

    # Minimum price increment. Internally every price is an integer number of ticks,
    # so 100.07 with tick_size 0.01 is stored as 10007 (no float rounding bugs).
    tick_size: float = 0.01
    # Minimum quantity increment (e.g. 100 shares per lot on some exchanges).
    lot_size: int = 1

    # Discrete ticks per trading day/session. Tick t belongs to day t // steps_per_day.
    steps_per_day: int = 100

    # Daily price band (a.k.a. limit up / limit down). With 0.10, limit orders must be
    # priced within +/-10% of the day's reference price (previous close).
    # Set to None to disable the band.
    daily_price_limit_pct: Optional[float] = 0.10

    # T+N settlement: shares bought on day d become sellable on day d + N.
    # N = 0 -> can sell immediately; N = 1 -> can sell from the next day (e.g. China A-shares).
    settlement_t_plus_n: int = 1

    # Proportional fee charged to BOTH buyer and seller on every fill (0.0005 = 5 bps).
    fee_rate: float = 0.0

    # Master random seed (agents and the simulator derive their own RNGs from it).
    seed: int = 42

    # Default starting endowment for each agent (agents may override).
    initial_cash: float = 100_000.0
    initial_positions: Dict[str, int] = field(default_factory=dict)

    # Number of price levels per side shown in each BookSnapshot.
    snapshot_depth: int = 5

    # Keep every trade in Exchange.trade_log (handy for tests/analysis; costs memory).
    keep_trade_log: bool = True

    def __post_init__(self) -> None:
        self.symbols = tuple(self.symbols)
        if not self.symbols:
            raise ValueError("at least one symbol is required")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("duplicate symbols")
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if self.lot_size <= 0:
            raise ValueError("lot_size must be positive")
        if self.steps_per_day <= 0:
            raise ValueError("steps_per_day must be positive")
        if self.settlement_t_plus_n < 0:
            raise ValueError("settlement_t_plus_n must be >= 0")
        if not (0.0 <= self.fee_rate < 1.0):
            raise ValueError("fee_rate must be in [0, 1)")
        if self.daily_price_limit_pct is not None and self.daily_price_limit_pct <= 0:
            raise ValueError("daily_price_limit_pct must be positive or None")
        for sym in self.symbols:
            self.initial_prices.setdefault(sym, 100.0)

    @property
    def price_decimals(self) -> int:
        """Number of decimals implied by tick_size (0.01 -> 2). Used for pretty floats."""
        exp = Decimal(str(self.tick_size)).normalize().as_tuple().exponent
        return max(0, -int(exp))

    @property
    def fee_ppm(self) -> int:
        """fee_rate as integer parts-per-million, so fee math stays in integers."""
        return int(round(self.fee_rate * 1_000_000))
