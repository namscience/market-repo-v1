"""MomentumAgent: trend-follower that buys rising prices and sells falling prices.

Finance rules in plain English
------------------------------
* A Momentum Trader ignores news headlines and only watches recent price trends:
  compare the current price to the price `lookback` ticks ago.
* If the price rose above `threshold_pct`, bet that the trend continues -> BUY.
* If the price fell below `-threshold_pct`, bet that the drop continues -> SELL.
* In real markets (and in simulations), Momentum Traders create positive feedback
  loops: they amplify price moves and are a major cause of "overshoot" and
  "volatility clustering".
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

from ..models import Action, Observation, Side
from .base import BaseAgent


class MomentumAgent(BaseAgent):
    def __init__(
        self,
        agent_id: str,
        lookback: int = 5,
        threshold_pct: float = 0.002,
        trade_lots: int = 2,
        aggressive_ticks: int = 1,
        cooldown_ticks: int = 4,
        **kwargs,
    ):
        super().__init__(agent_id, **kwargs)
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        self.lookback = lookback
        self.threshold_pct = threshold_pct
        self.trade_lots = trade_lots
        self.aggressive_ticks = aggressive_ticks
        self.cooldown_ticks = cooldown_ticks

        self._history: Dict[str, Deque[float]] = {}
        self._last_trade_tick: Dict[str, int] = {}

    @staticmethod
    def _clamp(ticks: int, limits: Optional[tuple], tick: float) -> int:
        if limits is None:
            return max(1, ticks)
        lo, hi = round(limits[0] / tick), round(limits[1] / tick)
        return min(max(ticks, lo), hi)

    def on_observation(self, obs: Observation) -> List[Action]:
        actions: List[Action] = []
        tick, lot = obs.tick_size, obs.lot_size
        acct = obs.account
        cash_left = acct.available_cash

        for sym, snap in obs.snapshots.items():
            price = snap.last_price if snap.last_price is not None else snap.mark_price
            if not price:
                continue
            hist = self._history.setdefault(sym, deque(maxlen=self.lookback + 1))
            hist.append(price)
            if len(hist) <= self.lookback:
                continue
            if obs.timestamp - self._last_trade_tick.get(sym, -10**9) < self.cooldown_ticks:
                continue

            ret = (hist[-1] - hist[0]) / hist[0]
            if abs(ret) < self.threshold_pct:
                continue

            limits = obs.price_limits.get(sym)
            qty = self.trade_lots * lot

            if ret > 0:
                base = snap.best_ask if snap.best_ask is not None else price
                px_ticks = self._clamp(int(round(base / tick)) + self.aggressive_ticks, limits, tick)
                px = round(px_ticks * tick, 10)
                if px * qty <= cash_left:
                    cash_left -= px * qty
                    actions.append(Action.submit(sym, Side.BUY, qty, px))
                    self._last_trade_tick[sym] = obs.timestamp
            else:
                sellable = acct.sellable_positions.get(sym, 0)
                sell_qty = min(qty, sellable)
                sell_qty -= sell_qty % lot
                if sell_qty > 0:
                    base = snap.best_bid if snap.best_bid is not None else price
                    px_ticks = self._clamp(int(round(base / tick)) - self.aggressive_ticks, limits, tick)
                    px = round(px_ticks * tick, 10)
                    actions.append(Action.submit(sym, Side.SELL, sell_qty, px))
                    self._last_trade_tick[sym] = obs.timestamp

        return actions
