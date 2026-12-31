"""FundamentalistAgent: trades on the gap between market price and fair value.

Finance rules in plain English
------------------------------
* A Fundamentalist (or News/Value Trader) maintains an internal belief about
  what an asset is *truly* worth ("perceived fair value").
* When a NewsEvent arrives, the agent updates its fair value (positive sentiment
  raises fair value; negative sentiment lowers it).
* If the market price is significantly BELOW fair value, the asset looks cheap ->
  BUY. If the market price is significantly ABOVE fair value -> SELL.
* This role is what actually drives "price discovery" (turning news into prices).
  Later, an LLM API agent can replace just the `_absorb_news` belief update!
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..models import Action, Observation, Side
from .base import BaseAgent


class FundamentalistAgent(BaseAgent):
    def __init__(
        self,
        agent_id: str,
        entry_threshold_pct: float = 0.003,
        news_impact_pct: float = 0.02,
        aggressive_ticks: int = 2,
        trade_lots: int = 3,
        cooldown_ticks: int = 3,
        initial_noise_pct: float = 0.005,
        **kwargs,
    ):
        super().__init__(agent_id, **kwargs)
        self.entry_threshold_pct = entry_threshold_pct
        self.news_impact_pct = news_impact_pct
        self.aggressive_ticks = aggressive_ticks
        self.trade_lots = trade_lots
        self.cooldown_ticks = cooldown_ticks
        self.initial_noise_pct = initial_noise_pct

        self.fair_value: Dict[str, float] = {}
        self._last_trade_tick: Dict[str, int] = {}

    @staticmethod
    def _clamp(ticks: int, limits: Optional[tuple], tick: float) -> int:
        if limits is None:
            return max(1, ticks)
        lo, hi = round(limits[0] / tick), round(limits[1] / tick)
        return min(max(ticks, lo), hi)

    def _update_fair_values(self, obs: Observation) -> None:
        # Initialize each symbol's perceived fair value around its starting reference price.
        for sym, ref in obs.reference_prices.items():
            if sym not in self.fair_value:
                noise = self.rng.uniform(-self.initial_noise_pct, self.initial_noise_pct)
                self.fair_value[sym] = ref * (1.0 + noise)

        # Shift perceived fair value when news arrives (sentiment in [-1, +1]).
        for ev in obs.news:
            targets = [ev.symbol] if ev.symbol in self.fair_value else list(self.fair_value)
            for sym in targets:
                self.fair_value[sym] *= 1.0 + ev.sentiment * self.news_impact_pct

    def on_observation(self, obs: Observation) -> List[Action]:
        self._update_fair_values(obs)
        actions: List[Action] = []
        tick, lot = obs.tick_size, obs.lot_size
        acct = obs.account
        cash_left = acct.available_cash

        for sym, snap in obs.snapshots.items():
            price = snap.mid_price if snap.mid_price is not None else snap.mark_price
            if not price:
                continue
            if obs.timestamp - self._last_trade_tick.get(sym, -10**9) < self.cooldown_ticks:
                continue

            fv = self.fair_value[sym]
            mispricing = (fv - price) / price  # >0 means market is cheap; <0 means expensive
            if abs(mispricing) < self.entry_threshold_pct:
                continue

            limits = obs.price_limits.get(sym)
            # Scale order size slightly with confidence (bigger mispricing -> bigger order).
            scale = min(3, max(1, int(abs(mispricing) / self.entry_threshold_pct)))
            qty = self.trade_lots * scale * lot

            if mispricing > 0:
                # Undervalued -> buy aggressively up to fair value.
                base = snap.best_ask if snap.best_ask is not None else price
                target_ticks = min(int(round(fv / tick)),
                                   int(round(base / tick)) + self.aggressive_ticks)
                px = round(self._clamp(target_ticks, limits, tick) * tick, 10)
                if px * qty <= cash_left:
                    cash_left -= px * qty
                    actions.append(Action.submit(sym, Side.BUY, qty, px))
                    self._last_trade_tick[sym] = obs.timestamp
            else:
                # Overvalued -> sell settled shares down to fair value.
                sellable = acct.sellable_positions.get(sym, 0)
                sell_qty = min(qty, sellable)
                sell_qty -= sell_qty % lot
                if sell_qty > 0:
                    base = snap.best_bid if snap.best_bid is not None else price
                    target_ticks = max(int(round(fv / tick)),
                                       int(round(base / tick)) - self.aggressive_ticks)
                    px = round(self._clamp(target_ticks, limits, tick) * tick, 10)
                    actions.append(Action.submit(sym, Side.SELL, sell_qty, px))
                    self._last_trade_tick[sym] = obs.timestamp

        return actions
