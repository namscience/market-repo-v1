"""MarketMakerAgent: provides two-sided liquidity (bid & ask) and earns the spread.

Finance rules in plain English
------------------------------
* A Market Maker does NOT try to predict whether a stock will go up or down.
  Instead, it posts BOTH a buy price (bid) and a sell price (ask) around the
  current mid-price and earns the small gap ("spread") between them.
* Inventory risk: if too many people sell to the Market Maker, it ends up
  holding a pile of shares. If the price drops, it loses money! To fix this,
  it shifts ("skews") its reservation price DOWN when holding too much stock
  (making its ask cheaper so people buy from it) and UP when holding too little.
* Volatility widening: when recent price moves get large (e.g. right after
  breaking news), the Market Maker widens its spread to protect itself from
  informed traders ("adverse selection").
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

from ..models import Action, Observation, Side
from .base import BaseAgent


class MarketMakerAgent(BaseAgent):
    def __init__(
        self,
        agent_id: str,
        half_spread_ticks: int = 2,
        num_levels: int = 2,
        level_spacing_ticks: int = 2,
        order_lots: int = 2,
        inventory_skew_per_lot: float = 0.05,
        max_skew_ticks: int = 6,
        vol_lookback: int = 10,
        vol_spread_mult: float = 1.0,
        refresh_interval: int = 2,
        **kwargs,
    ):
        super().__init__(agent_id, **kwargs)
        self.half_spread_ticks = half_spread_ticks
        self.num_levels = num_levels
        self.level_spacing_ticks = level_spacing_ticks
        self.order_lots = order_lots
        self.inventory_skew_per_lot = inventory_skew_per_lot
        self.max_skew_ticks = max_skew_ticks
        self.vol_lookback = vol_lookback
        self.vol_spread_mult = vol_spread_mult
        self.refresh_interval = refresh_interval

        self._anchor_inventory: Dict[str, int] = {}
        self._recent_prices: Dict[str, Deque[float]] = {}

    @staticmethod
    def _clamp(ticks: int, limits: Optional[tuple], tick: float) -> int:
        if limits is None:
            return max(1, ticks)
        lo, hi = round(limits[0] / tick), round(limits[1] / tick)
        return min(max(ticks, lo), hi)

    def _recent_vol_ticks(self, sym: str, price: float, tick: float) -> float:
        hist = self._recent_prices.setdefault(sym, deque(maxlen=self.vol_lookback + 1))
        hist.append(price)
        if len(hist) < 2:
            return 0.0
        diffs = [abs(hist[i] - hist[i - 1]) / tick for i in range(1, len(hist))]
        return sum(diffs) / len(diffs)

    def on_observation(self, obs: Observation) -> List[Action]:
        # Refresh quotes every `refresh_interval` ticks to keep book clean without spamming.
        if obs.timestamp % self.refresh_interval != 0:
            return []

        actions: List[Action] = []
        tick, lot = obs.tick_size, obs.lot_size
        acct = obs.account

        # Step 1: Cancel old resting quotes before posting updated ones.
        for oid in acct.open_order_ids:
            actions.append(Action.cancel_order(oid))

        cash_left = acct.cash  # old buy reservations will be freed by the cancels above
        for sym, snap in obs.snapshots.items():
            mid = snap.mid_price if snap.mid_price is not None else snap.mark_price
            if not mid:
                continue
            mid_ticks = int(round(mid / tick))
            limits = obs.price_limits.get(sym)

            # Anchor inventory on the first tick so skew measures drift from starting holdings.
            pos = acct.positions.get(sym, 0)
            anchor = self._anchor_inventory.setdefault(sym, pos)
            inv_diff_lots = (pos - anchor) / lot
            skew = int(round(inv_diff_lots * self.inventory_skew_per_lot))
            skew = max(-self.max_skew_ticks, min(self.max_skew_ticks, skew))

            # Reservation price: shift DOWN when holding excess inventory, UP when short of target.
            res_ticks = mid_ticks - skew

            # Widen spread when recent tick-to-tick moves are large.
            vol_ticks = self._recent_vol_ticks(sym, mid, tick)
            half_spr = max(1, int(round(self.half_spread_ticks + self.vol_spread_mult * vol_ticks)))

            qty = self.order_lots * lot
            # Available shares after cancels: settled shares = total - unsettled
            # (Conservative proxy: sellable_positions + shares freed isn't exposed directly,
            # so use sellable_positions if no cancels, or positions if T+0; exchange still enforces.)
            sell_budget = acct.positions.get(sym, 0)

            for lvl in range(self.num_levels):
                offset = half_spr + lvl * self.level_spacing_ticks
                bid_ticks = self._clamp(res_ticks - offset, limits, tick)
                ask_ticks = self._clamp(res_ticks + offset, limits, tick)
                if bid_ticks >= ask_ticks:
                    continue

                bid_px = round(bid_ticks * tick, 10)
                ask_px = round(ask_ticks * tick, 10)

                if bid_px * qty <= cash_left:
                    cash_left -= bid_px * qty
                    actions.append(Action.submit(sym, Side.BUY, qty, bid_px))
                if sell_budget >= qty:
                    sell_budget -= qty
                    actions.append(Action.submit(sym, Side.SELL, qty, ask_px))

        return actions
