"""TrivialAgent: a noisy liquidity provider / taker that also misbehaves on purpose.

Each tick it (randomly) quotes a bid and an ask around the last mark price,
sometimes crosses the spread with a market order, cancels some of its own resting
orders, and occasionally fires an INVALID request (insufficient cash, out-of-band
price, off-tick price, bad lot, unknown symbol, over-selling, cancelling someone
else's order). The exchange must reject those cleanly without corrupting state.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..models import Action, Observation, Side, OrderType
from .base import BaseAgent

INVALID_KINDS = ("insufficient_cash", "out_of_band", "foreign_cancel", "off_tick",
                 "bad_lot", "zero_qty", "unknown_symbol", "oversell")


class TrivialAgent(BaseAgent):
    def __init__(self, agent_id: str, quote_prob: float = 0.7, market_prob: float = 0.1,
                 cancel_prob: float = 0.3, invalid_prob: float = 0.05, max_lots: int = 5,
                 max_offset_ticks: int = 8, news_sensitivity_ticks: float = 40.0,
                 **kwargs):
        super().__init__(agent_id, **kwargs)
        self.quote_prob = quote_prob
        self.market_prob = market_prob
        self.cancel_prob = cancel_prob
        self.invalid_prob = invalid_prob
        self.max_lots = max_lots
        self.max_offset_ticks = max_offset_ticks
        self.news_sensitivity_ticks = news_sensitivity_ticks
        self._bias: Dict[str, float] = {}       # news-driven shift of the quote center (ticks)
        self._max_seen_order_id = 0
        self.invalid_sent = 0

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _clamp(ticks: int, limits: Optional[tuple], tick: float) -> int:
        if limits is None:
            return max(1, ticks)
        lo, hi = round(limits[0] / tick), round(limits[1] / tick)
        return min(max(ticks, lo), hi)

    def _absorb_news(self, obs: Observation) -> None:
        for sym in self._bias:
            self._bias[sym] *= 0.97  # news impact fades over time
        for ev in obs.news:
            targets = [ev.symbol] if ev.symbol in obs.snapshots else list(obs.snapshots)
            for sym in targets:
                self._bias[sym] = self._bias.get(sym, 0.0) + ev.sentiment * self.news_sensitivity_ticks

    # -------------------------------------------------------------- behaviour
    def on_observation(self, obs: Observation) -> List[Action]:
        rng, tick, lot = self.rng, obs.tick_size, obs.lot_size
        acct = obs.account
        for r in obs.last_results:
            if r.order_id is not None and r.order_id > self._max_seen_order_id:
                self._max_seen_order_id = r.order_id
        self._absorb_news(obs)

        actions: List[Action] = []
        cash_left = acct.available_cash
        for sym, snap in obs.snapshots.items():
            ref = snap.mark_price or obs.reference_prices[sym]
            center = int(round(ref / tick + self._bias.get(sym, 0.0)))
            limits = obs.price_limits.get(sym)
            sellable = acct.sellable_positions.get(sym, 0)

            if rng.random() < self.quote_prob:
                qty = rng.randint(1, self.max_lots) * lot
                bid = self._clamp(center - rng.randint(1, self.max_offset_ticks), limits, tick)
                ask = self._clamp(center + rng.randint(1, self.max_offset_ticks), limits, tick)
                if bid * tick * qty <= cash_left:
                    cash_left -= bid * tick * qty
                    actions.append(Action.submit(sym, Side.BUY, qty, round(bid * tick, 10)))
                if sellable >= qty:
                    sellable -= qty
                    actions.append(Action.submit(sym, Side.SELL, qty, round(ask * tick, 10)))

            if rng.random() < self.market_prob:
                qty = rng.randint(1, self.max_lots) * lot
                if rng.random() < 0.5 + max(-0.4, min(0.4, self._bias.get(sym, 0.0) / 100.0)):
                    actions.append(Action.submit(sym, Side.BUY, qty, order_type=OrderType.MARKET))
                elif sellable >= qty:
                    actions.append(Action.submit(sym, Side.SELL, qty, order_type=OrderType.MARKET))

        if acct.open_order_ids and rng.random() < self.cancel_prob:
            actions.append(Action.cancel_order(rng.choice(acct.open_order_ids)))

        if rng.random() < self.invalid_prob:
            actions.append(self._invalid_action(obs))
        return actions

    def _invalid_action(self, obs: Observation) -> Action:
        """Build a request the exchange MUST reject."""
        self.invalid_sent += 1
        rng, tick, lot = self.rng, obs.tick_size, obs.lot_size
        sym = rng.choice(list(obs.snapshots))
        ref = obs.reference_prices[sym]
        kind = rng.choice(INVALID_KINDS)
        if kind == "insufficient_cash":
            qty = (int(obs.account.cash / ref) * 10 + 1) * lot
            return Action.submit(sym, Side.BUY, qty, ref)
        if kind == "out_of_band":
            limits = obs.price_limits.get(sym)
            if limits is not None:
                return Action.submit(sym, Side.BUY, lot, round(limits[1] + 10 * tick, 10))
            kind = "off_tick"
        if kind == "foreign_cancel":
            own = set(obs.account.open_order_ids)
            for _ in range(5):
                oid = rng.randint(1, max(1, self._max_seen_order_id + 50))
                if oid not in own:
                    return Action.cancel_order(oid)
            return Action.cancel_order(-1)
        if kind == "off_tick":
            return Action.submit(sym, Side.BUY, lot, ref + tick / 3.0)
        if kind == "bad_lot":
            if lot > 1:
                return Action.submit(sym, Side.BUY, lot + 1, ref)
            return Action.submit(sym, Side.BUY, 1.5, ref)  # non-integer quantity
        if kind == "zero_qty":
            return Action.submit(sym, Side.SELL, 0, ref)
        if kind == "unknown_symbol":
            return Action.submit("NOPE", Side.BUY, lot, ref)
        # oversell: more than everything we own
        held = obs.account.positions.get(sym, 0)
        return Action.submit(sym, Side.SELL, (held // lot + 1) * lot, ref)
