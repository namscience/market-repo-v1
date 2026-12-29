"""RSIAgent: a classic mean-reversion strategy on the Relative Strength Index.

RSI in one paragraph
--------------------
Look at the last N price changes. Average the up-moves ("gains") and the
down-moves ("losses"). RS = avg_gain / avg_loss and RSI = 100 - 100 / (1 + RS),
which lives in [0, 100]. RSI near 100 means prices have mostly been rising
("overbought"); near 0 means mostly falling ("oversold"). A mean-reversion trader
BUYS when RSI < oversold (e.g. 30) and SELLS when RSI > overbought (e.g. 70).

We use Wilder's smoothing: after the first N changes are averaged, each new change
updates the averages as avg = (avg * (N - 1) + new) / N.

The agent only uses the t-1 snapshots it is given (no peeking), samples one price
per tick (last trade, else mark), and trades with marketable limit orders priced
at the opposite best quote so it never pays more than the visible price.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..models import Action, Observation, Side
from .base import BaseAgent


class _RSIState:
    __slots__ = ("last_price", "avg_gain", "avg_loss", "n", "sum_gain", "sum_loss", "last_ts")

    def __init__(self):
        self.last_price: Optional[float] = None
        self.avg_gain = 0.0
        self.avg_loss = 0.0
        self.n = 0              # number of price changes seen
        self.sum_gain = 0.0     # used only for the first `period` changes
        self.sum_loss = 0.0
        self.last_ts = -10**9


class RSIAgent(BaseAgent):
    def __init__(self, agent_id: str, period: int = 14, oversold: float = 30.0,
                 overbought: float = 70.0, trade_lots: int = 2, max_position_lots: int = 50,
                 cooldown_ticks: int = 5, **kwargs):
        super().__init__(agent_id, **kwargs)
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.trade_lots = trade_lots
        self.max_position_lots = max_position_lots
        self.cooldown_ticks = cooldown_ticks
        self._state: Dict[str, _RSIState] = {}
        self._last_trade_tick: Dict[str, int] = {}
        self.rsi_values: Dict[str, Optional[float]] = {}

    def update(self, symbol: str, price: float, ts: int) -> Optional[float]:
        """Feed one price observation; return the current RSI (None while warming up)."""
        st = self._state.setdefault(symbol, _RSIState())
        if ts <= st.last_ts:          # never double-count the same snapshot
            return self.rsi_values.get(symbol)
        st.last_ts = ts
        if st.last_price is None:
            st.last_price = price
            return None
        change = price - st.last_price
        st.last_price = price
        gain, loss = max(change, 0.0), max(-change, 0.0)
        st.n += 1
        N = self.period
        if st.n <= N:                 # warm-up: simple average of the first N changes
            st.sum_gain += gain
            st.sum_loss += loss
            if st.n < N:
                return None
            st.avg_gain, st.avg_loss = st.sum_gain / N, st.sum_loss / N
        else:                         # Wilder smoothing
            st.avg_gain = (st.avg_gain * (N - 1) + gain) / N
            st.avg_loss = (st.avg_loss * (N - 1) + loss) / N
        if st.avg_loss == 0.0:
            rsi = 50.0 if st.avg_gain == 0.0 else 100.0
        else:
            rs = st.avg_gain / st.avg_loss
            rsi = 100.0 - 100.0 / (1.0 + rs)
        self.rsi_values[symbol] = rsi
        return rsi

    def on_observation(self, obs: Observation) -> List[Action]:
        actions: List[Action] = []
        lot = obs.lot_size
        for sym, snap in obs.snapshots.items():
            price = snap.last_price if snap.last_price is not None else snap.mark_price
            if not price:
                continue
            rsi = self.update(sym, price, snap.timestamp)
            if rsi is None:
                continue
            if obs.timestamp - self._last_trade_tick.get(sym, -10**9) < self.cooldown_ticks:
                continue
            qty = self.trade_lots * lot
            position = obs.account.positions.get(sym, 0)
            limits = obs.price_limits.get(sym)

            if rsi < self.oversold and snap.best_ask is not None \
                    and position + qty <= self.max_position_lots * lot:
                # Oversold -> buy at the visible best ask (marketable limit).
                px = snap.best_ask
                if limits is None or limits[0] <= px <= limits[1]:
                    if px * qty <= obs.account.available_cash:
                        actions.append(Action.submit(sym, Side.BUY, qty, px))
                        self._last_trade_tick[sym] = obs.timestamp
            elif rsi > self.overbought and snap.best_bid is not None:
                # Overbought -> sell what we can (only settled, unreserved shares).
                sell_qty = min(qty, obs.account.sellable_positions.get(sym, 0))
                sell_qty -= sell_qty % lot
                px = snap.best_bid
                if sell_qty > 0 and (limits is None or limits[0] <= px <= limits[1]):
                    actions.append(Action.submit(sym, Side.SELL, sell_qty, px))
                    self._last_trade_tick[sym] = obs.timestamp
        return actions
