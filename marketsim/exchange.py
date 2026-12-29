"""Exchange + broker: pre-trade risk checks, matching, settlement and marking.

Finance rules implemented here (beginner notes)
-----------------------------------------------
* Reservation: when a BUY limit order rests in the book, the cash it could spend
  (quantity x limit price + fee) is "reserved" (locked). When a SELL order rests,
  the shares are reserved. Reserved cash/shares cannot back a second order, so an
  agent can never promise the same money or stock twice.
      available_cash   = cash - reserved_cash
      sellable_shares  = settled shares - shares reserved by resting sells
* Market-buy protection: a market buy has no price limit, so we cannot reserve
  for it up front. Instead the matcher is given the buyer's available cash as a
  budget and stops walking the book when the next share would be unaffordable.
* T+N settlement: shares bought on day d only become *sellable* on day d + N.
  (Cash from sales is usable immediately in v1.)
* Daily price band: limit prices must lie within +/-pct of the day's reference
  price (the previous close). Orders outside the band are rejected.
* Mark-to-market: at every step each account's equity is recomputed as
  cash + sum(position x mark price), i.e. holdings valued at current fair prices.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import SimulatorConfig
from .models import (AccountView, Action, ActionType, CancelOrder, Order, OrderStatus,
                     OrderType, RequestResult, Side, Trade, compute_fee)
from .order_book import OrderBook


class Account:
    """Internal (mutable) account. All money values are integer cash-ticks."""

    __slots__ = ("agent_id", "cash", "reserved_cash", "positions", "reserved_qty",
                 "unsettled", "unsettled_total", "open_orders", "equity")

    def __init__(self, agent_id: str, cash: int, positions: Dict[str, int],
                 symbols: Sequence[str]):
        self.agent_id = agent_id
        self.cash = cash
        self.reserved_cash = 0
        self.positions = {s: int(positions.get(s, 0)) for s in symbols}
        self.reserved_qty = {s: 0 for s in symbols}
        # Unsettled buys per symbol: deque of [sellable_from_day, qty] (oldest first).
        self.unsettled: Dict[str, Deque[List[int]]] = {s: deque() for s in symbols}
        self.unsettled_total = {s: 0 for s in symbols}
        self.open_orders: Dict[int, Order] = {}
        self.equity = float(cash)

    @property
    def available_cash(self) -> int:
        return self.cash - self.reserved_cash

    def sellable(self, symbol: str) -> int:
        return self.positions[symbol] - self.unsettled_total[symbol] - self.reserved_qty[symbol]


class Exchange:
    def __init__(self, config: SimulatorConfig):
        self.config = config
        self.tick_size = config.tick_size
        self.lot_size = config.lot_size
        self.fee_ppm = config.fee_ppm
        self._decimals = config.price_decimals
        self.symbols = config.symbols

        self.reference_ticks: Dict[str, int] = {}
        for sym in self.symbols:
            ref = self.price_to_ticks(config.initial_prices[sym])
            if ref is None or ref <= 0:
                raise ValueError(f"initial price for {sym} must be positive and on the tick grid")
            self.reference_ticks[sym] = ref
        self.books: Dict[str, OrderBook] = {
            s: OrderBook(s, config.tick_size, config.lot_size, self.reference_ticks[s],
                         self._decimals)
            for s in self.symbols
        }
        self.bands: Dict[str, Optional[Tuple[int, int]]] = {}
        self.accounts: Dict[str, Account] = {}
        self.day = 0

        self._next_order_id = 1
        self._next_seq = 1
        self._next_trade_id = 1
        self._live_orders: Dict[int, Order] = {}  # every resting order, any symbol

        self.trade_log: List[Trade] = []
        self.tick_trades: List[Trade] = []
        self.fees_collected = 0      # cash-ticks
        self.marks: Dict[str, float] = {}
        self.reject_reasons: Counter = Counter()
        self.stats = Counter()
        self._compute_bands()

    # ------------------------------------------------------------ conversions
    def price_to_ticks(self, price) -> Optional[int]:
        """Float price -> integer ticks, or None if not on the tick grid."""
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price):
            return None
        ticks = int(round(price / self.tick_size))
        if abs(ticks * self.tick_size - price) > 1e-9 * max(1.0, abs(price)):
            return None
        return ticks

    def ticks_to_price(self, ticks: Optional[float]) -> Optional[float]:
        return None if ticks is None else round(ticks * self.tick_size, self._decimals + 1)

    def cash_to_float(self, cash_ticks: float) -> float:
        return round(cash_ticks * self.tick_size, self._decimals + 2)

    # --------------------------------------------------------------- accounts
    def register_agent(self, agent_id: str, cash: Optional[float] = None,
                       positions: Optional[Dict[str, int]] = None) -> None:
        if agent_id in self.accounts:
            raise ValueError(f"duplicate agent id {agent_id!r}")
        cash = self.config.initial_cash if cash is None else cash
        positions = self.config.initial_positions if positions is None else positions
        if cash < 0 or any(q < 0 for q in positions.values()):
            raise ValueError("initial cash/positions must be non-negative")
        self.accounts[agent_id] = Account(agent_id, int(round(cash / self.tick_size)),
                                          positions, self.symbols)

    def account_view(self, agent_id: str) -> AccountView:
        a = self.accounts[agent_id]
        c = self.cash_to_float
        return AccountView(
            agent_id=agent_id,
            cash=c(a.cash),
            available_cash=c(a.available_cash),
            positions=dict(a.positions),
            sellable_positions={s: a.sellable(s) for s in self.symbols},
            equity=c(a.equity),
            reserved_cash=c(a.reserved_cash),
            open_order_ids=tuple(a.open_orders),
        )

    # ------------------------------------------------------------- day cycle
    def _compute_bands(self) -> None:
        pct = self.config.daily_price_limit_pct
        for sym, ref in self.reference_ticks.items():
            if pct is None:
                self.bands[sym] = None
            else:
                lo = max(1, math.ceil(ref * (1.0 - pct) - 1e-9))
                hi = math.floor(ref * (1.0 + pct) + 1e-9)
                self.bands[sym] = (lo, hi)

    def price_limits(self) -> Dict[str, Optional[Tuple[float, float]]]:
        tp = self.ticks_to_price
        return {s: None if b is None else (tp(b[0]), tp(b[1])) for s, b in self.bands.items()}

    def reference_prices(self) -> Dict[str, float]:
        return {s: self.ticks_to_price(t) for s, t in self.reference_ticks.items()}

    def begin_day(self, day: int) -> None:
        """Open a session: new reference prices/bands, and T+N settlement of old buys."""
        self.day = day
        for sym, book in self.books.items():
            book.reference_price_ticks = self.reference_ticks[sym]
        self._compute_bands()
        # T+N: shares bought on day d were tagged "sellable from day d+N".
        for acct in self.accounts.values():
            for sym, q in acct.unsettled.items():
                while q and q[0][0] <= day:
                    _, qty = q.popleft()
                    acct.unsettled_total[sym] -= qty

    def end_day(self) -> None:
        """Close a session: record closing prices and cancel all resting (day) orders."""
        for sym, book in self.books.items():
            close = book.mark_price_ticks()
            if close is not None:
                self.reference_ticks[sym] = max(1, int(round(close)))
            for order in book.cancel_all():
                self._release(order)

    # --------------------------------------------------------------- requests
    def _reject(self, agent_id: str, atype: ActionType, reason: str, t: int,
                order_id: Optional[int] = None) -> RequestResult:
        self.reject_reasons[reason] += 1
        self.stats["rejected"] += 1
        return RequestResult(agent_id, atype, False, reason, t, order_id, OrderStatus.REJECTED)

    def process_batch(self, requests: Iterable[Tuple[str, Action]], timestamp: int) -> List[RequestResult]:
        """Process (agent_id, Action) pairs in arrival order. Trades -> self.tick_trades."""
        self.tick_trades = []
        results = []
        for agent_id, action in requests:
            results.append(self.handle(agent_id, action, timestamp))
        return results

    def handle(self, agent_id: str, action: Action, timestamp: int) -> RequestResult:
        self.stats["requests"] += 1
        if not isinstance(action, Action):
            return self._reject(agent_id, ActionType.HOLD, "malformed action", timestamp)
        if action.type is ActionType.SUBMIT:
            return self.submit(agent_id, action.order, timestamp)
        if action.type is ActionType.CANCEL:
            return self.cancel(agent_id, action.cancel, timestamp)
        if action.type is ActionType.HOLD:
            self.stats["holds"] += 1
            return RequestResult(agent_id, ActionType.HOLD, True, "hold", timestamp)
        return self._reject(agent_id, ActionType.HOLD, "unknown action type", timestamp)

    def submit(self, agent_id: str, req: Order, t: int) -> RequestResult:
        S = ActionType.SUBMIT
        acct = self.accounts.get(agent_id)
        if acct is None:
            return self._reject(agent_id, S, "unknown agent", t)
        if not isinstance(req, Order):
            return self._reject(agent_id, S, "malformed order", t)
        book = self.books.get(req.symbol)
        if book is None:
            return self._reject(agent_id, S, "unknown symbol", t)
        qty = req.quantity
        if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
            return self._reject(agent_id, S, "quantity must be a positive integer", t)
        if qty % self.lot_size:
            return self._reject(agent_id, S, "quantity not a multiple of lot_size", t)
        if not isinstance(req.side, Side) or not isinstance(req.order_type, OrderType):
            return self._reject(agent_id, S, "invalid side or order type", t)

        is_limit = req.order_type is OrderType.LIMIT
        price_ticks = None
        if is_limit:
            if req.price is None:
                return self._reject(agent_id, S, "limit order needs a price", t)
            price_ticks = self.price_to_ticks(req.price)
            if price_ticks is None:
                return self._reject(agent_id, S, "price not on tick grid", t)
            if price_ticks <= 0:
                return self._reject(agent_id, S, "price must be positive", t)
            band = self.bands[req.symbol]
            if band is not None and not (band[0] <= price_ticks <= band[1]):
                return self._reject(agent_id, S, "price outside daily band", t)

        # Fresh internal copy: the agent keeps no reference to engine state.
        order = Order(symbol=req.symbol, side=req.side, quantity=qty,
                      order_type=req.order_type, price=req.price if is_limit else None,
                      agent_id=agent_id, price_ticks=price_ticks, timestamp=t, remaining=qty)

        budget = None
        if order.side is Side.BUY:
            if is_limit:
                # Reservation: lock the worst-case cost (limit price) plus fee.
                notional = qty * price_ticks
                need = notional + compute_fee(notional, self.fee_ppm)
                if acct.available_cash < need:
                    return self._reject(agent_id, S, "insufficient cash", t)
                acct.reserved_cash += need
                order.reserved_cash = need
            else:
                budget = acct.available_cash
                if budget <= 0:
                    return self._reject(agent_id, S, "insufficient cash", t)
        else:
            if acct.sellable(order.symbol) < qty:
                return self._reject(agent_id, S, "insufficient sellable shares", t)
            acct.reserved_qty[order.symbol] += qty
            order.reserved_qty = qty

        # Admitted: assign identity + time priority.
        order.order_id = self._next_order_id
        self._next_order_id += 1
        order.seq = self._next_seq
        self._next_seq += 1
        self.stats["accepted"] += 1

        fills = book.match(order, t, cash_budget=budget, fee_ppm=self.fee_ppm)
        if fills:
            taker_rem = qty
            for maker, q, p in fills:
                taker_rem -= q
                self._settle(order, taker_rem, maker, q, p, t)

        if order.remaining == 0:
            order.status = OrderStatus.FILLED
            reason = "filled"
        elif is_limit:
            book.rest(order)
            self._live_orders[order.order_id] = order
            acct.open_orders[order.order_id] = order
            reason = "resting"
        else:
            # Market orders never rest: cancel the unfilled remainder.
            order.status = OrderStatus.CANCELLED
            self._release(order)
            reason = "market remainder cancelled"
        return RequestResult(agent_id, S, True, reason, t, order.order_id, order.status,
                             order.filled)

    def _settle(self, taker: Order, taker_rem_after: int, maker: Order, q: int, p: int,
                t: int) -> None:
        """Move cash and shares for one fill of q shares at price p (maker's price)."""
        if taker.side is Side.BUY:
            buy, buy_rem, sell = taker, taker_rem_after, maker
        else:
            buy, buy_rem, sell = maker, maker.remaining, taker
        buyer = self.accounts[buy.agent_id]
        seller = self.accounts[sell.agent_id]
        sym = taker.symbol
        notional = q * p
        fee = compute_fee(notional, self.fee_ppm)

        # Buyer: shrink the reservation to what the remaining quantity still needs.
        if buy.order_type is OrderType.LIMIT:
            rem_notional = buy_rem * buy.price_ticks
            need_after = rem_notional + compute_fee(rem_notional, self.fee_ppm)
            buyer.reserved_cash -= buy.reserved_cash - need_after
            buy.reserved_cash = need_after
        buyer.cash -= notional + fee
        buyer.positions[sym] += q
        n = self.config.settlement_t_plus_n
        if n > 0:  # T+N: these shares are not sellable until day + N
            buyer.unsettled[sym].append([self.day + n, q])
            buyer.unsettled_total[sym] += q

        # Seller: deliver reserved shares, receive proceeds minus fee.
        seller.cash += notional - fee
        seller.positions[sym] -= q
        seller.reserved_qty[sym] -= q
        sell.reserved_qty -= q

        self.fees_collected += 2 * fee
        if maker.remaining == 0:
            self._live_orders.pop(maker.order_id, None)
            self.accounts[maker.agent_id].open_orders.pop(maker.order_id, None)

        fee_f = self.cash_to_float(fee)
        trade = Trade(
            trade_id=self._next_trade_id, symbol=sym, timestamp=t, price_ticks=p,
            price=round(p * self.tick_size, self._decimals), quantity=q,
            buyer_id=buy.agent_id, seller_id=sell.agent_id,
            buy_order_id=buy.order_id, sell_order_id=sell.order_id,
            maker_order_id=maker.order_id, taker_order_id=taker.order_id,
            aggressor=taker.side, buyer_fee=fee_f, seller_fee=fee_f,
        )
        self._next_trade_id += 1
        self.tick_trades.append(trade)
        if self.config.keep_trade_log:
            self.trade_log.append(trade)
        self.stats["trades"] += 1
        self.stats["volume"] += q

    def _release(self, order: Order) -> None:
        """Unlock whatever cash/shares a dead (cancelled) order still reserves."""
        acct = self.accounts[order.agent_id]
        if order.reserved_cash:
            acct.reserved_cash -= order.reserved_cash
            order.reserved_cash = 0
        if order.reserved_qty:
            acct.reserved_qty[order.symbol] -= order.reserved_qty
            order.reserved_qty = 0
        self._live_orders.pop(order.order_id, None)
        acct.open_orders.pop(order.order_id, None)

    def cancel(self, agent_id: str, req: CancelOrder, t: int) -> RequestResult:
        C = ActionType.CANCEL
        if agent_id not in self.accounts:
            return self._reject(agent_id, C, "unknown agent", t)
        if not isinstance(req, CancelOrder) or isinstance(req.order_id, bool) \
                or not isinstance(req.order_id, int):
            return self._reject(agent_id, C, "malformed cancel", t)
        live = self._live_orders.get(req.order_id)
        if live is None:
            return self._reject(agent_id, C, "unknown or inactive order", t, req.order_id)
        order, reason = self.books[live.symbol].cancel(req.order_id, agent_id)  # owner check
        if order is None:
            return self._reject(agent_id, C, reason, t, req.order_id)
        self._release(order)
        self.stats["cancelled"] += 1
        return RequestResult(agent_id, C, True, "cancelled", t, order.order_id,
                             OrderStatus.CANCELLED, order.filled)

    # --------------------------------------------------------- mark-to-market
    def mark_exchange(self, timestamp: int) -> Dict[str, float]:
        """Update mark prices and every account's equity = cash + sum(pos x mark)."""
        mark_ticks = {s: (b.mark_price_ticks() or 0.0) for s, b in self.books.items()}
        items = list(mark_ticks.items())
        for acct in self.accounts.values():
            pos = acct.positions
            acct.equity = acct.cash + sum(pos[s] * m for s, m in items)
        self.marks = {s: self.ticks_to_price(m) for s, m in mark_ticks.items()}
        return self.marks

    # ------------------------------------------------------------------ audit
    def total_cash_ticks(self) -> int:
        return sum(a.cash for a in self.accounts.values()) + self.fees_collected

    def total_shares(self) -> Dict[str, int]:
        return {s: sum(a.positions[s] for a in self.accounts.values()) for s in self.symbols}

    def audit(self) -> List[str]:
        """Return a list of invariant violations (empty list == healthy)."""
        errors = []
        for a in self.accounts.values():
            res_cash = sum(o.reserved_cash for o in a.open_orders.values())
            if res_cash != a.reserved_cash:
                errors.append(f"{a.agent_id}: reserved_cash {a.reserved_cash} != orders {res_cash}")
            if a.cash < 0 or a.available_cash < 0:
                errors.append(f"{a.agent_id}: negative cash {a.cash} / available {a.available_cash}")
            for s in self.symbols:
                res_q = sum(o.reserved_qty for o in a.open_orders.values() if o.symbol == s)
                if res_q != a.reserved_qty[s]:
                    errors.append(f"{a.agent_id}/{s}: reserved_qty mismatch")
                if a.positions[s] < 0 or a.sellable(s) < 0:
                    errors.append(f"{a.agent_id}/{s}: negative position/sellable")
        for s, b in self.books.items():
            bb, ba = b.best_bid_ticks(), b.best_ask_ticks()
            if bb is not None and ba is not None and bb >= ba:
                errors.append(f"{s}: crossed book {bb} >= {ba}")
        return errors
