"""Continuous limit order book with price-time priority.

Data structures (per side):
  * a heap of price levels (bids stored as -price so the heap top is the best bid),
  * a dict price -> deque of orders (FIFO = time priority inside a level),
  * a dict price -> live quantity (kept exact, so snapshots never scan deques).

Cancellation is lazy and O(1): we mark the order CANCELLED, subtract its quantity
from the level total and forget it. The stale deque entry is skipped when it
reaches the front of the queue; an empty price level is dropped from the heap
when it reaches the top.

The book only *matches*; all money/share accounting lives in the Exchange.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from .models import BookSnapshot, Order, OrderStatus, OrderType, Side, compute_fee

Fill = Tuple[Order, int, int]  # (maker order, quantity, price_ticks)


class OrderBook:
    def __init__(self, symbol: str, tick_size: float = 0.01, lot_size: int = 1,
                 reference_price_ticks: Optional[int] = None, price_decimals: int = 2):
        self.symbol = symbol
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.reference_price_ticks = reference_price_ticks
        self._decimals = price_decimals

        self._bid_heap: List[int] = []   # stores -price
        self._ask_heap: List[int] = []   # stores +price
        self._bid_levels: Dict[int, Deque[Order]] = {}
        self._ask_levels: Dict[int, Deque[Order]] = {}
        self._bid_qty: Dict[int, int] = {}
        self._ask_qty: Dict[int, int] = {}
        self._orders: Dict[int, Order] = {}  # live resting orders by id

        self.last_price_ticks: Optional[int] = None
        self.last_trade_time: Optional[int] = None
        self.volume = 0

    # ------------------------------------------------------------------ helpers
    def to_price(self, ticks: Optional[int]) -> Optional[float]:
        return None if ticks is None else round(ticks * self.tick_size, self._decimals)

    def __len__(self) -> int:
        return len(self._orders)

    def get_order(self, order_id: int) -> Optional[Order]:
        return self._orders.get(order_id)

    def _clean_best_bid(self) -> Optional[int]:
        heap, qty, levels = self._bid_heap, self._bid_qty, self._bid_levels
        while heap:
            p = -heap[0]
            if qty[p] > 0:
                return p
            heapq.heappop(heap)          # level is empty (lazily cancelled/filled)
            del levels[p]
            del qty[p]
        return None

    def _clean_best_ask(self) -> Optional[int]:
        heap, qty, levels = self._ask_heap, self._ask_qty, self._ask_levels
        while heap:
            p = heap[0]
            if qty[p] > 0:
                return p
            heapq.heappop(heap)
            del levels[p]
            del qty[p]
        return None

    # ------------------------------------------------------------ public prices
    def best_bid_ticks(self) -> Optional[int]:
        return self._clean_best_bid()

    def best_ask_ticks(self) -> Optional[int]:
        return self._clean_best_ask()

    @property
    def best_bid(self) -> Optional[float]:
        return self.to_price(self._clean_best_bid())

    @property
    def best_ask(self) -> Optional[float]:
        return self.to_price(self._clean_best_ask())

    @property
    def spread(self) -> Optional[float]:
        b, a = self._clean_best_bid(), self._clean_best_ask()
        return None if b is None or a is None else self.to_price(a - b)

    def mid_price_ticks(self) -> Optional[float]:
        b, a = self._clean_best_bid(), self._clean_best_ask()
        return None if b is None or a is None else (a + b) / 2.0

    @property
    def mid_price(self) -> Optional[float]:
        m = self.mid_price_ticks()
        return None if m is None else round(m * self.tick_size, self._decimals + 1)

    def mark_price_ticks(self) -> Optional[float]:
        """Mark price = fair value used to value positions.

        Rule: last traded price; if nothing has traded yet, the mid quote; if the book
        is one-sided/empty, the day's reference price.
        """
        if self.last_price_ticks is not None:
            return float(self.last_price_ticks)
        m = self.mid_price_ticks()
        if m is not None:
            return m
        return None if self.reference_price_ticks is None else float(self.reference_price_ticks)

    @property
    def mark_price(self) -> Optional[float]:
        m = self.mark_price_ticks()
        return None if m is None else round(m * self.tick_size, self._decimals + 1)

    # ----------------------------------------------------------------- matching
    def _affordable_qty(self, price: int, budget: int, fee_ppm: int) -> int:
        """Largest lot-multiple q with q*price + fee(q*price) <= budget."""
        if budget <= 0:
            return 0
        q = (budget * 1_000_000) // (price * (1_000_000 + fee_ppm))
        # Fees round down, so one or two extra shares may still fit.
        while (q + 1) * price + compute_fee((q + 1) * price, fee_ppm) <= budget:
            q += 1
        return q - (q % self.lot_size)

    def match(self, incoming: Order, timestamp: int, cash_budget: Optional[int] = None,
              fee_ppm: int = 0) -> List[Fill]:
        """Match `incoming` against the opposite side.

        Price priority: best opposite price first. Time priority: FIFO within a level.
        Execution happens at the MAKER's (resting order's) price.
        `cash_budget` (cash ticks) caps buy fills -- used for market buys so the buyer
        stops walking the book once their cash would run out.
        Mutates `incoming.remaining` and maker orders; does NOT rest the remainder.
        """
        fills: List[Fill] = []
        is_buy = incoming.side is Side.BUY
        if is_buy:
            best_fn, levels, qty = self._clean_best_ask, self._ask_levels, self._ask_qty
        else:
            best_fn, levels, qty = self._clean_best_bid, self._bid_levels, self._bid_qty
        limit = incoming.price_ticks if incoming.order_type is OrderType.LIMIT else None
        budget = cash_budget
        orders = self._orders

        while incoming.remaining > 0:
            p = best_fn()
            if p is None:
                break
            if limit is not None and ((is_buy and p > limit) or (not is_buy and p < limit)):
                break
            level = levels[p]
            # Lazy cancellation: drop dead orders sitting at the front of the queue.
            while level[0].status is OrderStatus.CANCELLED or level[0].remaining == 0:
                level.popleft()
            maker = level[0]
            q = incoming.remaining if incoming.remaining < maker.remaining else maker.remaining
            if budget is not None:
                afford = self._affordable_qty(p, budget, fee_ppm)
                if afford <= 0:
                    break
                if afford < q:
                    q = afford
                notional = q * p
                budget -= notional + compute_fee(notional, fee_ppm)
            maker.remaining -= q
            incoming.remaining -= q
            qty[p] -= q
            fills.append((maker, q, p))
            if maker.remaining == 0:
                maker.status = OrderStatus.FILLED
                level.popleft()
                del orders[maker.order_id]
            else:
                maker.status = OrderStatus.PARTIALLY_FILLED
            self.last_price_ticks = p
            self.last_trade_time = timestamp
            self.volume += q
        return fills

    def rest(self, order: Order) -> None:
        """Place a (remaining) LIMIT order in the book at the back of its price level."""
        p = order.price_ticks
        if order.side is Side.BUY:
            levels, qty, heap, key = self._bid_levels, self._bid_qty, self._bid_heap, -p
        else:
            levels, qty, heap, key = self._ask_levels, self._ask_qty, self._ask_heap, p
        level = levels.get(p)
        if level is None:
            level = deque()
            levels[p] = level
            qty[p] = 0
            heapq.heappush(heap, key)
        level.append(order)
        qty[p] += order.remaining
        order.status = (OrderStatus.OPEN if order.remaining == order.quantity
                        else OrderStatus.PARTIALLY_FILLED)
        self._orders[order.order_id] = order

    def cancel(self, order_id: int, agent_id: str) -> Tuple[Optional[Order], str]:
        """Owner-only O(1) lazy cancel. Returns (order, "ok") or (None, reason)."""
        order = self._orders.get(order_id)
        if order is None:
            return None, "unknown or inactive order"
        if order.agent_id != agent_id:
            return None, "not the order owner"
        del self._orders[order_id]
        if order.side is Side.BUY:
            self._bid_qty[order.price_ticks] -= order.remaining
        else:
            self._ask_qty[order.price_ticks] -= order.remaining
        order.status = OrderStatus.CANCELLED
        return order, "ok"

    def cancel_all(self) -> List[Order]:
        """Cancel every resting order (end of session) and reset the structures."""
        cancelled = list(self._orders.values())
        for o in cancelled:
            o.status = OrderStatus.CANCELLED
        self._orders.clear()
        self._bid_heap.clear(); self._ask_heap.clear()
        self._bid_levels.clear(); self._ask_levels.clear()
        self._bid_qty.clear(); self._ask_qty.clear()
        return cancelled

    # ----------------------------------------------------------------- snapshot
    def depth_ticks(self, depth: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        bq, aq = self._bid_qty, self._ask_qty
        bids = heapq.nlargest(depth, (p for p, q in bq.items() if q > 0))
        asks = heapq.nsmallest(depth, (p for p, q in aq.items() if q > 0))
        return [(p, bq[p]) for p in bids], [(p, aq[p]) for p in asks]

    def snapshot(self, timestamp: int, depth: int = 5) -> BookSnapshot:
        bids, asks = self.depth_ticks(depth)
        tp = self.to_price
        bb = bids[0][0] if bids else None
        ba = asks[0][0] if asks else None
        mid = None if bb is None or ba is None else round((bb + ba) / 2.0 * self.tick_size,
                                                          self._decimals + 1)
        mark = self.mark_price
        return BookSnapshot(
            symbol=self.symbol,
            timestamp=timestamp,
            bids=tuple((tp(p), q) for p, q in bids),
            asks=tuple((tp(p), q) for p, q in asks),
            best_bid=tp(bb),
            best_ask=tp(ba),
            mid_price=mid,
            last_price=tp(self.last_price_ticks),
            mark_price=mark if mark is not None else 0.0,
            last_trade_time=self.last_trade_time,
            cumulative_volume=self.volume,
        )
