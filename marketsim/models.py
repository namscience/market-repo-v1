"""Core data types shared by every module.

Conventions
-----------
* Prices inside the engine are integers ("ticks"). Agents may speak floats; the
  exchange converts and validates them against the tick grid.
* Cash inside the engine is also an integer number of ticks (1 tick of cash =
  tick_size currency units), so cash/fee conservation can be checked exactly.
* Everything an agent *receives* (snapshots, news, account views, observations,
  trades) is frozen/immutable, so an agent cannot tamper with shared state.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Tuple

# dataclass(slots=True) needs Python 3.10+; fall back gracefully on older versions.
_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


class Side(Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(Enum):
    LIMIT = "LIMIT"    # rests in the book at its price if not immediately filled
    MARKET = "MARKET"  # takes whatever liquidity exists; any remainder is cancelled


class OrderStatus(Enum):
    NEW = "NEW"
    OPEN = "OPEN"                          # resting, nothing filled yet
    PARTIALLY_FILLED = "PARTIALLY_FILLED"  # resting, some quantity filled
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class ActionType(Enum):
    SUBMIT = "submit"
    CANCEL = "cancel"
    HOLD = "hold"


def compute_fee(notional_ticks: int, fee_ppm: int) -> int:
    """Fee in integer cash-ticks, rounded DOWN.

    Rounding down is deliberate: floor(a) + floor(b) <= floor(a + b), so the fees of
    many partial fills never exceed the fee reserved for the whole order. That keeps
    the cash reservation provably sufficient (cash can never go negative).
    """
    return (notional_ticks * fee_ppm) // 1_000_000


@dataclass(eq=False, **_SLOTS)
class Order:
    """An order. Agents fill in symbol/side/quantity/order_type/price; the exchange
    copies it into a fresh internal Order and assigns the remaining fields."""

    symbol: str
    side: Side
    quantity: int
    order_type: OrderType = OrderType.LIMIT
    price: Optional[float] = None          # agent-facing price (None for MARKET)
    # ---- assigned by the exchange ----
    agent_id: str = ""
    order_id: int = -1
    price_ticks: Optional[int] = None      # integer price used by the matching engine
    seq: int = -1                          # arrival sequence number => FIFO time priority
    timestamp: int = -1
    remaining: int = 0
    status: OrderStatus = OrderStatus.NEW
    reserved_cash: int = 0                 # cash (ticks) still locked by a resting BUY
    reserved_qty: int = 0                  # shares still locked by a resting SELL

    @property
    def filled(self) -> int:
        return self.quantity - self.remaining

    @property
    def is_live(self) -> bool:
        return self.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)


@dataclass(frozen=True, **_SLOTS)
class CancelOrder:
    order_id: int
    symbol: Optional[str] = None  # optional hint; the exchange can find the order by id


@dataclass(frozen=True, **_SLOTS)
class Action:
    """What an agent wants to do this tick: submit an order, cancel one, or hold."""

    type: ActionType
    order: Optional[Order] = None
    cancel: Optional[CancelOrder] = None

    @staticmethod
    def submit(symbol: str, side: Side, quantity: int, price: Optional[float] = None,
               order_type: Optional[OrderType] = None) -> "Action":
        if order_type is None:
            order_type = OrderType.MARKET if price is None else OrderType.LIMIT
        return Action(ActionType.SUBMIT,
                      order=Order(symbol=symbol, side=side, quantity=quantity,
                                  order_type=order_type, price=price))

    @staticmethod
    def cancel_order(order_id: int, symbol: Optional[str] = None) -> "Action":
        return Action(ActionType.CANCEL, cancel=CancelOrder(order_id, symbol))

    @staticmethod
    def hold() -> "Action":
        return Action(ActionType.HOLD)


@dataclass(frozen=True, **_SLOTS)
class RequestResult:
    """Exchange feedback for one request (delivered to the agent at the next tick)."""

    agent_id: str
    action_type: ActionType
    accepted: bool
    reason: str
    timestamp: int
    order_id: Optional[int] = None
    status: Optional[OrderStatus] = None
    filled_qty: int = 0


@dataclass(frozen=True, **_SLOTS)
class Trade:
    trade_id: int
    symbol: str
    timestamp: int
    price_ticks: int
    price: float
    quantity: int
    buyer_id: str
    seller_id: str
    buy_order_id: int
    sell_order_id: int
    maker_order_id: int
    taker_order_id: int
    aggressor: Side          # side of the incoming (taker) order
    buyer_fee: float = 0.0
    seller_fee: float = 0.0


@dataclass(frozen=True, **_SLOTS)
class BookSnapshot:
    """Public, immutable picture of one order book at the END of `timestamp`."""

    symbol: str
    timestamp: int
    bids: Tuple[Tuple[float, int], ...]   # best first: ((price, qty), ...)
    asks: Tuple[Tuple[float, int], ...]
    best_bid: Optional[float]
    best_ask: Optional[float]
    mid_price: Optional[float]
    last_price: Optional[float]
    mark_price: float
    last_trade_time: Optional[int]
    cumulative_volume: int


@dataclass(frozen=True, **_SLOTS)
class NewsEvent:
    """v1 news: plain text plus optional numeric signals. Visible once release_time <= t."""

    release_time: int
    headline: str
    symbol: Optional[str] = None   # None = market-wide news
    sentiment: float = 0.0         # e.g. -1 (very bad) .. +1 (very good)
    value: Optional[float] = None  # optional numeric payload (EPS surprise, CPI, ...)
    event_id: int = 0


def flip_news(events: Tuple[NewsEvent, ...] | list) -> list[NewsEvent]:
    """Causal control helper: reverse the sign of sentiment and numeric value."""
    return [
        NewsEvent(
            release_time=e.release_time,
            headline=f"[FLIPPED] {e.headline}",
            symbol=e.symbol,
            sentiment=-e.sentiment,
            value=None if e.value is None else -e.value,
            event_id=e.event_id,
        )
        for e in events
    ]


def delay_news(events: Tuple[NewsEvent, ...] | list, delta_ticks: int) -> list[NewsEvent]:
    """Causal control helper: shift release_time forward by `delta_ticks`."""
    return [
        NewsEvent(
            release_time=e.release_time + delta_ticks,
            headline=e.headline,
            symbol=e.symbol,
            sentiment=e.sentiment,
            value=e.value,
            event_id=e.event_id,
        )
        for e in events
    ]


@dataclass(frozen=True, **_SLOTS)
class AccountView:
    """Read-only view of an agent's own account (floats in currency units)."""

    agent_id: str
    cash: float
    available_cash: float              # cash minus what resting buy orders reserve
    positions: Mapping[str, int]
    sellable_positions: Mapping[str, int]  # settled shares not reserved by resting sells
    equity: float                      # cash + positions valued at mark prices
    reserved_cash: float = 0.0
    open_order_ids: Tuple[int, ...] = ()


@dataclass(frozen=True, **_SLOTS)
class Observation:
    """Everything an agent may know when acting at tick `timestamp`.

    Anti-leakage contract: snapshots are from tick `timestamp - 1`; news only has
    release_time <= timestamp and each event is delivered exactly once.
    """

    timestamp: int
    day: int
    step_in_day: int
    snapshots: Mapping[str, BookSnapshot]
    news: Tuple[NewsEvent, ...]
    account: AccountView
    reference_prices: Mapping[str, float]
    price_limits: Mapping[str, Optional[Tuple[float, float]]]
    tick_size: float
    lot_size: int
    last_results: Tuple[RequestResult, ...] = field(default_factory=tuple)
