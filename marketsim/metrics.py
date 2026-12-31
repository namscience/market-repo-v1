"""Scoreboard & market quality metrics (pure Python standard library).

Finance metrics explained in plain English
------------------------------------------
1. Stylized Facts (MarketPop Q1-Q5, Cont 2001) — does the market *look* real?
   * volatility_bps: standard deviation of log-returns in basis points (1 bp = 0.01%).
   * excess_kurtosis: "fat tails". A normal bell curve has 0; real markets have >0
     because extreme jumps happen more often than Gaussian noise predicts.
   * abs_return_acf1: lag-1 autocorrelation of |return| ("volatility clustering").
     Positive means big moves cluster together and calm periods stay calm.
   * abs_return_volume_corr: correlation between |return| and trading volume.
     In real markets, big price moves happen on high volume (>0).
   * near_limit_freq: fraction of ticks spent within 0.1% of the daily price limit.

2. Microstructure & Event Response — how does the book handle a news shock?
   * spread: best_ask - best_bid (wider spread = market makers are stressed).
   * depth: total resting shares in the top-k levels (drops when liquidity pulls out).
   * ofi: Order Flow Imbalance (aggressive buy volume minus aggressive sell volume).
   * peak_impact vs permanent_impact vs overshoot:
       Suppose price starts at 100, spikes to 105, and settles at 103.
       peak_impact = +5%, permanent_impact = +3%, overshoot = +2%.
   * time_to_consensus: ticks after the news until price stays near its settled level.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class StylizedFacts:
    symbol: str
    volatility_bps: float
    excess_kurtosis: float
    abs_return_acf1: float
    abs_return_volume_corr: float
    near_limit_freq: float


@dataclass(frozen=True)
class MicrostructureMetrics:
    symbol: str
    mean_spread: Optional[float]
    max_spread: Optional[float]
    mean_depth: float
    min_depth: int
    total_volume: int
    mean_abs_ofi: float
    max_drawdown_pct: float


@dataclass(frozen=True)
class EventResponse:
    symbol: str
    event_tick: int
    pre_price: float
    peak_price: float
    end_price: float
    peak_impact_pct: float
    permanent_impact_pct: float
    overshoot_pct: float
    time_to_consensus: int
    pre_spread: Optional[float]
    post_max_spread: Optional[float]
    pre_depth: float
    post_min_depth: int


@dataclass(frozen=True)
class AgentScore:
    agent_id: str
    initial_equity: float
    final_equity: float
    pnl: float
    return_pct: float
    num_fills: int
    traded_volume: int


@dataclass(frozen=True)
class ReferenceStats:
    """Empirical benchmark (mean, std) for the 5 stylized facts from real market data."""

    name: str
    volatility_bps: tuple[float, float]          # (mean, std)
    excess_kurtosis: tuple[float, float]
    abs_return_acf1: tuple[float, float]
    abs_return_volume_corr: tuple[float, float]
    near_limit_freq: tuple[float, float]


# Illustrative intraday minute-bar reference (inspired by liquid A-share/equity ranges).
# For exact paper calibration, compute your own via `compute_reference_from_csv(...)`.
DEFAULT_EQUITY_REFERENCE = ReferenceStats(
    name="Liquid Equity Intraday Reference",
    volatility_bps=(17.5, 5.5),
    excess_kurtosis=(6.0, 4.5),
    abs_return_acf1=(0.15, 0.10),
    abs_return_volume_corr=(0.28, 0.10),
    near_limit_freq=(0.005, 0.02),
)


# ------------------------------------------------------------------ math utils
def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(dx * dy)
    return 0.0 if denom == 0.0 else num / denom


def _log_returns_bps(prices: Sequence[float]) -> List[float]:
    rets = []
    for i in range(1, len(prices)):
        p0, p1 = prices[i - 1], prices[i]
        if p0 > 0 and p1 > 0:
            rets.append(10_000.0 * math.log(p1 / p0))
    return rets


# ------------------------------------------------------------ public evaluators
def compute_stylized_facts(sim, symbol: str) -> StylizedFacts:
    """Compute MarketPop's 5 stylized facts over the simulator's recorded steps."""
    steps = sim.step_stats
    if not steps:
        return StylizedFacts(symbol, 0.0, 0.0, 0.0, 0.0, 0.0)

    prices = [st.marks[symbol] for st in steps]
    vols = [st.volumes.get(symbol, 0) for st in steps]
    rets = _log_returns_bps(prices)
    n = len(rets)

    if n < 2:
        vol_bps = kurt = acf1 = rv_corr = 0.0
    else:
        mean_r = sum(rets) / n
        m2 = sum((r - mean_r) ** 2 for r in rets) / n
        vol_bps = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (n - 1))
        if m2 == 0.0:
            kurt = 0.0
        else:
            m4 = sum((r - mean_r) ** 4 for r in rets) / n
            kurt = (m4 / (m2 * m2)) - 3.0
        abs_r = [abs(r) for r in rets]
        acf1 = _pearson(abs_r[:-1], abs_r[1:]) if len(abs_r) >= 3 else 0.0
        # Align each return r_t = log(p_t / p_{t-1}) with volume at tick t.
        rv_corr = _pearson(abs_r, vols[1:1 + len(abs_r)])

    # Near-price-limit frequency (within 0.1% of either daily band boundary).
    near_hits = 0
    for st in steps:
        lim = st.limits.get(symbol)
        if lim is not None:
            lo, hi = lim
            p = st.marks[symbol]
            if p >= hi * 0.999 or p <= lo * 1.001:
                near_hits += 1
    near_freq = near_hits / len(steps)

    return StylizedFacts(
        symbol=symbol,
        volatility_bps=vol_bps,
        excess_kurtosis=kurt,
        abs_return_acf1=acf1,
        abs_return_volume_corr=rv_corr,
        near_limit_freq=near_freq,
    )


def compute_microstructure(sim, symbol: str) -> MicrostructureMetrics:
    """Compute liquidity, spread, depth, OFI, and max drawdown across a run."""
    steps = sim.step_stats
    if not steps:
        return MicrostructureMetrics(symbol, None, None, 0.0, 0, 0, 0.0, 0.0)

    spreads = [st.spreads[symbol] for st in steps if st.spreads.get(symbol) is not None]
    depths = [st.depths.get(symbol, 0) for st in steps]
    vols = [st.volumes.get(symbol, 0) for st in steps]
    ofis = [abs(st.ofi.get(symbol, 0)) for st in steps]
    prices = [st.marks[symbol] for st in steps]

    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        if p > peak:
            peak = p
        if peak > 0:
            dd = (peak - p) / peak
            if dd > max_dd:
                max_dd = dd

    return MicrostructureMetrics(
        symbol=symbol,
        mean_spread=(sum(spreads) / len(spreads)) if spreads else None,
        max_spread=max(spreads) if spreads else None,
        mean_depth=sum(depths) / len(depths),
        min_depth=min(depths),
        total_volume=sum(vols),
        mean_abs_ofi=sum(ofis) / len(ofis),
        max_drawdown_pct=100.0 * max_dd,
    )


def compute_event_response(
    sim,
    symbol: str,
    event_tick: int,
    window: Optional[int] = None,
    consensus_tol_frac: float = 0.15,
) -> EventResponse:
    """Measure price discovery, overshoot, and liquidity impact after `event_tick`."""
    by_t = {st.t: st for st in sim.step_stats}
    pre_steps = [st for st in sim.step_stats if st.t < event_tick]
    post_steps = [st for st in sim.step_stats if st.t >= event_tick]
    if window is not None:
        post_steps = [st for st in post_steps if st.t < event_tick + window]
    if not post_steps:
        raise ValueError(f"no recorded steps at or after event_tick={event_tick}")

    pre_price = (by_t[event_tick - 1].marks[symbol] if (event_tick - 1) in by_t
                 else post_steps[0].marks[symbol])
    post_prices = [st.marks[symbol] for st in post_steps]
    # Settled end price: average of the last 5 ticks (or fewer if short window).
    tail = post_prices[-min(5, len(post_prices)):]
    end_price = sum(tail) / len(tail)
    perm_move = end_price - pre_price

    # Pick peak in the direction of the permanent move (or largest absolute excursion if flat).
    if perm_move > 0:
        peak_price = max(post_prices)
        overshoot = max(0.0, peak_price - end_price)
    elif perm_move < 0:
        peak_price = min(post_prices)
        overshoot = max(0.0, end_price - peak_price)
    else:
        peak_price = max(post_prices, key=lambda p: abs(p - pre_price))
        overshoot = abs(peak_price - end_price)

    # Time-to-consensus: earliest tick after which price stays within tolerance of end_price.
    tol = max(sim.config.tick_size, abs(perm_move) * consensus_tol_frac)
    ttc = len(post_prices) - 1
    for idx in range(len(post_prices)):
        if all(abs(p - end_price) <= tol for p in post_prices[idx:]):
            ttc = idx
            break

    pre_spreads = [st.spreads[symbol] for st in pre_steps if st.spreads.get(symbol) is not None]
    post_spreads = [st.spreads[symbol] for st in post_steps if st.spreads.get(symbol) is not None]
    pre_depths = [st.depths.get(symbol, 0) for st in pre_steps]
    post_depths = [st.depths.get(symbol, 0) for st in post_steps]

    return EventResponse(
        symbol=symbol,
        event_tick=event_tick,
        pre_price=pre_price,
        peak_price=peak_price,
        end_price=end_price,
        peak_impact_pct=100.0 * (peak_price - pre_price) / pre_price if pre_price else 0.0,
        permanent_impact_pct=100.0 * perm_move / pre_price if pre_price else 0.0,
        overshoot_pct=100.0 * overshoot / pre_price if pre_price else 0.0,
        time_to_consensus=ttc,
        pre_spread=(sum(pre_spreads) / len(pre_spreads)) if pre_spreads else None,
        post_max_spread=max(post_spreads) if post_spreads else None,
        pre_depth=(sum(pre_depths) / len(pre_depths)) if pre_depths else 0.0,
        post_min_depth=min(post_depths) if post_depths else 0,
    )


def compute_agent_scores(sim) -> List[AgentScore]:
    """Per-agent PnL, return %, fill count, and traded volume sorted by PnL descending."""
    ex = sim.exchange
    scores = []
    for aid, agent in sim.agents.items():
        init_eq = sim.initial_equities.get(aid, 0.0)
        final_eq = ex.cash_to_float(ex.accounts[aid].equity)
        pnl = final_eq - init_eq
        ret_pct = (100.0 * pnl / init_eq) if init_eq > 0 else 0.0
        vol = sum(tr.quantity for tr in agent.fills)
        scores.append(AgentScore(aid, init_eq, final_eq, pnl, ret_pct, len(agent.fills), vol))
    scores.sort(key=lambda s: s.pnl, reverse=True)
    return scores


def format_scoreboard(sim, symbol: str, event_tick: Optional[int] = None) -> str:
    """Human-readable scoreboard string for terminal demos and lab meetings."""
    sf = compute_stylized_facts(sim, symbol)
    ms = compute_microstructure(sim, symbol)
    lines = [
        f"=== Market Scoreboard [{symbol}] ===",
        "Stylized Facts (MarketPop Q1-Q5):",
        f"  Volatility (bps)     : {sf.volatility_bps:8.2f}",
        f"  Excess kurtosis      : {sf.excess_kurtosis:8.2f}",
        f"  |ret| lag-1 ACF      : {sf.abs_return_acf1:8.3f}",
        f"  |ret|-volume corr    : {sf.abs_return_volume_corr:8.3f}",
        f"  Near-limit freq      : {sf.near_limit_freq:8.3f}",
        "Microstructure:",
        f"  Mean / Max spread    : {ms.mean_spread if ms.mean_spread is not None else 0:.4f} / "
        f"{ms.max_spread if ms.max_spread is not None else 0:.4f}",
        f"  Mean / Min depth     : {ms.mean_depth:8.1f} / {ms.min_depth}",
        f"  Total vol / |OFI|    : {ms.total_volume:,} / {ms.mean_abs_ofi:.1f}",
        f"  Max drawdown (%)     : {ms.max_drawdown_pct:8.2f}%",
    ]
    if event_tick is not None:
        ev = compute_event_response(sim, symbol, event_tick)
        lines += [
            f"Event Response (t={event_tick}):",
            f"  Pre / Peak / End px  : {ev.pre_price:.2f} -> {ev.peak_price:.2f} -> {ev.end_price:.2f}",
            f"  Peak / Perm impact   : {ev.peak_impact_pct:+.2f}% / {ev.permanent_impact_pct:+.2f}%",
            f"  Overshoot            : {ev.overshoot_pct:.2f}%",
            f"  Time-to-consensus    : {ev.time_to_consensus} ticks",
            f"  Depth pre -> post min: {ev.pre_depth:.1f} -> {ev.post_min_depth}",
        ]
    return "\n".join(lines)


def export_trace_csv(sim, symbol: str, path: str) -> None:
    """Save per-tick market trace (price, spread, depth, volume, OFI) to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "day", "mark_price", "spread", "depth", "volume", "ofi", "news"])
        for st in sim.step_stats:
            writer.writerow([
                st.t, st.day, st.marks.get(symbol, ""),
                st.spreads.get(symbol, ""), st.depths.get(symbol, 0),
                st.volumes.get(symbol, 0), st.ofi.get(symbol, 0), st.news,
            ])


def compare_to_reference(
    sim,
    symbol: str,
    ref: ReferenceStats = DEFAULT_EQUITY_REFERENCE,
) -> Dict[str, float]:
    """Compute MarketPop-style standardized z-scores: (sim - ref_mean) / ref_std.

    Target: |z| < 1.0 means the simulated metric lies within 1 real-world std dev.
    """
    sf = compute_stylized_facts(sim, symbol)
    pairs = {
        "volatility_bps": (sf.volatility_bps, ref.volatility_bps),
        "excess_kurtosis": (sf.excess_kurtosis, ref.excess_kurtosis),
        "abs_return_acf1": (sf.abs_return_acf1, ref.abs_return_acf1),
        "abs_return_volume_corr": (sf.abs_return_volume_corr, ref.abs_return_volume_corr),
        "near_limit_freq": (sf.near_limit_freq, ref.near_limit_freq),
    }
    z = {}
    for k, (val, (mu, sd)) in pairs.items():
        z[k] = 0.0 if sd == 0.0 else (val - mu) / sd
    return z


def compute_stylized_facts_from_csv(
    path: str,
    symbol: str = "REAL",
    price_col: str = "close",
    volume_col: str = "volume",
    price_limit_pct: Optional[float] = None,
) -> StylizedFacts:
    """Compute the exact same 5 stylized facts on any real market OHLCV CSV file."""
    prices: List[float] = []
    vols: List[float] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = float(row[price_col])
            v = float(row.get(volume_col, 0.0) or 0.0)
            if p > 0:
                prices.append(p)
                vols.append(v)
    rets = _log_returns_bps(prices)
    n = len(rets)
    if n < 2:
        return StylizedFacts(symbol, 0.0, 0.0, 0.0, 0.0, 0.0)
    mean_r = sum(rets) / n
    m2 = sum((r - mean_r) ** 2 for r in rets) / n
    vol_bps = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (n - 1))
    kurt = 0.0 if m2 == 0.0 else (sum((r - mean_r) ** 4 for r in rets) / n) / (m2 * m2) - 3.0
    abs_r = [abs(r) for r in rets]
    acf1 = _pearson(abs_r[:-1], abs_r[1:]) if len(abs_r) >= 3 else 0.0
    rv_corr = _pearson(abs_r, vols[1:1 + len(abs_r)])
    near_freq = 0.0
    if price_limit_pct is not None and prices:
        ref_p = prices[0]
        hi, lo = ref_p * (1.0 + price_limit_pct), ref_p * (1.0 - price_limit_pct)
        near_freq = sum(1 for p in prices if p >= hi * 0.999 or p <= lo * 1.001) / len(prices)
    return StylizedFacts(symbol, vol_bps, kurt, acf1, rv_corr, near_freq)
