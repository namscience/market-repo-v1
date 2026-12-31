"""Counterfactual Worlds Experiment: Information Asymmetry, Causal Controls & Free LLM.

Run:
  python3 run_experiments.py                  # fast rule-based Fundamentalists
  python3 run_experiments.py --llm mock       # fast offline mock LLMAgent ($0)
  python3 run_experiments.py --llm ollama     # real local Ollama LLM (qwen2.5:3b, $0)
  python3 run_experiments.py --llm ollama --model qwen2.5:3b

What this demonstrates
----------------------
1. Warm up a realistic market (Market Makers + Event/News Traders + Momentum + RSI + Noise)
   for 40 ticks to build a live pre-event order book B_0.
2. Call `ckpt = sim.checkpoint()` to freeze B_0.
3. Fork 4 independent counterfactual worlds from the EXACT same B_0:
     * World A (No News)       : baseline control (news removed)
     * World B (Sync Bullish)  : everyone receives bullish news at t=45 (delay=0)
     * World C (Sign-Flipped)  : exact same setup, but news sentiment/headline is flipped
     * World D (Asymmetric)    : fast traders get news at t=45, slow traders at t=53 (+8)
4. Compare all 4 worlds on price impact, overshoot, time-to-consensus, spread, depth,
   fast-vs-slow trader PnL, and MarketPop-style z-scores!
"""

from __future__ import annotations

import argparse

from marketsim import (DEFAULT_EQUITY_REFERENCE, MarketSimulator, NewsEvent, SimulatorConfig,
                       compare_to_reference, compute_agent_scores, compute_event_response,
                       compute_microstructure, flip_news)
from marketsim.agents import (FundamentalistAgent, LLMAgent, MarketMakerAgent, MomentumAgent,
                              RSIAgent, TrivialAgent, make_ollama_fn, mock_llm_fn)


def build_base_market(seed: int = 42, llm_mode: str = "rule", model: str = "qwen2.5:3b"):
    cfg = SimulatorConfig(
        symbols=("AAA",),
        initial_prices={"AAA": 100.0},
        tick_size=0.01,
        lot_size=10,
        steps_per_day=200,
        daily_price_limit_pct=0.10,
        settlement_t_plus_n=0,
        fee_rate=0.0002,
        seed=seed,
        initial_cash=300_000.0,
        initial_positions={"AAA": 3_000},
        snapshot_depth=5,
    )
    agents = []
    # Liquidity providers (Market Makers)
    for i in range(4):
        agents.append(MarketMakerAgent(
            f"mm_{i}", half_spread_ticks=2 + (i % 2), num_levels=3, order_lots=4,
            vol_spread_mult=1.5, refresh_interval=1,
        ))

    # Event / News Traders: either rule-based Fundamentalists or LLMAgent (mock / local Ollama)
    n_per_cohort = 2 if llm_mode == "ollama" else 4
    llm_fn = make_ollama_fn(model) if llm_mode == "ollama" else mock_llm_fn
    personas = ("aggressive macro hedge-fund trader", "disciplined value event trader")
    for cohort in ("fast_fund", "slow_fund"):
        for i in range(n_per_cohort):
            aid = f"{cohort}_{i}"
            if llm_mode == "rule":
                agents.append(FundamentalistAgent(
                    aid, news_impact_pct=0.035, aggressive_ticks=3,
                    trade_lots=4, cooldown_ticks=2, initial_noise_pct=0.003,
                ))
            else:
                agents.append(LLMAgent(
                    aid, llm_fn=llm_fn, persona=personas[i % len(personas)],
                    trade_lots=6 if llm_mode == "ollama" else 4,
                    aggressive_ticks=3, cooldown_ticks=2,
                ))

    # Trend-followers & mean-reverters
    for i in range(4):
        agents.append(MomentumAgent(f"mom_{i}", lookback=4 + i, trade_lots=3, cooldown_ticks=3))
    for i in range(2):
        agents.append(RSIAgent(f"rsi_{i}", period=10 + 2 * i, trade_lots=2))
    # Background noise flow
    for i in range(6):
        agents.append(TrivialAgent(f"noise_{i}", invalid_prob=0.0, news_sensitivity_ticks=0.0))
    return MarketSimulator(cfg, agents), n_per_cohort


def avg_pnl(sim: MarketSimulator, prefix: str) -> float:
    scores = [s.pnl for s in compute_agent_scores(sim) if s.agent_id.startswith(prefix)]
    return sum(scores) / len(scores) if scores else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Counterfactual Worlds Market Experiment")
    parser.add_argument("--llm", choices=("rule", "mock", "ollama"), default="rule",
                        help="Event trader cognition backend (default: rule)")
    parser.add_argument("--model", default="qwen2.5:3b",
                        help="Ollama model name when --llm ollama (default: qwen2.5:3b)")
    args = parser.parse_args()

    warmup = 40
    event_tick = 45
    post_steps = 80

    base, n_per_cohort = build_base_market(seed=42, llm_mode=args.llm, model=args.model)
    base.run(num_steps=warmup)
    ckpt = base.checkpoint()

    bullish = [NewsEvent(
        event_tick,
        "AAA beats earnings by +25% and raises full-year guidance",
        symbol="AAA",
        sentiment=+1.0,
    )]
    bearish = (
        [NewsEvent(event_tick,
                   "AAA misses earnings by -25% and cuts full-year guidance",
                   symbol="AAA", sentiment=-1.0)]
        if args.llm == "ollama" else flip_news(bullish)
    )
    asym_delays = {f"slow_fund_{i}": 8 for i in range(n_per_cohort)}

    worlds = [
        ("A: No News", ckpt.fork(replace_news=True)),
        ("B: Sync Bullish", ckpt.fork(news=bullish, replace_news=True)),
        ("C: Flipped Bear", ckpt.fork(news=bearish, replace_news=True)),
        ("D: Asym (+8t)", ckpt.fork(news=bullish, replace_news=True, news_delays=asym_delays)),
    ]

    mode_label = f"ollama ({args.model})" if args.llm == "ollama" else args.llm
    print(f"Mode: {mode_label} | Forked 4 worlds from identical B_0 at t={ckpt.timestamp} "
          f"(event at t={event_tick}, +{post_steps} ticks)\n")
    header = (f"{'World':<17} | {'Pre->Peak->End':<21} | {'Perm%':>6} | {'Over%':>5} | "
              f"{'TTC':>4} | {'MaxSpr':>6} | {'MinDep':>6} | {'FastPnL':>9} | {'SlowPnL':>9}")
    print(header)
    print("-" * len(header))

    world_b = None
    for name, w in worlds:
        w.run(num_steps=post_steps)
        assert w.conservation_ok() and not w.exchange.audit()
        if name.startswith("B:"):
            world_b = w
        ev = compute_event_response(w, "AAA", event_tick=event_tick)
        ms = compute_microstructure(w, "AAA")
        px_str = f"{ev.pre_price:.2f}->{ev.peak_price:.2f}->{ev.end_price:.2f}"
        max_spr = ms.max_spread if ms.max_spread is not None else 0.0
        fast_p = avg_pnl(w, "fast_fund_")
        slow_p = avg_pnl(w, "slow_fund_")
        print(f"{name:<17} | {px_str:<21} | {ev.permanent_impact_pct:+5.2f}% | "
              f"{ev.overshoot_pct:4.2f}% | {ev.time_to_consensus:4d} | "
              f"{max_spr:6.2f} | {ev.post_min_depth:6d} | {fast_p:+9.1f} | {slow_p:+9.1f}")

    if world_b is not None:
        z = compare_to_reference(world_b, "AAA", DEFAULT_EQUITY_REFERENCE)
        print(f"\nWorld B z-scores vs {DEFAULT_EQUITY_REFERENCE.name} (target |z| < 1.0):")
        print("  " + "  ".join(f"{k}={v:+.2f}" for k, v in z.items()))


if __name__ == "__main__":
    main()
