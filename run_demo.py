"""End-to-end demo: Trivial + RSI agents, scheduled news, throughput printout.

Run:  python3 run_demo.py
"""

from __future__ import annotations

from marketsim import MarketSimulator, NewsEvent, SimulatorConfig, format_scoreboard
from marketsim.agents import RSIAgent, TrivialAgent


def build_simulation(seed: int = 7, steps_per_day: int = 200) -> MarketSimulator:
    config = SimulatorConfig(
        symbols=("AAA", "BBB"),
        initial_prices={"AAA": 100.0, "BBB": 50.0},
        tick_size=0.01,
        lot_size=10,
        steps_per_day=steps_per_day,
        daily_price_limit_pct=0.10,
        settlement_t_plus_n=1,
        fee_rate=0.0005,
        seed=seed,
        initial_cash=200_000.0,
        initial_positions={"AAA": 2_000, "BBB": 4_000},
        snapshot_depth=5,
    )
    agents = [TrivialAgent(f"trivial_{i:02d}") for i in range(20)]
    agents += [RSIAgent(f"rsi_{i:02d}", period=10 + 2 * i, trade_lots=3) for i in range(5)]
    news = [
        NewsEvent(150, "AAA beats earnings expectations", symbol="AAA", sentiment=+1.0, value=0.35),
        NewsEvent(420, "BBB announces product recall", symbol="BBB", sentiment=-1.0),
        NewsEvent(650, "Central bank cuts rates", symbol=None, sentiment=+0.5, value=-0.25),
        NewsEvent(880, "AAA CFO resigns unexpectedly", symbol="AAA", sentiment=-0.8),
    ]
    return MarketSimulator(config, agents, news)


def main() -> None:
    sim = build_simulation()
    n_days = 5
    print(f"Running {n_days} days x {sim.config.steps_per_day} steps, "
          f"{len(sim.agents)} agents, symbols={sim.config.symbols}")
    sim.run(num_days=n_days)
    s = sim.summary()

    print("\n--- News delivered (tick: headline) ---")
    for t, ev in sim.hub.released_news:
        print(f"  t={t:4d} [{ev.symbol or 'MKT'}] {ev.headline} (sentiment {ev.sentiment:+.1f})")

    print("\n--- Daily closes ---")
    for d, closes in enumerate(sim.daily_close):
        print(f"  day {d}: " + "  ".join(f"{k}={v:.2f}" for k, v in closes.items()))

    print("\n--- Activity ---")
    for k in ("steps", "requests", "orders_accepted", "cancels_accepted", "rejected",
              "trades", "volume", "fees", "agent_errors"):
        print(f"  {k:>16}: {s[k]}")
    print("  reject reasons:")
    for reason, n in sim.exchange.reject_reasons.most_common():
        print(f"    {n:6d}  {reason}")

    ex = sim.exchange
    ranking = sorted(ex.accounts.values(), key=lambda a: a.equity, reverse=True)
    print("\n--- Equity (mark-to-market) ---")
    for a in ranking[:3] + ranking[-2:]:
        print(f"  {a.agent_id:>11}: equity={ex.cash_to_float(a.equity):>12,.2f}  "
              f"pos={a.positions}")
    rsi = [a for a in ranking if a.agent_id.startswith("rsi")]
    print("  RSI agents: " + ", ".join(f"{a.agent_id}={ex.cash_to_float(a.equity):,.0f}" for a in rsi))

    print("\n--- Integrity ---")
    print(f"  cash+shares conserved: {s['conservation_ok']}")
    print(f"  audit violations     : {len(s['audit_errors'])}")

    print("\n--- Throughput ---")
    print(f"  wall time   : {s['wall_time_s']:.3f} s")
    print(f"  steps/sec   : {s['steps_per_s']:,.0f}")
    print(f"  requests/sec: {s['requests_per_s']:,.0f}")

    print("\n" + format_scoreboard(sim, "AAA", event_tick=150))


if __name__ == "__main__":
    main()
