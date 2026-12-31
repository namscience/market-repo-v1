"""Quick live demo of LLMAgent running on a FREE local Ollama model (qwen2.5:3b).

Run:  python3 run_llm_demo.py
      (Make sure Ollama is running and you ran: ollama pull qwen2.5:3b)
"""

from __future__ import annotations

from marketsim import MarketSimulator, NewsEvent, SimulatorConfig, format_scoreboard
from marketsim.agents import LLMAgent, MarketMakerAgent, make_ollama_fn


def main() -> None:
    cfg = SimulatorConfig(
        symbols=("AAA",),
        initial_prices={"AAA": 100.0},
        steps_per_day=50,
        settlement_t_plus_n=0,
        initial_positions={"AAA": 500},
        seed=42,
    )
    llm = LLMAgent("llm_0", llm_fn=make_ollama_fn("qwen2.5:3b"), cooldown_ticks=1)
    mm = MarketMakerAgent("mm_0", half_spread_ticks=2, order_lots=10, refresh_interval=1)
    news = [NewsEvent(5, "AAA beats earnings by 30% and raises full-year guidance",
                      symbol="AAA", sentiment=+1.0)]

    print("Running 15 ticks with local Ollama (qwen2.5:3b)...")
    sim = MarketSimulator(cfg, [mm, llm], news).run(num_steps=15)

    print("\nLLM calls made  :", llm.calls_made)
    print("Parse failures  :", llm.parse_failures)
    print("LLM decision log:", llm.decision_log)
    print("LLM final pos   :", sim.exchange.accounts["llm_0"].positions["AAA"], "(started at 500)")
    print("End mark price  :", sim.exchange.marks["AAA"])
    print("\n" + format_scoreboard(sim, "AAA", event_tick=5))


if __name__ == "__main__":
    main()
