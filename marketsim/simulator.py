"""MarketSimulator: wires config + exchange + information hub + agents together.

One tick t (day = t // steps_per_day):
  1. If t starts a new day: open the session (new reference prices, T+N settlement).
  2. InformationHub builds observations from tick t-1 snapshots + news due by t.
  3. Agents act in a seeded random order (fair, reproducible arrival order).
  4. Exchange processes the batch (risk checks -> matching -> settlement).
  5. Fills are reported to the involved agents via on_trade.
  6. mark_exchange: mark prices + equity for every account.
  7. If t ends the day: close the session (record close, cancel day orders).
  8. Record end-of-tick snapshots (what agents will see at t+1).
"""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .agents.base import BaseAgent
from .config import SimulatorConfig
from .exchange import Exchange
from .information import InformationHub
from .models import NewsEvent


@dataclass
class StepStats:
    t: int
    day: int
    requests: int
    accepted: int
    rejected: int
    trades: int
    volume: int
    news: int
    marks: Dict[str, float] = field(default_factory=dict)


class MarketSimulator:
    def __init__(self, config: SimulatorConfig, agents: Sequence[BaseAgent],
                 news: Iterable[NewsEvent] = (), record_step_stats: bool = True):
        self.config = config
        self.exchange = Exchange(config)
        self.hub = InformationHub(self.exchange, config.snapshot_depth)
        self.agents: Dict[str, BaseAgent] = {}
        self.rng = random.Random(f"{config.seed}:simulator")
        for agent in agents:
            if agent.agent_id in self.agents:
                raise ValueError(f"duplicate agent id {agent.agent_id!r}")
            self.agents[agent.agent_id] = agent
            self.exchange.register_agent(agent.agent_id, agent.initial_cash,
                                         agent.initial_positions)
            # String seeds are hashed deterministically by `random` (not PYTHONHASHSEED).
            agent.bind(random.Random(f"{config.seed}:{agent.agent_id}"))
            self.hub.subscribe(agent)
        self.hub.schedule_many(news)

        self.record_step_stats = record_step_stats
        self.step_stats: List[StepStats] = []
        self.totals: Counter = Counter()
        self.daily_close: List[Dict[str, float]] = []
        self.t = 0
        self.wall_time = 0.0
        self.initial_cash_ticks = self.exchange.total_cash_ticks()
        self.initial_shares = self.exchange.total_shares()

        # Pre-open state (tick -1): empty books, marks = reference prices.
        self.exchange.begin_day(0)
        self.exchange.mark_exchange(-1)
        self.hub.record_snapshots(-1)

    @property
    def day(self) -> int:
        return self.t // self.config.steps_per_day

    def step(self) -> StepStats:
        t0 = time.perf_counter()
        t, spd = self.t, self.config.steps_per_day
        day, step_in_day = divmod(t, spd)
        ex = self.exchange
        if step_in_day == 0 and t > 0:
            ex.begin_day(day)

        before = (ex.stats["accepted"], ex.stats["rejected"])
        order = list(self.agents)
        self.rng.shuffle(order)
        news_before = len(self.hub.released_news)
        requests = self.hub.collect_actions(t, day, step_in_day, order)
        results = ex.process_batch(requests, t)
        self.hub.deliver_results(results)

        volume = 0
        for trade in ex.tick_trades:
            volume += trade.quantity
            self._notify(trade.buyer_id, trade)
            if trade.seller_id != trade.buyer_id:
                self._notify(trade.seller_id, trade)

        marks = ex.mark_exchange(t)
        if step_in_day == spd - 1:
            self.daily_close.append(dict(marks))
            ex.end_day()
        self.hub.record_snapshots(t)

        accepted = ex.stats["accepted"] - before[0]
        rejected = ex.stats["rejected"] - before[1]
        st = StepStats(t, day, len(requests), accepted, rejected, len(ex.tick_trades), volume,
                       len(self.hub.released_news) - news_before, dict(marks))
        if self.record_step_stats:
            self.step_stats.append(st)
        self.totals.update(requests=st.requests, trades=st.trades, volume=volume, steps=1)
        self.t += 1
        self.wall_time += time.perf_counter() - t0
        return st

    def _notify(self, agent_id: str, trade) -> None:
        try:
            self.agents[agent_id].on_trade(trade)
        except Exception:  # noqa: BLE001 - isolate agent bugs
            self.hub.agent_errors += 1

    def run(self, num_steps: Optional[int] = None, num_days: Optional[int] = None) -> "MarketSimulator":
        if num_steps is None:
            num_steps = (num_days or 1) * self.config.steps_per_day
        for _ in range(num_steps):
            self.step()
        return self

    # ---------------------------------------------------------------- reports
    def conservation_ok(self) -> bool:
        ex = self.exchange
        return (ex.total_cash_ticks() == self.initial_cash_ticks
                and ex.total_shares() == self.initial_shares)

    def summary(self) -> Dict[str, object]:
        ex = self.exchange
        wt = max(self.wall_time, 1e-9)
        return {
            "steps": self.totals["steps"],
            "days": self.day if self.t % self.config.steps_per_day == 0 else self.day + 1,
            "requests": self.totals["requests"],
            "orders_accepted": ex.stats["accepted"],
            "cancels_accepted": ex.stats["cancelled"],
            "rejected": ex.stats["rejected"],
            "trades": self.totals["trades"],
            "volume": self.totals["volume"],
            "fees": ex.cash_to_float(ex.fees_collected),
            "agent_errors": self.hub.agent_errors,
            "wall_time_s": wt,
            "requests_per_s": self.totals["requests"] / wt,
            "steps_per_s": self.totals["steps"] / wt,
            "marks": dict(ex.marks),
            "conservation_ok": self.conservation_ok(),
            "audit_errors": ex.audit(),
        }
