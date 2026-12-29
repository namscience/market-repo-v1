"""InformationHub: the ONLY channel through which agents learn about the market.

Anti-leakage design
-------------------
* At the end of tick t the simulator calls `record_snapshots(t)`. Those frozen
  snapshots are what agents see at tick t + 1. Building observations for tick t
  is refused unless the stored snapshots are exactly from tick t - 1.
* News sits in a min-heap keyed by release_time. At tick t we pop every event with
  release_time <= t; popped events are gone, so each is delivered exactly once and
  future news is never visible.
"""

from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from types import MappingProxyType
from typing import Dict, Iterable, List, Sequence, Tuple

from .agents.base import BaseAgent
from .models import Action, NewsEvent, Observation, RequestResult


class LookAheadError(RuntimeError):
    """Raised if someone tries to build observations from the wrong snapshot tick."""


class InformationHub:
    def __init__(self, exchange, depth: int = 5):
        self.exchange = exchange
        self.depth = depth
        self._subscribers: Dict[str, BaseAgent] = {}
        self._news_heap: List[Tuple[int, int, NewsEvent]] = []
        self._news_counter = itertools.count()
        self._snapshots = MappingProxyType({})
        self._snapshot_time: int = -2
        self._pending_results: Dict[str, List[RequestResult]] = defaultdict(list)
        self.released_news: List[Tuple[int, NewsEvent]] = []  # (tick delivered, event)
        self.agent_errors = 0

    # ------------------------------------------------------------ subscribing
    def subscribe(self, agent: BaseAgent) -> None:
        self._subscribers[agent.agent_id] = agent

    @property
    def subscribers(self) -> Dict[str, BaseAgent]:
        return self._subscribers

    # ------------------------------------------------------------------- news
    def schedule_news(self, event: NewsEvent) -> None:
        heapq.heappush(self._news_heap, (event.release_time, next(self._news_counter), event))

    def schedule_many(self, events: Iterable[NewsEvent]) -> None:
        for e in events:
            self.schedule_news(e)

    def release_news(self, t: int) -> Tuple[NewsEvent, ...]:
        due = []
        heap = self._news_heap
        while heap and heap[0][0] <= t:
            due.append(heapq.heappop(heap)[2])
        for e in due:
            self.released_news.append((t, e))
        return tuple(due)

    # -------------------------------------------------------------- snapshots
    def record_snapshots(self, t: int) -> None:
        """Freeze the public book state at the END of tick t (seen by agents at t+1)."""
        self._snapshots = MappingProxyType(
            {s: b.snapshot(t, self.depth) for s, b in self.exchange.books.items()})
        self._snapshot_time = t

    @property
    def snapshot_time(self) -> int:
        return self._snapshot_time

    def deliver_results(self, results: Iterable[RequestResult]) -> None:
        for r in results:
            self._pending_results[r.agent_id].append(r)

    # ----------------------------------------------------------- observations
    def build_observations(self, t: int, day: int, step_in_day: int) -> Dict[str, Observation]:
        if self._snapshot_time != t - 1:
            raise LookAheadError(
                f"observations for tick {t} need snapshots from tick {t - 1}, "
                f"have {self._snapshot_time}")
        news = self.release_news(t)
        ex = self.exchange
        refs = MappingProxyType(ex.reference_prices())
        limits = MappingProxyType(ex.price_limits())
        obs = {}
        for agent_id in self._subscribers:
            results = tuple(self._pending_results.pop(agent_id, ()))
            obs[agent_id] = Observation(
                timestamp=t, day=day, step_in_day=step_in_day,
                snapshots=self._snapshots, news=news,
                account=ex.account_view(agent_id),
                reference_prices=refs, price_limits=limits,
                tick_size=ex.tick_size, lot_size=ex.lot_size,
                last_results=results,
            )
        return obs

    def collect_actions(self, t: int, day: int, step_in_day: int,
                        agent_order: Sequence[str]) -> List[Tuple[str, Action]]:
        """Push observations to agents (in `agent_order`) and gather their actions.

        A crashing agent is isolated: its exception is counted and it simply holds.
        """
        observations = self.build_observations(t, day, step_in_day)
        requests: List[Tuple[str, Action]] = []
        for agent_id in agent_order:
            agent = self._subscribers[agent_id]
            try:
                actions = agent.on_observation(observations[agent_id]) or ()
            except Exception:  # noqa: BLE001 - agent bugs must not crash the market
                self.agent_errors += 1
                continue
            for a in actions:
                requests.append((agent_id, a))
        return requests
