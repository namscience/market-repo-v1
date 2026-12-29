"""Unified agent interface. Every strategy (rule-based, RL, LLM, ...) plugs in here."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from ..models import Action, Observation, Trade


class BaseAgent(ABC):
    def __init__(self, agent_id: str, initial_cash: Optional[float] = None,
                 initial_positions: Optional[Dict[str, int]] = None):
        self.agent_id = agent_id
        # None -> use SimulatorConfig defaults.
        self.initial_cash = initial_cash
        self.initial_positions = initial_positions
        # The simulator re-binds a seeded RNG so runs are reproducible.
        self.rng = random.Random(agent_id)
        self.fills: List[Trade] = []

    def bind(self, rng: random.Random) -> None:
        self.rng = rng

    @abstractmethod
    def on_observation(self, obs: Observation) -> List[Action]:
        """Called once per tick with data up to t-1 (plus due news). Return actions."""

    def on_trade(self, trade: Trade) -> None:
        """Called after each of this agent's own fills. Default: remember it."""
        self.fills.append(trade)
