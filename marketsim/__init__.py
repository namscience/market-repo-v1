"""MarketPop-inspired v1 market simulator (standard library only)."""

from .config import SimulatorConfig
from .exchange import Exchange
from .information import InformationHub, LookAheadError
from .metrics import (DEFAULT_EQUITY_REFERENCE, AgentScore, EventResponse,
                      MicrostructureMetrics, ReferenceStats, StylizedFacts,
                      compare_to_reference, compute_agent_scores, compute_event_response,
                      compute_microstructure, compute_stylized_facts,
                      compute_stylized_facts_from_csv, export_trace_csv, format_scoreboard)
from .models import (AccountView, Action, ActionType, BookSnapshot, CancelOrder, NewsEvent,
                     Observation, Order, OrderStatus, OrderType, RequestResult, Side, Trade,
                     delay_news, flip_news)
from .order_book import OrderBook
from .simulator import MarketSimulator, SimCheckpoint, StepStats

__all__ = [
    "SimulatorConfig", "Exchange", "InformationHub", "LookAheadError", "OrderBook",
    "MarketSimulator", "SimCheckpoint", "StepStats", "AccountView", "Action", "ActionType",
    "BookSnapshot", "CancelOrder", "NewsEvent", "Observation", "Order", "OrderStatus",
    "OrderType", "RequestResult", "Side", "Trade", "StylizedFacts", "MicrostructureMetrics",
    "EventResponse", "AgentScore", "ReferenceStats", "DEFAULT_EQUITY_REFERENCE",
    "compare_to_reference", "compute_stylized_facts", "compute_stylized_facts_from_csv",
    "compute_microstructure", "compute_event_response", "compute_agent_scores",
    "format_scoreboard", "export_trace_csv", "flip_news", "delay_news",
]
