"""LLMAgent: pluggable foundation-model agent with 100% FREE backends (stdlib only).

3-Layer Design (fast & cheap)
-----------------------------
1. Cognition layer (SLOW — called ONLY when news arrives, or every `review_interval`
   ticks): renders a compact prompt -> calls `llm_fn(prompt) -> str` -> parses strict
   JSON `{"fair_value_shift_pct": ..., "confidence": ..., "reason": ...}`.
   Invalid/failed responses safely fall back to abstaining (never crashes the market).
2. Execution layer (FAST — runs every tick at $0): compares live price against the
   agent's latest perceived fair value and submits marketable/resting limit orders.
3. Risk layer: enforces `max_buy_cash_fraction`, `max_shift_pct`, `max_calls`,
   price limits, and sellable holdings.

Built-in FREE backends (zero external packages — uses Python stdlib `urllib`):
  * `mock_llm_fn`              : free, offline, instant (great for tests & prototyping)
  * `make_ollama_fn(...)`      : free real local LLM on your Mac via Ollama (no API key)
  * `make_gemini_free_fn(...)` : free-tier cloud LLM via Google AI Studio (`GEMINI_API_KEY`)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Callable, Dict, List, Optional

from ..models import Action, Observation, Side
from .base import BaseAgent

LLMCallable = Callable[[str], str]

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


# ------------------------------------------------------------ free LLM backends
def mock_llm_fn(prompt: str) -> str:
    """Free, offline, deterministic mock LLM for zero-cost testing & debugging.

    Reads simple bullish/bearish cues from the prompt and returns valid JSON.
    """
    low = prompt.lower()
    bull = sum(w in low for w in ("beat", "surge", "cut", "draw", "strong", "bull", "+"))
    bear = sum(w in low for w in ("recall", "resign", "miss", "drop", "build", "bear", "flipped"))
    if "flipped" in low:
        # Respect flipped headlines in counterfactual experiments.
        shift = -0.03 if bull >= bear else +0.03
    elif bull > bear:
        shift = +0.03
    elif bear > bull:
        shift = -0.03
    else:
        shift = 0.0
    conf = 0.8 if shift != 0.0 else 0.2
    return json.dumps({
        "fair_value_shift_pct": shift,
        "confidence": conf,
        "reason": "offline mock sentiment parse",
    })


def make_ollama_fn(
    model: str = "qwen2.5:3b",
    url: str = "http://localhost:11434/api/generate",
    timeout: float = 30.0,
) -> LLMCallable:
    """100% FREE local LLM on Mac via Ollama (install from ollama.com, then `ollama pull qwen2.5:3b`)."""
    def _call(prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "{}")
    return _call


def make_gemini_free_fn(
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
    timeout: float = 30.0,
) -> LLMCallable:
    """Free-tier cloud LLM via Google AI Studio (set `GEMINI_API_KEY` env var)."""
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError("Pass api_key or set the GEMINI_API_KEY environment variable")
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")

    def _call(prompt: str) -> str:
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        return parts[0].get("text", "{}")
    return _call


# -------------------------------------------------------------------- LLMAgent
class LLMAgent(BaseAgent):
    """Event-driven LLM trading agent with strict JSON parsing & risk guardrails."""

    def __init__(
        self,
        agent_id: str,
        llm_fn: LLMCallable = mock_llm_fn,
        persona: str = "disciplined macro event trader",
        entry_threshold_pct: float = 0.003,
        max_shift_pct: float = 0.08,
        max_buy_cash_fraction: float = 0.25,
        trade_lots: int = 4,
        aggressive_ticks: int = 2,
        cooldown_ticks: int = 2,
        max_calls: Optional[int] = 20,
        **kwargs,
    ):
        super().__init__(agent_id, **kwargs)
        self.llm_fn = llm_fn
        self.persona = persona
        self.entry_threshold_pct = entry_threshold_pct
        self.max_shift_pct = max_shift_pct
        self.max_buy_cash_fraction = max_buy_cash_fraction
        self.trade_lots = trade_lots
        self.aggressive_ticks = aggressive_ticks
        self.cooldown_ticks = cooldown_ticks
        self.max_calls = max_calls

        self.fair_value: Dict[str, float] = {}
        self.confidence: Dict[str, float] = {}
        self.calls_made = 0
        self.parse_failures = 0
        self.decision_log: List[Dict[str, object]] = []
        self._last_trade_tick: Dict[str, int] = {}

    @staticmethod
    def _clamp(ticks: int, limits: Optional[tuple], tick: float) -> int:
        if limits is None:
            return max(1, ticks)
        lo, hi = round(limits[0] / tick), round(limits[1] / tick)
        return min(max(ticks, lo), hi)

    def _build_prompt(self, obs: Observation, sym: str, headlines: List[str]) -> str:
        snap = obs.snapshots[sym]
        pos = obs.account.positions.get(sym, 0)
        return (
            f"You are a {self.persona} trading {sym}.\n"
            f"Current market (tick {obs.timestamp}): mark={snap.mark_price:.2f}, "
            f"best_bid={snap.best_bid}, best_ask={snap.best_ask}.\n"
            f"Your account: available_cash={obs.account.available_cash:.2f}, position={pos}.\n"
            f"Breaking news:\n- " + "\n- ".join(headlines) + "\n\n"
            "Respond ONLY with JSON containing:\n"
            '{"fair_value_shift_pct": <float in [-0.08, 0.08]>, '
            '"confidence": <float in [0.0, 1.0]>, "reason": "<short string>"}'
        )

    def _parse_response(self, raw: str) -> Optional[tuple[float, float, str]]:
        m = _JSON_BLOCK_RE.search(raw or "")
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            shift = float(obj["fair_value_shift_pct"])
            conf = float(obj.get("confidence", 0.5))
            reason = str(obj.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            return None
        if not (-1.0 < shift < 1.0) or not (0.0 <= conf <= 1.0):
            return None
        shift = max(-self.max_shift_pct, min(self.max_shift_pct, shift))
        return shift, conf, reason

    def _run_cognition(self, obs: Observation) -> None:
        for sym, ref in obs.reference_prices.items():
            self.fair_value.setdefault(sym, ref)
            self.confidence.setdefault(sym, 0.0)

        if not obs.news:
            return

        # Group incoming news by affected symbol (market-wide news applies to all symbols).
        by_sym: Dict[str, List[str]] = {}
        for ev in obs.news:
            targets = [ev.symbol] if ev.symbol in obs.snapshots else list(obs.snapshots)
            for sym in targets:
                by_sym.setdefault(sym, []).append(ev.headline)

        for sym, headlines in by_sym.items():
            if self.max_calls is not None and self.calls_made >= self.max_calls:
                break
            prompt = self._build_prompt(obs, sym, headlines)
            self.calls_made += 1
            try:
                raw = self.llm_fn(prompt)
            except Exception:  # noqa: BLE001 - network/LLM failures must not crash the sim
                self.parse_failures += 1
                continue
            parsed = self._parse_response(raw)
            if parsed is None:
                self.parse_failures += 1
                continue
            shift, conf, reason = parsed
            base_px = obs.snapshots[sym].mark_price or self.fair_value[sym]
            self.fair_value[sym] = base_px * (1.0 + shift)
            self.confidence[sym] = conf
            self.decision_log.append({
                "t": obs.timestamp, "symbol": sym, "shift_pct": shift,
                "confidence": conf, "reason": reason,
            })

    def on_observation(self, obs: Observation) -> List[Action]:
        # 1. Slow cognition (runs ONLY when news arrives)
        self._run_cognition(obs)

        # 2. Fast execution + 3. Risk guardrails (runs every tick at $0)
        actions: List[Action] = []
        tick, lot = obs.tick_size, obs.lot_size
        acct = obs.account
        cash_left = acct.available_cash

        for sym, snap in obs.snapshots.items():
            conf = self.confidence.get(sym, 0.0)
            if conf <= 0.0:
                continue
            price = snap.mid_price if snap.mid_price is not None else snap.mark_price
            if not price:
                continue
            if obs.timestamp - self._last_trade_tick.get(sym, -10**9) < self.cooldown_ticks:
                continue

            fv = self.fair_value[sym]
            mispricing = (fv - price) / price
            if abs(mispricing) < self.entry_threshold_pct:
                continue

            limits = obs.price_limits.get(sym)
            qty = max(lot, int(round(self.trade_lots * max(0.5, conf))) * lot)

            if mispricing > 0:
                base = snap.best_ask if snap.best_ask is not None else price
                px_ticks = min(int(round(fv / tick)),
                               int(round(base / tick)) + self.aggressive_ticks)
                px = round(self._clamp(px_ticks, limits, tick) * tick, 10)
                max_notional = min(cash_left, acct.available_cash * self.max_buy_cash_fraction)
                afford_qty = int(max_notional // (px * lot)) * lot
                buy_qty = min(qty, afford_qty)
                if buy_qty > 0:
                    cash_left -= buy_qty * px
                    actions.append(Action.submit(sym, Side.BUY, buy_qty, px))
                    self._last_trade_tick[sym] = obs.timestamp
            else:
                sellable = acct.sellable_positions.get(sym, 0)
                sell_qty = min(qty, sellable)
                sell_qty -= sell_qty % lot
                if sell_qty > 0:
                    base = snap.best_bid if snap.best_bid is not None else price
                    px_ticks = max(int(round(fv / tick)),
                                   int(round(base / tick)) - self.aggressive_ticks)
                    px = round(self._clamp(px_ticks, limits, tick) * tick, 10)
                    actions.append(Action.submit(sym, Side.SELL, sell_qty, px))
                    self._last_trade_tick[sym] = obs.timestamp

        return actions
