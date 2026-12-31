"""Comprehensive pipeline tests.  Run:  python3 -m unittest discover -s tests"""

from __future__ import annotations

import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketsim import (DEFAULT_EQUITY_REFERENCE, Action, ActionType, Exchange, LookAheadError,  # noqa: E402
                       MarketSimulator, NewsEvent, Order, OrderStatus, OrderType, Side,
                       SimulatorConfig, compare_to_reference, compute_agent_scores,
                       compute_event_response, compute_microstructure, compute_stylized_facts,
                       compute_stylized_facts_from_csv, delay_news, export_trace_csv, flip_news,
                       format_scoreboard)
from marketsim.agents import (BaseAgent, FundamentalistAgent, LLMAgent, MarketMakerAgent,  # noqa: E402
                              MomentumAgent, RSIAgent, TrivialAgent, mock_llm_fn)

BUY, SELL = Side.BUY, Side.SELL


def make_exchange(agents=("A", "B", "C"), cash=1_000_000.0, positions=None, **cfg) -> Exchange:
    cfg.setdefault("daily_price_limit_pct", None)
    cfg.setdefault("settlement_t_plus_n", 0)
    config = SimulatorConfig(symbols=cfg.pop("symbols", ("X",)),
                             initial_prices=cfg.pop("initial_prices", {"X": 100.0}), **cfg)
    ex = Exchange(config)
    for a in agents:
        ex.register_agent(a, cash, positions if positions is not None else {"X": 10_000})
    ex.begin_day(0)
    return ex


def lim(ex, agent, side, qty, price, t=0, sym="X"):
    return ex.handle(agent, Action.submit(sym, side, qty, price), t)


def mkt(ex, agent, side, qty, t=0, sym="X"):
    return ex.handle(agent, Action.submit(sym, side, qty, order_type=OrderType.MARKET), t)


# --------------------------------------------------------------------------- 1
class TestMatching(unittest.TestCase):
    def test_price_time_priority(self):
        ex = make_exchange()
        r1 = lim(ex, "A", SELL, 10, 101.0)   # worse price
        r2 = lim(ex, "B", SELL, 10, 100.0)   # best price, first in time
        r3 = lim(ex, "C", SELL, 10, 100.0)   # best price, second in time
        lim(ex, "A", BUY, 25, 101.0, t=1)
        fills = [(t.sell_order_id, t.quantity, t.price) for t in ex.tick_trades]
        self.assertEqual(fills, [(r2.order_id, 10, 100.0), (r3.order_id, 10, 100.0),
                                 (r1.order_id, 5, 101.0)])
        self.assertLess(r2.order_id, r3.order_id)

    def test_seq_assigned_in_arrival_order(self):
        ex = make_exchange()
        ids = [lim(ex, "A", BUY, 1, 99.0).order_id for _ in range(5)]
        seqs = [ex.books["X"].get_order(i).seq for i in ids]
        self.assertEqual(seqs, sorted(seqs))

    def test_maker_price_execution(self):
        ex = make_exchange()
        lim(ex, "A", SELL, 10, 100.0)
        r = lim(ex, "B", BUY, 10, 105.0)       # aggressive limit
        self.assertEqual(r.status, OrderStatus.FILLED)
        self.assertEqual(ex.tick_trades[0].price, 100.0)  # maker's price, not 105
        lim(ex, "A", BUY, 10, 95.0)
        lim(ex, "B", SELL, 10, 90.0)
        self.assertEqual(ex.tick_trades[-1].price, 95.0)
        self.assertIs(ex.tick_trades[-1].aggressor, SELL)

    def test_partial_fills(self):
        ex = make_exchange()
        maker = lim(ex, "A", SELL, 100, 100.0)
        r = lim(ex, "B", BUY, 30, 100.0)
        self.assertEqual((r.status, r.filled_qty), (OrderStatus.FILLED, 30))
        book_order = ex.books["X"].get_order(maker.order_id)
        self.assertEqual(book_order.remaining, 70)
        self.assertIs(book_order.status, OrderStatus.PARTIALLY_FILLED)
        # Incoming bigger than the book: fills 70, rests 30.
        r2 = lim(ex, "C", BUY, 100, 100.0)
        self.assertEqual(r2.filled_qty, 70)
        self.assertIs(r2.status, OrderStatus.PARTIALLY_FILLED)
        self.assertEqual(ex.books["X"].best_bid, 100.0)
        self.assertEqual(ex.books["X"].snapshot(0).bids, ((100.0, 30),))

    def test_market_remainder_cancelled(self):
        ex = make_exchange()
        lim(ex, "A", SELL, 10, 100.0)
        lim(ex, "A", SELL, 5, 101.0)
        r = mkt(ex, "B", BUY, 50)
        self.assertTrue(r.accepted)
        self.assertEqual(r.filled_qty, 15)
        self.assertIs(r.status, OrderStatus.CANCELLED)
        book = ex.books["X"]
        self.assertIsNone(book.best_bid)       # remainder never rests
        self.assertIsNone(book.best_ask)
        self.assertEqual(len(book), 0)
        r_empty = mkt(ex, "B", SELL, 5)        # empty book: nothing fills, nothing rests
        self.assertEqual((r_empty.filled_qty, r_empty.status), (0, OrderStatus.CANCELLED))
        self.assertEqual(ex.audit(), [])

    def test_book_prices(self):
        ex = make_exchange()
        book = ex.books["X"]
        self.assertEqual(book.mark_price, 100.0)        # reference price fallback
        lim(ex, "A", BUY, 1, 99.0)
        lim(ex, "A", SELL, 1, 101.0)
        self.assertEqual((book.best_bid, book.best_ask, book.spread, book.mid_price),
                         (99.0, 101.0, 2.0, 100.0))
        lim(ex, "B", BUY, 1, 101.0)
        self.assertEqual(book.mark_price, 101.0)        # last trade


# --------------------------------------------------------------------------- 2
class TestCancellation(unittest.TestCase):
    def test_owner_only(self):
        ex = make_exchange()
        r = lim(ex, "A", BUY, 10, 99.0)
        bad = ex.handle("B", Action.cancel_order(r.order_id), 0)
        self.assertFalse(bad.accepted)
        self.assertIn("owner", bad.reason)
        self.assertEqual(ex.books["X"].best_bid, 99.0)
        good = ex.handle("A", Action.cancel_order(r.order_id), 0)
        self.assertTrue(good.accepted)
        self.assertIsNone(ex.books["X"].best_bid)
        again = ex.handle("A", Action.cancel_order(r.order_id), 0)
        self.assertFalse(again.accepted)
        self.assertEqual(ex.accounts["A"].reserved_cash, 0)

    def test_middle_of_queue_lazy_cancel(self):
        ex = make_exchange()
        o1 = lim(ex, "A", SELL, 10, 100.0)
        o2 = lim(ex, "B", SELL, 10, 100.0)
        o3 = lim(ex, "C", SELL, 10, 100.0)
        self.assertTrue(ex.handle("B", Action.cancel_order(o2.order_id), 0).accepted)
        self.assertEqual(ex.books["X"].snapshot(0).asks, ((100.0, 20),))
        mkt(ex, "A", BUY, 20, t=1)
        self.assertEqual([t.sell_order_id for t in ex.tick_trades], [o1.order_id, o3.order_id])
        self.assertEqual(ex.accounts["B"].reserved_qty["X"], 0)
        self.assertIsNone(ex.books["X"].best_ask)

    def test_cancelled_level_dropped_from_top(self):
        ex = make_exchange()
        o1 = lim(ex, "A", BUY, 10, 100.0)
        lim(ex, "A", BUY, 10, 99.0)
        ex.handle("A", Action.cancel_order(o1.order_id), 0)
        self.assertEqual(ex.books["X"].best_bid, 99.0)
        # Re-using the emptied price level works.
        lim(ex, "B", BUY, 5, 100.0)
        self.assertEqual(ex.books["X"].snapshot(0).bids, ((100.0, 5), (99.0, 10)))


# --------------------------------------------------------------------------- 3
class TestCashAndShares(unittest.TestCase):
    def test_fee_math_and_conservation(self):
        ex = make_exchange(fee_rate=0.001)
        cash0, shares0 = ex.total_cash_ticks(), ex.total_shares()
        lim(ex, "A", SELL, 10, 100.0)
        lim(ex, "B", BUY, 10, 100.0)
        # notional 1000.00, fee 1.00 each side
        self.assertEqual(ex.accounts["B"].cash, int(round((1_000_000 - 1001) / 0.01)))
        self.assertEqual(ex.accounts["A"].cash, int(round((1_000_000 + 999) / 0.01)))
        self.assertEqual(ex.fees_collected, 200)  # 2.00 in cash-ticks
        self.assertEqual(ex.total_cash_ticks(), cash0)
        self.assertEqual(ex.total_shares(), shares0)

    def test_cash_reservation_enforced(self):
        ex = make_exchange(agents=("A", "B"), cash=1000.0)
        r1 = lim(ex, "A", BUY, 9, 100.0)          # reserves 900
        self.assertTrue(r1.accepted)
        self.assertAlmostEqual(ex.account_view("A").available_cash, 100.0)
        r2 = lim(ex, "A", BUY, 2, 100.0)          # would need 200 -> rejected
        self.assertFalse(r2.accepted)
        self.assertEqual(r2.reason, "insufficient cash")
        ex.handle("A", Action.cancel_order(r1.order_id), 0)
        self.assertTrue(lim(ex, "A", BUY, 2, 100.0).accepted)  # released -> OK now

    def test_reservation_released_on_better_fill(self):
        ex = make_exchange(fee_rate=0.001)
        lim(ex, "A", SELL, 5, 95.0)
        r = lim(ex, "B", BUY, 10, 100.0)   # 5 fill @95, 5 rest @100
        acct = ex.accounts["B"]
        order = ex.books["X"].get_order(r.order_id)
        self.assertEqual(acct.reserved_cash, order.reserved_cash)
        self.assertEqual(order.reserved_cash, 5 * 10000 + 50)  # 5 @ 100.00 + 0.1% fee
        self.assertEqual(ex.audit(), [])

    def test_share_reservation_enforced(self):
        ex = make_exchange(agents=("A", "B"), positions={"X": 10})
        self.assertTrue(lim(ex, "A", SELL, 10, 105.0).accepted)
        r = lim(ex, "A", SELL, 1, 106.0)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason, "insufficient sellable shares")
        self.assertFalse(mkt(ex, "A", SELL, 1).accepted)

    def test_deep_market_buy_never_negative_cash(self):
        ex = make_exchange(agents=("rich", "poor"), cash=1000.0, positions={"X": 1000})
        lim(ex, "rich", SELL, 10, 50.0)
        lim(ex, "rich", SELL, 10, 60.0)
        lim(ex, "rich", SELL, 100, 70.0)
        r = mkt(ex, "poor", BUY, 1000)
        acct = ex.accounts["poor"]
        self.assertEqual(r.filled_qty, 18)        # 10@50 (500) + 8@60 (480)
        self.assertEqual(acct.cash, 2000)         # 20.00 left
        self.assertGreaterEqual(acct.cash, 0)
        self.assertEqual(ex.audit(), [])

    def test_deep_market_buy_with_fees_and_lots(self):
        ex = make_exchange(agents=("rich", "poor"), cash=777.77, positions={"X": 10_000},
                           fee_rate=0.003, lot_size=5)
        for i in range(20):
            lim(ex, "rich", SELL, 50, 10.0 + i * 0.37)
        mkt(ex, "poor", BUY, 5000)
        acct = ex.accounts["poor"]
        self.assertGreaterEqual(acct.cash, 0)
        self.assertEqual(acct.positions["X"] % 5, 0)
        self.assertGreater(acct.positions["X"], 10_000)
        self.assertEqual(ex.audit(), [])

    def test_agent_cannot_mutate_submitted_order(self):
        ex = make_exchange()
        action = Action.submit("X", BUY, 10, 99.0)
        r = ex.handle("A", action, 0)
        action.order.quantity = 10**9
        action.order.price = 1.0
        self.assertEqual(ex.books["X"].snapshot(0).bids, ((99.0, 10),))
        self.assertIsNot(ex.books["X"].get_order(r.order_id), action.order)


# --------------------------------------------------------------------------- 4
class TestRules(unittest.TestCase):
    def test_validation_rejections(self):
        ex = make_exchange(lot_size=10)
        cases = {
            "unknown symbol": Action.submit("NOPE", BUY, 10, 100.0),
            "quantity must be a positive integer": Action.submit("X", BUY, 0, 100.0),
            "quantity not a multiple of lot_size": Action.submit("X", BUY, 15, 100.0),
            "price not on tick grid": Action.submit("X", BUY, 10, 100.005),
            "limit order needs a price": Action(ActionType.SUBMIT, order=Order("X", BUY, 10)),
            "malformed order": Action(ActionType.SUBMIT, order="garbage"),
        }
        for reason, action in cases.items():
            r = ex.handle("A", action, 0)
            self.assertFalse(r.accepted, reason)
            self.assertEqual(r.reason, reason)
        self.assertFalse(ex.handle("A", "not an action", 0).accepted)
        self.assertFalse(ex.handle("ghost", Action.submit("X", BUY, 10, 100.0), 0).accepted)
        self.assertEqual(len(ex.books["X"]), 0)

    def test_daily_price_band(self):
        ex = make_exchange(daily_price_limit_pct=0.10)
        self.assertEqual(ex.price_limits()["X"], (90.0, 110.0))
        self.assertTrue(lim(ex, "A", BUY, 1, 110.0).accepted)
        self.assertTrue(lim(ex, "A", BUY, 1, 90.0).accepted)
        for p in (110.01, 89.99, 150.0):
            r = lim(ex, "A", BUY, 1, p)
            self.assertFalse(r.accepted)
            self.assertEqual(r.reason, "price outside daily band")
        disabled = make_exchange(daily_price_limit_pct=None)
        self.assertTrue(lim(disabled, "A", BUY, 1, 150.0).accepted)

    def test_band_moves_with_previous_close(self):
        ex = make_exchange(daily_price_limit_pct=0.10)
        lim(ex, "A", SELL, 1, 108.0)
        lim(ex, "B", BUY, 1, 108.0)
        ex.end_day()
        ex.begin_day(1)
        self.assertEqual(ex.reference_prices()["X"], 108.0)
        self.assertEqual(ex.price_limits()["X"], (97.2, 118.8))
        self.assertEqual(len(ex.books["X"]), 0)    # day orders were cancelled

    def test_t_plus_1_settlement(self):
        ex = make_exchange(agents=("seller", "buyer"), positions={"X": 100},
                           settlement_t_plus_n=1)
        ex.accounts["buyer"].positions["X"] = 0
        lim(ex, "seller", SELL, 50, 100.0)
        lim(ex, "buyer", BUY, 50, 100.0)
        self.assertEqual(ex.account_view("buyer").positions["X"], 50)
        self.assertEqual(ex.account_view("buyer").sellable_positions["X"], 0)
        r = lim(ex, "buyer", SELL, 10, 100.0)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason, "insufficient sellable shares")
        self.assertFalse(mkt(ex, "buyer", SELL, 10).accepted)
        ex.end_day()
        ex.begin_day(1)
        self.assertEqual(ex.account_view("buyer").sellable_positions["X"], 50)
        self.assertTrue(lim(ex, "buyer", SELL, 50, 100.0, t=1).accepted)

    def test_t_plus_0_settlement(self):
        ex = make_exchange(agents=("seller", "buyer"), positions={"X": 100},
                           settlement_t_plus_n=0)
        ex.accounts["buyer"].positions["X"] = 0
        lim(ex, "seller", SELL, 50, 100.0)
        lim(ex, "buyer", BUY, 50, 100.0)
        self.assertTrue(lim(ex, "buyer", SELL, 50, 101.0).accepted)

    def test_mark_to_market(self):
        ex = make_exchange(agents=("A", "B"), cash=10_000.0, positions={"X": 100})
        ex.mark_exchange(0)
        self.assertAlmostEqual(ex.account_view("A").equity, 10_000 + 100 * 100.0)
        lim(ex, "A", SELL, 1, 120.0)
        lim(ex, "B", BUY, 1, 120.0)
        marks = ex.mark_exchange(1)
        self.assertEqual(marks["X"], 120.0)
        self.assertAlmostEqual(ex.account_view("A").equity, 10_120 + 99 * 120.0)
        self.assertAlmostEqual(ex.account_view("B").equity, 9_880 + 101 * 120.0)


# --------------------------------------------------------------------------- 5
class ProbeAgent(BaseAgent):
    """Records everything it sees and trades a little to make the book move."""

    def __init__(self, agent_id, **kw):
        super().__init__(agent_id, **kw)
        self.seen = []

    def on_observation(self, obs):
        self.seen.append(obs)
        snap = obs.snapshots["X"]
        ref = snap.mark_price
        side = BUY if self.rng.random() < 0.5 else SELL
        px = round(ref + self.rng.randint(-3, 3) * obs.tick_size, 2)
        return [Action.submit("X", side, 1, px)]


class TestNoLookAhead(unittest.TestCase):
    def _run(self, steps=60):
        cfg = SimulatorConfig(symbols=("X",), steps_per_day=10, seed=3,
                              initial_positions={"X": 1000})
        probes = [ProbeAgent(f"p{i}") for i in range(4)]
        news = [NewsEvent(3, "early"), NewsEvent(7, "a", "X", 0.5), NewsEvent(7, "b"),
                NewsEvent(25, "mid"), NewsEvent(10_000, "far future")]
        sim = MarketSimulator(cfg, probes + [TrivialAgent("noise")], news)
        snaps_by_t = {}
        for _ in range(steps):
            sim.step()
            snaps_by_t[sim.t - 1] = sim.hub._snapshots["X"]
        return sim, probes, snaps_by_t

    def test_snapshots_are_from_previous_tick(self):
        sim, probes, snaps_by_t = self._run()
        trades = sim.exchange.trade_log
        self.assertGreater(len(trades), 0)
        for p in probes:
            self.assertEqual(len(p.seen), 60)
            for obs in p.seen:
                t = obs.timestamp
                snap = obs.snapshots["X"]
                self.assertEqual(snap.timestamp, t - 1)
                if t > 0:
                    self.assertIs(snap, snaps_by_t[t - 1])
                self.assertTrue(snap.last_trade_time is None or snap.last_trade_time < t)
                past = [tr for tr in trades if tr.timestamp <= t - 1]
                if past:
                    self.assertEqual(snap.last_price, past[-1].price)
                    self.assertEqual(snap.cumulative_volume, sum(tr.quantity for tr in past))
                else:
                    self.assertIsNone(snap.last_price)

    def test_news_released_once_and_never_early(self):
        _, probes, _ = self._run()
        for p in probes:
            delivered = {}
            for obs in p.seen:
                for ev in obs.news:
                    self.assertLessEqual(ev.release_time, obs.timestamp)
                    self.assertNotIn(ev.headline, delivered)   # exactly once
                    delivered[ev.headline] = obs.timestamp
            self.assertEqual(delivered, {"early": 3, "a": 7, "b": 7, "mid": 25})

    def test_hub_refuses_wrong_snapshot_tick(self):
        cfg = SimulatorConfig(symbols=("X",))
        sim = MarketSimulator(cfg, [ProbeAgent("p")])
        with self.assertRaises(LookAheadError):
            sim.hub.build_observations(5, 0, 5)
        sim.step()
        with self.assertRaises(LookAheadError):
            sim.hub.build_observations(0, 0, 0)   # replaying the past with newer data

    def test_observation_is_read_only(self):
        sim, probes, _ = self._run(steps=3)
        obs = probes[0].seen[-1]
        with self.assertRaises(Exception):
            obs.snapshots["X"] = None
        with self.assertRaises(Exception):
            obs.timestamp = 99

    def test_per_agent_news_delay_strict_anti_leakage(self):
        cfg = SimulatorConfig(symbols=("X",), steps_per_day=50, initial_positions={"X": 100})
        fast, slow = ProbeAgent("fast"), ProbeAgent("slow")
        news = [NewsEvent(10, "EIA shock", symbol="X", sentiment=+1.0, value=-2.0)]
        sim = MarketSimulator(cfg, [fast, slow], news)
        sim.hub.set_news_delay("slow", 5)
        sim.run(num_steps=20)

        fast_hits = [(o.timestamp, e.headline) for o in fast.seen for e in o.news]
        slow_hits = [(o.timestamp, e.headline) for o in slow.seen for e in o.news]
        self.assertEqual(fast_hits, [(10, "EIA shock")])
        self.assertEqual(slow_hits, [(15, "EIA shock")])

    def test_counterfactual_news_helpers(self):
        evs = [NewsEvent(10, "CPI surprise", symbol="X", sentiment=+0.8, value=0.5)]
        flipped = flip_news(evs)
        delayed = delay_news(evs, 7)
        self.assertEqual(flipped[0].sentiment, -0.8)
        self.assertEqual(flipped[0].value, -0.5)
        self.assertEqual(delayed[0].release_time, 17)


# --------------------------------------------------------------------------- 6
def build_sim(seed):
    cfg = SimulatorConfig(symbols=("AAA", "BBB"), initial_prices={"AAA": 100.0, "BBB": 20.0},
                          steps_per_day=50, seed=seed, fee_rate=0.0005, lot_size=10,
                          initial_positions={"AAA": 1000, "BBB": 1000})
    agents = [TrivialAgent(f"t{i}", invalid_prob=0.2) for i in range(8)]
    agents += [RSIAgent(f"r{i}", period=5 + i) for i in range(3)]
    return MarketSimulator(cfg, agents, [NewsEvent(60, "boom", "AAA", 1.0)])


def signature(sim):
    trades = tuple((t.trade_id, t.symbol, t.timestamp, t.price_ticks, t.quantity, t.buyer_id,
                    t.seller_id, t.buy_order_id, t.sell_order_id) for t in sim.exchange.trade_log)
    accts = tuple((a.agent_id, a.cash, tuple(a.positions.items()))
                  for a in sim.exchange.accounts.values())
    return trades, accts


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_run(self):
        a = build_sim(11).run(num_days=4)
        b = build_sim(11).run(num_days=4)
        self.assertGreater(len(a.exchange.trade_log), 100)
        self.assertEqual(signature(a), signature(b))
        self.assertEqual(a.exchange.reject_reasons, b.exchange.reject_reasons)

    def test_different_seed_differs(self):
        a = build_sim(11).run(num_days=2)
        c = build_sim(12).run(num_days=2)
        self.assertNotEqual(signature(a), signature(c))

    def test_simulation_conserves_and_audits(self):
        sim = build_sim(5).run(num_days=4)
        self.assertTrue(sim.conservation_ok())
        self.assertEqual(sim.exchange.audit(), [])
        self.assertEqual(sim.hub.agent_errors, 0)
        self.assertGreater(sim.exchange.stats["rejected"], 0)   # invalid requests happened


class TestAgents(unittest.TestCase):
    def test_rsi_values(self):
        agent = RSIAgent("r", period=3)
        prices = [10, 11, 12, 13]   # only gains -> RSI 100
        vals = [agent.update("X", p, t) for t, p in enumerate(prices)]
        self.assertEqual(vals[:3], [None, None, None])
        self.assertEqual(vals[3], 100.0)
        agent2 = RSIAgent("r2", period=2)
        vals2 = [agent2.update("X", p, t) for t, p in enumerate([10, 12, 11])]
        self.assertAlmostEqual(vals2[2], 100 - 100 / (1 + (2 / 2) / (1 / 2)))  # RS = 2 -> 66.67
        self.assertEqual(agent2.update("X", 50, 2), vals2[2])  # same timestamp ignored

    def test_crashing_agent_is_isolated(self):
        class Crash(BaseAgent):
            def on_observation(self, obs):
                raise RuntimeError("boom")

        sim = MarketSimulator(SimulatorConfig(symbols=("X",), steps_per_day=5),
                              [Crash("c"), TrivialAgent("t")])
        sim.run(num_steps=10)
        self.assertEqual(sim.hub.agent_errors, 10)
        self.assertEqual(sim.exchange.audit(), [])

    def test_market_maker_quotes_two_sides(self):
        cfg = SimulatorConfig(symbols=("X",), initial_prices={"X": 100.0},
                              steps_per_day=50, initial_positions={"X": 500})
        mm = MarketMakerAgent("mm", half_spread_ticks=3, num_levels=2, order_lots=5,
                              refresh_interval=1)
        sim = MarketSimulator(cfg, [mm])
        sim.run(num_steps=2)
        book = sim.exchange.books["X"]
        self.assertIsNotNone(book.best_bid)
        self.assertIsNotNone(book.best_ask)
        self.assertLess(book.best_bid, 100.0)
        self.assertGreater(book.best_ask, 100.0)
        self.assertEqual(sim.exchange.audit(), [])

    def test_fundamentalist_reacts_to_news(self):
        cfg = SimulatorConfig(symbols=("X",), initial_prices={"X": 100.0},
                              steps_per_day=50, initial_positions={"X": 500},
                              settlement_t_plus_n=0)
        mm = MarketMakerAgent("mm", half_spread_ticks=2, order_lots=10, refresh_interval=1)
        fund = FundamentalistAgent("fund", initial_noise_pct=0.0, news_impact_pct=0.03,
                                   cooldown_ticks=1)
        news = [NewsEvent(5, "Strong earnings", symbol="X", sentiment=+1.0)]
        sim = MarketSimulator(cfg, [mm, fund], news)
        sim.run(num_steps=10)
        self.assertGreater(fund.fair_value["X"], 102.0)
        self.assertGreater(sim.exchange.accounts["fund"].positions["X"], 500)
        self.assertTrue(sim.conservation_ok())
        self.assertEqual(sim.exchange.audit(), [])

    def test_heterogeneous_ecology_runs_cleanly(self):
        cfg = SimulatorConfig(symbols=("AAA", "BBB"),
                              initial_prices={"AAA": 100.0, "BBB": 50.0},
                              steps_per_day=50, lot_size=10, fee_rate=0.0005,
                              initial_positions={"AAA": 1000, "BBB": 1000}, seed=99)
        agents = [
            MarketMakerAgent("mm_0", order_lots=3),
            MarketMakerAgent("mm_1", half_spread_ticks=3, order_lots=3),
            FundamentalistAgent("fund_0", news_impact_pct=0.03),
            FundamentalistAgent("fund_1", news_impact_pct=0.02),
            MomentumAgent("mom_0", lookback=4),
            MomentumAgent("mom_1", lookback=8),
            RSIAgent("rsi_0", period=8),
            TrivialAgent("noise_0"),
            TrivialAgent("noise_1"),
        ]
        news = [NewsEvent(20, "AAA surge", symbol="AAA", sentiment=+1.0),
                NewsEvent(60, "BBB drop", symbol="BBB", sentiment=-1.0)]
        sim = MarketSimulator(cfg, agents, news).run(num_days=2)
        self.assertGreater(sim.totals["trades"], 50)
        self.assertTrue(sim.conservation_ok())
        self.assertEqual(sim.exchange.audit(), [])
        self.assertEqual(sim.hub.agent_errors, 0)

    def test_llm_agent_event_driven_calls_and_trading(self):
        cfg = SimulatorConfig(symbols=("AAA",), initial_prices={"AAA": 100.0},
                              steps_per_day=50, initial_positions={"AAA": 500},
                              settlement_t_plus_n=0, seed=5)
        mm = MarketMakerAgent("mm", half_spread_ticks=2, order_lots=10, refresh_interval=1)
        llm = LLMAgent("llm_0", llm_fn=mock_llm_fn, cooldown_ticks=1)
        news = [NewsEvent(5, "AAA beats earnings strongly", symbol="AAA", sentiment=+1.0)]
        sim = MarketSimulator(cfg, [mm, llm], news).run(num_steps=15)

        # Called ONLY on the 1 news tick (not all 15 ticks!)
        self.assertEqual(llm.calls_made, 1)
        self.assertEqual(llm.parse_failures, 0)
        self.assertGreater(llm.fair_value["AAA"], 102.0)
        self.assertGreater(sim.exchange.accounts["llm_0"].positions["AAA"], 500)
        self.assertTrue(sim.conservation_ok())
        self.assertEqual(sim.exchange.audit(), [])

    def test_llm_agent_handles_bad_json_and_budget_cap(self):
        cfg = SimulatorConfig(symbols=("AAA",), steps_per_day=50, initial_positions={"AAA": 100})
        bad_llm = LLMAgent("bad", llm_fn=lambda _: "not json at all", max_calls=1)
        fenced_llm = LLMAgent(
            "fenced",
            llm_fn=lambda _: '```json\n{"fair_value_shift_pct": 0.05, "confidence": 0.9}\n```',
            max_calls=1,
        )
        news = [NewsEvent(2, "News 1", symbol="AAA"), NewsEvent(5, "News 2", symbol="AAA")]
        sim = MarketSimulator(cfg, [bad_llm, fenced_llm], news).run(num_steps=10)

        self.assertEqual(bad_llm.calls_made, 1)       # respected max_calls=1
        self.assertEqual(bad_llm.parse_failures, 1)   # failed safely, did not crash
        self.assertEqual(fenced_llm.calls_made, 1)
        self.assertEqual(fenced_llm.parse_failures, 0)
        self.assertAlmostEqual(fenced_llm.fair_value["AAA"], 105.0)
        self.assertEqual(sim.hub.agent_errors, 0)


# --------------------------------------------------------------------------- 7
class TestStressAndThroughput(unittest.TestCase):
    def test_random_stress_20000_requests(self):
        rng = random.Random(2024)
        agents = [f"a{i}" for i in range(12)]
        ex = make_exchange(agents=agents, cash=50_000.0, positions={"X": 300, "Y": 300},
                           symbols=("X", "Y"), initial_prices={"X": 100.0, "Y": 10.0},
                           fee_rate=0.001, lot_size=1, daily_price_limit_pct=0.1,
                           settlement_t_plus_n=1)
        cash0, shares0 = ex.total_cash_ticks(), ex.total_shares()
        accepted = rejected = 0
        day = 0
        for i in range(20_000):
            if i and i % 2_500 == 0:      # roll the trading day
                ex.end_day()
                day += 1
                ex.begin_day(day)
            agent = rng.choice(agents)
            sym = rng.choice(("X", "Y"))
            ref = ex.reference_ticks[sym]
            roll = rng.random()
            if roll < 0.55:
                px = (ref + rng.randint(-int(ref * 0.12), int(ref * 0.12))) * 0.01
                action = Action.submit(sym, rng.choice((BUY, SELL)), rng.randint(1, 40), round(px, 2))
            elif roll < 0.70:
                action = Action.submit(sym, rng.choice((BUY, SELL)), rng.randint(1, 80),
                                       order_type=OrderType.MARKET)
            elif roll < 0.90:
                action = Action.cancel_order(rng.randint(1, ex._next_order_id + 5))
            elif roll < 0.95:
                action = Action.submit(sym, BUY, 10**7, ref * 0.01)     # insufficient cash
            else:
                action = Action.submit(sym, rng.choice((BUY, SELL)), rng.choice((0, -5, 3)),
                                       round(ref * 0.01 + rng.choice((0.005, 0.0)), 3))
            r = ex.process_batch([(agent, action)], i)[0]
            accepted += r.accepted
            rejected += not r.accepted
            if i % 1_000 == 0:
                self.assertEqual(ex.audit(), [], f"after request {i}")
        self.assertEqual(ex.audit(), [])
        self.assertEqual(ex.total_cash_ticks(), cash0)
        self.assertEqual(ex.total_shares(), shares0)
        self.assertGreater(ex.stats["trades"], 1_000)
        self.assertGreater(rejected, 1_000)
        self.assertEqual(accepted + rejected, 20_000)
        for a in ex.accounts.values():
            self.assertGreaterEqual(a.cash, 0)

    def test_throughput_100k_limit_orders(self):
        n = 100_000
        rng = random.Random(1)
        agents = [f"a{i}" for i in range(50)]
        ex = make_exchange(agents=agents, cash=1e9, positions={"X": 10**7},
                           keep_trade_log=False)
        orders = [(rng.choice(agents),
                   Action.submit("X", BUY if rng.random() < 0.5 else SELL, rng.randint(1, 100),
                                 round(100.0 + rng.randint(-50, 50) * 0.01, 2)))
                  for _ in range(n)]
        start = time.perf_counter()
        for k in range(0, n, 1_000):           # batches of 1,000 requests per tick
            ex.process_batch(orders[k:k + 1_000], k // 1_000)
        elapsed = time.perf_counter() - start
        rate = n / elapsed
        print(f"\n[benchmark] {n:,} limit orders in {elapsed:.3f}s -> {rate:,.0f} orders/s, "
              f"{ex.stats['trades']:,} trades, {len(ex.books['X']):,} resting")
        self.assertEqual(ex.stats["accepted"], n)
        self.assertEqual(ex.audit(), [])
        self.assertGreater(rate, 5_000)


# --------------------------------------------------------------------------- 8
class TestCheckpointAndFork(unittest.TestCase):
    def _warm_sim(self, steps=20):
        cfg = SimulatorConfig(symbols=("CL",), initial_prices={"CL": 75.0},
                              steps_per_day=100, seed=42, fee_rate=0.0002, lot_size=1,
                              initial_positions={"CL": 500})
        agents = [TrivialAgent(f"bg_{i}", invalid_prob=0.05) for i in range(6)]
        news = [NewsEvent(25, "original scheduled news", symbol="CL", sentiment=+0.8)]
        sim = MarketSimulator(cfg, agents, news)
        sim.run(num_steps=steps)
        return sim

    def test_fork_matches_uninterrupted_run_exactly(self):
        sim = self._warm_sim(20)
        ckpt = sim.checkpoint()
        forked = ckpt.fork()

        # Exact B_0 parity before stepping
        self.assertEqual(forked.t, sim.t)
        self.assertEqual(forked.exchange.books["CL"].snapshot(forked.t - 1),
                         sim.exchange.books["CL"].snapshot(sim.t - 1))

        # Continuing both produces bit-for-bit identical trades & accounts
        sim.run(num_steps=30)
        forked.run(num_steps=30)
        self.assertEqual(signature(sim), signature(forked))
        self.assertTrue(forked.conservation_ok())
        self.assertEqual(forked.exchange.audit(), [])

    def test_fork_isolation_and_counterfactual_interventions(self):
        sim = self._warm_sim(20)
        ckpt = sim.checkpoint()
        b0_snap = sim.exchange.books["CL"].snapshot(sim.t - 1)

        # World A: no event (replace_news=True, no news)
        world_a = ckpt.fork(replace_news=True)
        # World B: positive shock + extra agents
        world_b = ckpt.fork(
            extra_agents=[RSIAgent("ev_rsi", period=5, trade_lots=5),
                          TrivialAgent("ev_triv", market_prob=0.4, invalid_prob=0.0)],
            news=[NewsEvent(22, "EIA surprise draw", symbol="CL", sentiment=+1.0, value=-2.5)],
            replace_news=True,
        )
        # World C: sign-flipped shock, same extra agents
        world_c = ckpt.fork(
            extra_agents=[RSIAgent("ev_rsi", period=5, trade_lots=5),
                          TrivialAgent("ev_triv", market_prob=0.4, invalid_prob=0.0)],
            news=[NewsEvent(22, "EIA surprise build", symbol="CL", sentiment=-1.0, value=+2.5)],
            replace_news=True,
        )

        # All worlds start from identical B_0
        for w in (world_a, world_b, world_c):
            self.assertEqual(w.exchange.books["CL"].snapshot(w.t - 1), b0_snap)

        for w in (world_a, world_b, world_c):
            w.run(num_steps=25)
            self.assertTrue(w.conservation_ok())
            self.assertEqual(w.exchange.audit(), [])

        # Checkpoint itself was never mutated by any fork
        fresh = ckpt.fork()
        self.assertEqual(fresh.t, 20)
        self.assertEqual(fresh.exchange.books["CL"].snapshot(fresh.t - 1), b0_snap)

        # News delivered accurately per counterfactual world
        self.assertEqual(world_a.hub.released_news, [])
        self.assertEqual([(t, e.headline) for t, e in world_b.hub.released_news],
                         [(22, "EIA surprise draw")])
        self.assertEqual([(t, e.headline) for t, e in world_c.hub.released_news],
                         [(22, "EIA surprise build")])
        self.assertNotEqual(signature(world_b), signature(world_c))

    def test_fork_seed_override_is_deterministic(self):
        ckpt = self._warm_sim(15).checkpoint()
        w1 = ckpt.fork(seed=101).run(num_steps=20)
        w2 = ckpt.fork(seed=101).run(num_steps=20)
        w3 = ckpt.fork(seed=202).run(num_steps=20)
        self.assertEqual(signature(w1), signature(w2))
        self.assertNotEqual(signature(w1), signature(w3))


# --------------------------------------------------------------------------- 9
class TestMetrics(unittest.TestCase):
    def test_stylized_facts_microstructure_and_event_response(self):
        cfg = SimulatorConfig(symbols=("AAA",), initial_prices={"AAA": 100.0},
                              steps_per_day=100, lot_size=1, fee_rate=0.0002,
                              initial_positions={"AAA": 1000}, settlement_t_plus_n=0, seed=7)
        agents = [
            MarketMakerAgent("mm_0", half_spread_ticks=2, order_lots=10, refresh_interval=1),
            MarketMakerAgent("mm_1", half_spread_ticks=3, order_lots=10, refresh_interval=2),
            FundamentalistAgent("fund_0", initial_noise_pct=0.0, news_impact_pct=0.04,
                                cooldown_ticks=1),
            FundamentalistAgent("fund_1", initial_noise_pct=0.0, news_impact_pct=0.03,
                                cooldown_ticks=1),
            MomentumAgent("mom_0", lookback=3, cooldown_ticks=2),
            TrivialAgent("noise_0", invalid_prob=0.0),
        ]
        news = [NewsEvent(20, "Bullish shock", symbol="AAA", sentiment=+1.0)]
        sim = MarketSimulator(cfg, agents, news).run(num_steps=60)

        sf = compute_stylized_facts(sim, "AAA")
        self.assertGreater(sf.volatility_bps, 0.0)
        self.assertTrue(-1.0 <= sf.abs_return_acf1 <= 1.0)
        self.assertTrue(-1.0 <= sf.abs_return_volume_corr <= 1.0)
        self.assertTrue(0.0 <= sf.near_limit_freq <= 1.0)

        ms = compute_microstructure(sim, "AAA")
        self.assertIsNotNone(ms.mean_spread)
        self.assertGreater(ms.mean_depth, 0.0)
        self.assertGreater(ms.total_volume, 0)
        self.assertGreaterEqual(ms.max_drawdown_pct, 0.0)

        ev = compute_event_response(sim, "AAA", event_tick=20)
        self.assertGreater(ev.permanent_impact_pct, 0.0)
        self.assertGreaterEqual(ev.overshoot_pct, 0.0)
        self.assertGreaterEqual(ev.time_to_consensus, 0)

        scores = compute_agent_scores(sim)
        self.assertEqual(len(scores), len(agents))
        self.assertEqual(scores[0].pnl, max(s.pnl for s in scores))

        board = format_scoreboard(sim, "AAA", event_tick=20)
        self.assertIn("Stylized Facts", board)
        self.assertIn("Event Response", board)

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".csv") as tmp:
            export_trace_csv(sim, "AAA", tmp.name)
            with open(tmp.name, encoding="utf-8") as f:
                rows = f.read().strip().splitlines()
            self.assertEqual(len(rows), 61)  # header + 60 ticks

            # Verify real-market CSV fact parser matches our exported trace
            csv_sf = compute_stylized_facts_from_csv(tmp.name, symbol="AAA",
                                                     price_col="mark_price", volume_col="volume")
            self.assertAlmostEqual(csv_sf.volatility_bps, sf.volatility_bps, places=6)
            self.assertAlmostEqual(csv_sf.excess_kurtosis, sf.excess_kurtosis, places=6)

        z = compare_to_reference(sim, "AAA", DEFAULT_EQUITY_REFERENCE)
        self.assertEqual(set(z.keys()), {"volatility_bps", "excess_kurtosis", "abs_return_acf1",
                                         "abs_return_volume_corr", "near_limit_freq"})


if __name__ == "__main__":
    unittest.main()
