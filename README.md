# MarketPop-inspired v1 market simulator

Standard library only (Python 3.9+; tested on 3.14).

```
marketsim/
  config.py        SimulatorConfig (symbols, tick/lot size, band, T+N, fees, seed, ...)
  models.py        Side, OrderType, OrderStatus, Order, CancelOrder, Action, Trade,
                   BookSnapshot, NewsEvent, AccountView, Observation, RequestResult
  order_book.py    OrderBook: heaps + per-level FIFO deques + lazy O(1) cancel
  exchange.py      Exchange: validation, price band, reservations, matching,
                   T+N settlement, fees, mark_exchange, audit()
  information.py   InformationHub: t-1 snapshots + due news -> Observation
  simulator.py     MarketSimulator: tick loop, day rollover, stats
  agents/          BaseAgent, TrivialAgent (incl. invalid requests), RSIAgent
run_demo.py        end-to-end demo + throughput
tests/             unittest suite
```

```bash
python3 run_demo.py
python3 -m unittest discover -s tests
```

Engine conventions: prices and cash are integer ticks internally; fees are rounded
down (so per-fill fees never exceed the reserved fee); day orders are cancelled at
each session close; the next day's reference price is the previous close (mark).
