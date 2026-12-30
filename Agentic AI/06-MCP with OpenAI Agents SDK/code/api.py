# api.py — an HTTP API over the trading floor, for a separate frontend to consume
#
# WHAT IS THIS FILE?
# A thin FastAPI app that serves the same data the Gradio dashboard reads, as
# JSON. Lab 4's dashboard lived inside the Python process and read accounts.db
# directly, which is quick to build and perfect as an internal tool. A production
# system is normally split: the backend publishes data over HTTP, and a separate
# web app consumes it. This file is that split for our trading floor.
#
# WHAT IT IS NOT
# It does not run the traders. The engine (trading_floor.py) keeps running on its
# own and writes to the database out of band; every endpoint here is READ-ONLY.
# That separation is the point: the agents do not depend on a web server being
# up, and the web server does not depend on an agent run being in progress.
#
# HOW TO RUN IT
#   uv run uvicorn api:app --port 8000
#   (in the course's package layout: uv run uvicorn backend.api:app --port 8000)
#
# Run it from the directory that holds accounts.db, so it reads the same database
# the engine writes. FastAPI serves interactive docs at http://localhost:8000/docs.

from fastapi import FastAPI, HTTPException

import market
from accounts import Account
from database import read_log
from trading_floor import lastnames, names, short_model_names

# The same log colours the Gradio dashboard used, so any client reproduces the
# same panel. Colour is decided here, server-side, because the mapping belongs to
# the meaning of the log types — which the backend owns — not to a stylesheet.
LOG_COLORS = {
    "trace": "#87CEEB",      # trace start/end
    "agent": "#00dddd",      # an agent run
    "function": "#00dd00",   # a tool call
    "generation": "#dddd00", # an LLM generation
    "response": "#aa00dd",   # a model response
    "account": "#dd0000",    # account activity: buy, sell, strategy change
    "error": "#ff7800",      # a failed run, written by Trader.run()
}
DEFAULT_LOG_COLOR = "#87CEEB"

# The roster is derived from trading_floor so the API and the engine can never
# disagree about who is on the floor or which model each trader runs.
roster = [
    {"name": name, "lastname": lastname, "model_name": model_name}
    for name, lastname, model_name in zip(names, lastnames, short_model_names)
]
roster_by_name = {trader["name"].lower(): trader for trader in roster}

app = FastAPI(title="Trading Floor")


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS — the small amount of computation this API does
# ═══════════════════════════════════════════════════════════════════════════════


def average_cost(account: Account, symbol: str) -> float:
    """Average price paid across this symbol's buys, for per-holding profit.

    Buys have a positive quantity and sells a negative one, so filtering on
    `quantity > 0` isolates purchases. Dividing total spend by total shares
    bought gives the cost basis the unrealised P&L is measured against.

    Note this is a simple average over all buys ever made, not a FIFO or
    tax-lot calculation. Good enough for a dashboard, not for an accountant.
    """
    spend = sum(
        t.price * t.quantity
        for t in account.transactions
        if t.symbol == symbol and t.quantity > 0
    )
    bought = sum(t.quantity for t in account.transactions if t.symbol == symbol and t.quantity > 0)
    return spend / bought if bought else 0.0


def holdings_detail(account: Account) -> list[dict]:
    """Current holdings enriched with price, market value and unrealised profit.

    The account itself stores only {symbol: quantity}. Everything a dashboard
    wants to show — what it is worth now, what it cost, whether it is up — is
    derived here, which keeps that arithmetic out of every client that renders it.

    `market.get_share_price` is cached (a live price for a minute, a closing
    price for an hour), so polling this endpoint every few seconds does not
    hammer the market data API.
    """
    details = []
    for symbol, quantity in account.holdings.items():
        price = market.get_share_price(symbol)
        cost = average_cost(account, symbol)
        details.append(
            {
                "symbol": symbol,
                "quantity": quantity,
                "price": price,
                "avg_cost": cost,
                "market_value": price * quantity,
                "unrealized_pnl": (price - cost) * quantity,
            }
        )
    return details


def require_trader(name: str) -> dict:
    """Look up a trader by name, case-insensitively, or raise a 404.

    Validating against the roster rather than against the database matters: it
    stops an arbitrary path segment from creating an empty account as a side
    effect, because `Account.get()` creates on miss.
    """
    trader = roster_by_name.get(name.lower())
    if not trader:
        raise HTTPException(status_code=404, detail=f"Unknown trader {name}")
    return trader


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS — four of them, all GET, all read-only
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/traders")
def get_traders() -> list[dict]:
    """The four traders on the floor.

    The client calls this once at startup to decide how many panels to build.
    Add a fifth trader to trading_floor.py and the frontend grows a panel with
    no frontend change at all.
    """
    return roster


@app.get("/api/market")
def get_market() -> dict:
    """Which price source is live, and whether the market is open.

    This is what drives the "Live market" / "Simulated" badge. Surfacing it
    explicitly matters: a chart of simulated prices looks exactly like a chart of
    real ones, and nobody should have to guess which they are looking at.
    """
    source = "massive" if market.massive_api_key else "simulator"
    return {"source": source, "is_market_open": market.is_market_open()}


@app.get("/api/traders/{name}")
def get_trader(name: str) -> dict:
    """A trader's full state: value, profit, holdings, transactions and history.

    Portfolio value is computed here rather than read from the account, because
    holdings must be marked to the current market price. Cash plus the market
    value of every holding is the number the dashboard shows.

    `strategy` is included because it changes: `change_strategy` is one of the
    trader's tools, and watching that text rewrite itself is the visible form of
    the evaluation feedback loop.

    `time_series` seeds the client's chart with the history already on the
    account; the client then appends a point per poll so the line keeps moving.
    """
    trader = require_trader(name)
    account = Account.get(name)
    holdings = holdings_detail(account)
    portfolio_value = account.balance + sum(h["market_value"] for h in holdings)
    return {
        "name": trader["name"],
        "lastname": trader["lastname"],
        "model_name": trader["model_name"],
        "balance": account.balance,
        "strategy": account.strategy,
        "portfolio_value": portfolio_value,
        "pnl": account.calculate_profit_loss(portfolio_value),
        "holdings": holdings,
        "transactions": account.list_transactions(),
        "time_series": [
            {"datetime": ts, "value": value} for ts, value in account.portfolio_value_time_series
        ],
    }


@app.get("/api/traders/{name}/logs")
def get_trader_logs(name: str, last_n: int = 13) -> list[dict]:
    """Recent trace and account log lines, oldest first, with their panel colour.

    These are the rows LogTracer wrote while the trader ran (see tracers.py), so
    this endpoint is the far end of the custom tracing pipeline: SDK span →
    LogTracer → SQLite → here → the browser.

    `last_n` is a query parameter with a default, so a client can ask for a
    longer scrollback without a new endpoint. The log is polled more often than
    the portfolio data — it is the part that changes second by second.
    """
    require_trader(name)
    rows = list(read_log(name, last_n))
    return [
        {
            "datetime": ts,
            "type": kind,
            "message": message,
            "color": LOG_COLORS.get(kind, DEFAULT_LOG_COLOR),
        }
        for ts, kind, message in rows
    ]
