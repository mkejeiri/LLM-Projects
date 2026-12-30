# autonomous_traders.py — Lab 4 as a runnable tour of the trading floor
#
# WHAT IS THIS FILE?
# The notebook walkthrough of the capstone, turned into a CLI. Every subcommand
# corresponds to a step of the lab, so you can run the pieces one at a time and
# watch each one work before starting the whole floor.
#
# HOW TO RUN IT
#   uv run autonomous_traders.py price AAPL      # market data, no agents involved
#   uv run autonomous_traders.py reset           # ⚠️ create/wipe the four accounts
#   uv run autonomous_traders.py account Warren  # balance and strategy
#   uv run autonomous_traders.py tools           # start all 6 servers, count tools
#   uv run autonomous_traders.py research "What's the latest news on Amazon?"
#   uv run autonomous_traders.py researcher-tool # show the as_tool name/description
#   uv run autonomous_traders.py trade Warren    # one full trading run
#   uv run autonomous_traders.py report Warren   # read the account MCP resource
#   uv run autonomous_traders.py floor           # the engine loop (Ctrl-C to stop)
#
# WHAT YOU NEED IN .env (names only — never commit the values)
#   OPENROUTER_API_KEY / OPENROUTER_BASE_URL   required: the LLM calls
#   OPENAI_API_KEY                             optional: uploads traces
#   TAVILY_API_KEY                             required: the researcher's search
#   MASSIVE_API_KEY                            optional: live market data
#   PUSHOVER_USER / PUSHOVER_TOKEN             optional: push notifications
#   RUN_EVERY_N_MINUTES / RUN_EVEN_WHEN_MARKET_IS_CLOSED / USE_MANY_MODELS
#                                              optional: engine settings
#
# ⚠️  Not for real trading decisions. Educational project, fake accounts.

import argparse
import asyncio
import functools
import json
import os
import subprocess
import sys
from contextlib import AsyncExitStack

from dotenv import load_dotenv
from openai import AsyncOpenAI

from accounts import Account
from accounts_client import read_accounts_resource
from agents import (
    Agent,
    RunContextWrapper,
    Runner,
    add_trace_processor,
    set_default_openai_api,
    set_default_openai_client,
    trace,
)
from market import get_share_price
from mcp_servers import researcher_mcp_servers, trader_mcp_servers
from tracers import LogTracer
from traders import Trader, get_researcher, get_researcher_tool

load_dotenv(override=True)

MODEL = "openai/gpt-5.4-mini"


def configure_llm() -> None:
    """Route LLM calls through OpenRouter, keep OpenAI for tracing.

    Same setup as Labs 1-3. Note that traders.py also builds its own provider
    clients for per-trader models; this call sets the default used by anything
    that does not specify one.
    """
    client = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.environ["OPENROUTER_BASE_URL"],
    )
    set_default_openai_client(client, use_for_tracing=True)
    set_default_openai_api("chat_completions")


def patch_windows_stdio() -> None:
    """Give stdio MCP servers a real stderr handle on Windows.

    A stdio server started from a Windows Jupyter kernel writes its banner to a
    stderr with no file descriptor behind it and dies with
    `io.UnsupportedOperation: fileno`. Pre-binding errlog= to the null device
    fixes it and changes nothing on Mac or Linux beyond hiding the banner.
    """
    import agents.mcp.server

    agents.mcp.server.stdio_client = functools.partial(
        agents.mcp.server.stdio_client, errlog=subprocess.DEVNULL
    )


# ═══════════════════════════════════════════════════════════════════════════════
# THE TOUR
# ═══════════════════════════════════════════════════════════════════════════════


def price(symbol: str) -> None:
    """Market data, with no agents in sight.

    get_share_price hits Massive/Polygon when a key is configured and simulates a
    price otherwise. It is ordinary Python — an API call and a cache — and it is
    what values the traders' portfolios.
    """
    print(f"{symbol}: {get_share_price(symbol)}")


def reset() -> None:
    """Create the four accounts and install their strategies.

    Guarded behind a confirmation because reset wipes balance, holdings and the
    full transaction history. Run it once, at the start, and never again unless
    you mean to erase everything.
    """
    answer = input("This WIPES all four accounts and their trade history. Type 'reset' to confirm: ")
    if answer.strip().lower() != "reset":
        print("Cancelled.")
        return
    from reset import reset_traders

    reset_traders()
    print("Four traders reset to $10,000 each, with their starting strategies.")


def account(name: str) -> None:
    """Read a trader's balance and strategy straight from the business logic.

    No MCP here — this is Account.get(), the same object the accounts server
    wraps. Useful for telling "the agent did nothing" apart from "the data is
    not there".
    """
    acc = Account.get(name)
    print("Balance:", acc.balance)
    print("Holdings:", acc.get_holdings())
    print("Strategy:", acc.get_strategy() or "(none set — run `reset` first)")


async def tools() -> None:
    """Start all six MCP servers and count the tools they expose.

    This is the first thing to run after setup: it proves every server installs
    and starts on your machine. Expect it to be slow the first time — uvx and npx
    are downloading packages, around 37 seconds — and about 17 tools across 6
    servers.

    `run_context` and `agent` are optional on current SDK versions (0.3.x), and
    passing throwaway ones mirrors what the SDK does internally during a real
    run. `await server.list_tools()` works too.
    """
    servers = trader_mcp_servers() + researcher_mcp_servers("Warren")
    count = 0
    dummy_context = RunContextWrapper(context=None)
    dummy_agent = Agent(name="temp")

    for server in servers:
        async with server:
            server_tools = await server.list_tools(run_context=dummy_context, agent=dummy_agent)
            count += len(server_tools)
            print(f"  {server.name}: {[t.name for t in server_tools]}")
    print(f"\nWe have {len(servers)} MCP servers, and {count} tools")


async def research(question: str) -> None:
    """Run the researcher on its own, the way a trader would call it.

    AsyncExitStack starts the researcher's three servers (fetch, Tavily, memory)
    in one statement and tears them all down afterwards. max_turns=30 gives it
    room for several searches, a few page fetches and its knowledge graph writes.
    """
    async with AsyncExitStack() as stack:
        servers = [
            await stack.enter_async_context(server)
            for server in researcher_mcp_servers("Warren")
        ]
        researcher = await get_researcher(servers, MODEL)
        with trace("Researcher"):
            result = await Runner.run(researcher, question, max_turns=30)
    print(result.final_output)


async def researcher_tool_info() -> None:
    """Show what the trader actually sees of the researcher.

    Not the instructions, not the tools, not the memory — just a name and a
    description. That is the whole interface created by `as_tool`, and it is why
    the description in templates.py matters so much.
    """
    researcher_tool = await get_researcher_tool(researcher_mcp_servers("Warren"), MODEL)
    print("Tool name:", researcher_tool.name)
    print("Description:", researcher_tool.description)


async def trade(name: str) -> None:
    """One complete trading run for one trader.

    Registering LogTracer first means this run is mirrored into the database, so
    it shows up in the dashboard exactly as an engine-driven run would.

    Expect it to take a minute or so, and expect "no trades" to be a legitimate
    outcome — declining to trade on a thin cash balance is a decision, not a
    failure. If PUSHOVER_* is configured, the summary arrives on your phone.
    """
    add_trace_processor(LogTracer())
    trader = Trader(name, "Patience", MODEL)
    await trader.run()
    print(f"{name} finished. Check the dashboard, your phone, or `report {name}`.")


async def report(name: str) -> None:
    """Read the account back through its MCP resource.

    This is the resource half of MCP, which the Agents SDK does not expose
    automatically — accounts_client.py is what makes it reachable. The last
    transaction tells you whether the run above actually traded.
    """
    resources = await read_accounts_resource(name)
    info = json.loads(resources)
    print("Balance:", info.get("balance"))
    print("Holdings:", info.get("holdings"))
    print("Last transaction:", info["transactions"][-1] if info.get("transactions") else "No trades yet")


async def floor() -> None:
    """Start the engine: all four traders, on a loop, until you stop it."""
    from trading_floor import run_every_n_minutes

    await run_every_n_minutes()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lab 4 — the autonomous traders capstone",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="look up a share price (no agents)")
    p_price.add_argument("symbol", nargs="?", default="AAPL")

    sub.add_parser("reset", help="create/WIPE the four accounts and set strategies")

    p_account = sub.add_parser("account", help="show a trader's balance and strategy")
    p_account.add_argument("name", nargs="?", default="Warren")

    sub.add_parser("tools", help="start all six MCP servers and count their tools")

    p_research = sub.add_parser("research", help="run the researcher agent on its own")
    p_research.add_argument("question", nargs="?", default="What's the latest news on Amazon?")

    sub.add_parser("researcher-tool", help="show the researcher's name and description as a tool")

    p_trade = sub.add_parser("trade", help="one full trading run for one trader")
    p_trade.add_argument("name", nargs="?", default="Warren")

    p_report = sub.add_parser("report", help="read a trader's account MCP resource")
    p_report.add_argument("name", nargs="?", default="Warren")

    sub.add_parser("floor", help="run the whole team on a loop (Ctrl-C to stop)")

    args = parser.parse_args()

    # Patch stdio before any server is spawned; configure the LLM before any
    # agent is built.
    patch_windows_stdio()
    configure_llm()

    # Synchronous commands first — no event loop needed.
    if args.command == "price":
        return price(args.symbol)
    if args.command == "reset":
        return reset()
    if args.command == "account":
        return account(args.name)

    coroutines = {
        "tools": tools,
        "research": lambda: research(args.question),
        "researcher-tool": researcher_tool_info,
        "trade": lambda: trade(args.name),
        "report": lambda: report(args.name),
        "floor": floor,
    }

    try:
        asyncio.run(coroutines[args.command]())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
    if args.command != "floor":
        print("\nTraces: https://platform.openai.com/traces")


if __name__ == "__main__":
    main()
