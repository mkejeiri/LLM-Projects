# mcp_servers.py — every MCP server in the trading floor, in one place
#
# WHAT IS THIS FILE?
# The six MCP servers that give our agents their capabilities, defined as
# parameters and built into `MCPServerStdio` objects on demand.
#
# WHY SEPARATE THE SERVERS?
# Same reason prompts live in templates.py: in an agentic system the servers and
# the prompts ARE the design. Collected here, you can see the whole capability
# surface of the system on one screen, and swapping Playwright in for Fetch is a
# two-line change in a file with no agent logic in it.
#
# THE SIX SERVERS, AND WHO GETS THEM
#
#   Trader agent (3):
#     accounts_server.py   home-made — balance, holdings, buy, sell, strategy
#     push_server.py       home-made — one push notification tool
#     market data          Massive (ex-Polygon.io) if a key is set, else our
#                          own simulated market_server.py
#
#   Researcher agent (3):
#     mcp-server-fetch     read a web page through a local headless browser
#     tavily-mcp           web search, restricted to tavily_search
#     mcp-memory-libsql    a knowledge graph, one database PER TRADER
#
# That is 6 servers and 17 tools. It used to be nearer 40: Massive replaced one
# tool per API endpoint with two tools that explore the API (see the Lab 3 notes
# on progressive disclosure), which is a large context saving for the same
# capability.

import os
from pathlib import Path

from dotenv import load_dotenv

from agents.mcp import MCPServerStdio, create_static_tool_filter

load_dotenv(override=True)

# Every server below is spawned as a child process, and some of them install
# themselves from PyPI or npm on first use. 120 seconds is generous on purpose:
# the default 5 seconds fails reliably, and a cold `uvx mcp-server-fetch` plus a
# cold `npx tavily-mcp` can take the better part of a minute between them.
TIMEOUT_SECONDS = 120

# Paths are resolved relative to THIS file, not the current working directory,
# so the floor behaves the same whether you launch it from a notebook, from the
# dashboard, or from `uv run -m trading_floor`.
HERE = Path(__file__).parent
MEMORY_DIR = HERE / "memory"


# ═══════════════════════════════════════════════════════════════════════════════
# MARKET DATA — pick a server based on whether a key is configured
# ═══════════════════════════════════════════════════════════════════════════════
#
# This is the one branch in the file. With a Massive API key we get real market
# data from their official server; without one we fall back to market_server.py,
# the simulated server from Lab 2. Everything downstream is identical, which is
# what lets the whole project run for someone with no market data subscription.
#
# A note on naming: Massive is the new name for Polygon.io. market.py still reads
# POLYGON_* variables for its own price lookups and plan detection — that is
# Lab 2 code we did not rename — while the MCP server here reads MASSIVE_API_KEY.

massive_api_key = os.getenv("MASSIVE_API_KEY")

if massive_api_key:
    market_params = {
        "command": "uvx",
        # mcp_massive is not on PyPI, so uvx installs it from the GitHub tag.
        # The `--with "mcp<2.0.0"` pin is a real dependency fix: mcp_massive
        # imports mcp.server.fastmcp, which the mcp SDK deleted in 2.0.0, and it
        # does not cap the dependency itself.
        "args": [
            "--with", "mcp<2.0.0",
            "--from", "git+https://github.com/massive-com/mcp_massive@v0.10.0",
            "mcp_massive",
        ],
        "env": {"MASSIVE_API_KEY": massive_api_key},
    }
else:
    market_params = {"command": "uv", "args": ["run", str(HERE / "market_server.py")]}


# ═══════════════════════════════════════════════════════════════════════════════
# THE TRADER'S SERVERS
# ═══════════════════════════════════════════════════════════════════════════════

trader_mcp_server_params = [
    # Our own accounts server: get_balance, get_holdings, buy_shares,
    # sell_shares, change_strategy, plus the account and strategy resources.
    {"command": "uv", "args": ["run", str(HERE / "accounts_server.py")]},
    # Our own push server: one tool, `push`.
    {"command": "uv", "args": ["run", str(HERE / "push_server.py")]},
    # Market data: Massive or simulated, decided above.
    market_params,
]


def trader_mcp_servers() -> list[MCPServerStdio]:
    """Build (but do not start) the trader's three MCP servers.

    Returning unstarted objects is deliberate. `MCPServerStdio` is an async
    context manager: entering it spawns the child process, exiting it kills the
    process. The caller decides the lifetime — see Trader.run_with_mcp_servers,
    which enters them all on an AsyncExitStack so one `async with` covers the
    whole run and nothing leaks if a step raises.
    """
    return [
        MCPServerStdio(params, client_session_timeout_seconds=TIMEOUT_SECONDS)
        for params in trader_mcp_server_params
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# THE RESEARCHER'S SERVERS
# ═══════════════════════════════════════════════════════════════════════════════

# Tavily's server offers search, extract, crawl, map and research. The
# researcher only needs plain search: the heavyweight research tool is slow and
# expensive, and crawl/map invite the agent to wander. Curating the tool list is
# the cheapest context engineering available — see Lab 3, Part 2.
search_only = create_static_tool_filter(allowed_tool_names=["tavily_search"])


def researcher_mcp_server_params(name: str) -> list[dict]:
    """Parameters for the researcher's three servers, for the trader `name`.

    WHY THE NAME MATTERS
    Only the memory server differs between traders, and it differs by design:
    each trader gets its own database file (memory/warren.db, memory/george.db,
    ...). Separate memories keep the research separate. If all four shared one
    graph, Cathie's crypto notes would surface in Warren's value research and the
    four strategies would converge — the opposite of the competition we want.

    Fails fast and loudly when TAVILY_API_KEY is missing. The alternative is a
    server that starts, advertises its tools, and then errors on the first
    search, halfway into a trading run.
    """
    if not os.getenv("TAVILY_API_KEY"):
        raise ValueError("Add TAVILY_API_KEY to your .env file. Part 2 of Lab 3 has the steps.")
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return [
        # Fetch: reads a web page through a local headless browser and returns
        # markdown. Swap in @playwright/mcp if you want click-level control.
        # The `--with "mcp<2"` pin is the same dependency fix as mcp_massive:
        # this server predates the mcp SDK 2.0 removal of mcp.server.fastmcp.
        {"command": "uvx", "args": ["--with", "mcp<2", "mcp-server-fetch"]},
        # Tavily: web search built for agents. Free tier, 1,000 searches/month.
        {
            "command": "npx",
            "args": ["-y", "tavily-mcp@latest"],
            "env": {"TAVILY_API_KEY": os.getenv("TAVILY_API_KEY")},
        },
        # Memory: a knowledge graph, same idea as Lab 3's server but backed by
        # libSQL instead of a JSON file. The upgrade matters here because four
        # researchers run concurrently, and concurrent writers to one JSON file
        # corrupt it. A SQL store handles that properly.
        {
            "command": "npx",
            "args": ["-y", "mcp-memory-libsql"],
            "env": {"LIBSQL_URL": f"file:{MEMORY_DIR / f'{name.lower()}.db'}"},
        },
    ]


def researcher_mcp_servers(name: str) -> list[MCPServerStdio]:
    """Build (but do not start) the researcher's three servers for `name`.

    The Tavily server is the only one carrying a tool filter. Filters are a
    per-server setting, not a per-agent one, which is why it is applied here at
    construction rather than wherever the agent is assembled.
    """
    params = researcher_mcp_server_params(name)
    return [
        MCPServerStdio(
            params[0], client_session_timeout_seconds=TIMEOUT_SECONDS
        ),
        MCPServerStdio(
            params[1], client_session_timeout_seconds=TIMEOUT_SECONDS, tool_filter=search_only
        ),
        MCPServerStdio(
            params[2], client_session_timeout_seconds=TIMEOUT_SECONDS
        ),
    ]
