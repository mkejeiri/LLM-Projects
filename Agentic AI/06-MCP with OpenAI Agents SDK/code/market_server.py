# market_server.py — the local fallback for Part 4 of Lab 3
#
# WHAT IS THIS FILE?
# A tiny MCP server, built the same way as accounts_server.py in Lab 2, that
# exposes exactly one tool: look up the price of a stock symbol. It exists so
# that Part 4 of Lab 3 works for people who have not signed up for a Massive
# (ex-Polygon.io) API key.
#
# WHY IT MATTERS BEYOND THE FALLBACK
# It is the cleanest possible illustration of the swap MCP makes possible. The
# agent in context_engineering.py is handed either this server or Massive's
# official one. The agent code is byte-for-byte identical in both cases: only
# the params dict changes. One server offers a single purpose-built tool, the
# other offers API-exploration tools over a commercial data feed, and the agent
# copes with either because both speak MCP.
#
# HOW TO RUN IT
# You do not run it yourself. context_engineering.py spawns it as a child
# process with `uv run market_server.py` and talks to it over stdin/stdout.
# To poke at it by hand: `uv run market_server.py` and send JSON-RPC on stdin.

from mcp.server.fastmcp import FastMCP
# FastMCP does the protocol work: tool registration, JSON-RPC framing, stdio
# transport. We only describe our tool.

from market import get_share_price
# Our own price lookup from Lab 2. It tries the Polygon.io API when a key is
# configured, serves a cached end-of-day price when it can, and otherwise
# returns a plausible random price — which is exactly the "simulated market"
# behaviour this fallback promises.

mcp = FastMCP("market_server")


@mcp.tool()
async def lookup_share_price(symbol: str) -> float:
    """This tool provides the current price of the given stock symbol.

    Args:
        symbol: the symbol of the stock
    """
    # The docstring above is not a comment for humans — it is the tool
    # description the LLM reads when deciding whether to call this, and the
    # `symbol: str` annotation becomes the parameter schema. Vague wording here
    # produces a confused agent, so write it for the model.
    return get_share_price(symbol)


if __name__ == "__main__":
    # transport='stdio' means: read requests from stdin, write replies to
    # stdout. Never print() anything else in a stdio server — stray output on
    # stdout corrupts the protocol stream. Diagnostics belong on stderr.
    mcp.run(transport="stdio")
