# accounts_server.py — An MCP Server that wraps our account trading system
#
# WHAT IS THIS FILE?
# This file creates a "server" that other programs can talk to.
# When another program (called a "client") connects to this server,
# it can ask: "what can you do?" and the server replies with a list of tools.
# Then the client can say "please run this tool for me" and the server does it.
#
# WHY DO WE NEED IT?
# AI agents (like ChatGPT) can't directly run Python functions.
# But if we wrap those functions in an MCP server, the agent can call them
# through a standard protocol. It's like giving the AI a menu of actions
# it can choose from.
#
# HOW DOES IT WORK?
# 1. This script is launched as a separate process (like opening a new terminal)
# 2. It listens on "stdin" (standard input) for requests
# 3. It writes responses to "stdout" (standard output)
# 4. The client and server talk back and forth through these text streams

from mcp.server.fastmcp import FastMCP
# FastMCP is a helper class from Anthropic (the company that made Claude).
# It handles all the complicated networking/protocol stuff for us.
# We just need to define our functions and decorate them.

from accounts import Account
# This imports our business logic — the Account class that can
# buy shares, sell shares, check balances, etc.

# Create the server. The name "accounts_server" is just a label
# so clients know what they're connected to.
mcp = FastMCP("accounts_server")


# ═══════════════════════════════════════════════════════════════════════════════
# TOOLS — Actions the AI agent can perform
# ═══════════════════════════════════════════════════════════════════════════════
#
# Each function below decorated with @mcp.tool() becomes a "tool" that an
# AI agent can decide to use. The decorator is like putting a label on the
# function saying "hey AI, you can call this!"
#
# The docstring (the text in triple quotes) is SUPER important — it's what
# the AI reads to understand WHAT the tool does and WHEN to use it.
# Better descriptions = smarter tool usage by the AI.


@mcp.tool()
async def get_balance(name: str) -> float:
    """Get the cash balance of the given account name.

    Args:
        name: The name of the account holder
    """
    # "async" means this function can run without blocking other operations.
    # MCP requires all tools to be async.
    #
    # Account.get(name) loads the account from the database.
    # .balance gets just the cash amount.
    return Account.get(name).balance


@mcp.tool()
async def get_holdings(name: str) -> dict[str, int]:
    """Get the holdings of the given account name.

    Args:
        name: The name of the account holder
    """
    # Returns something like: {"AMZN": 6, "AAPL": 10}
    # meaning: 6 shares of Amazon, 10 shares of Apple
    return Account.get(name).holdings


@mcp.tool()
async def buy_shares(name: str, symbol: str, quantity: int, rationale: str) -> float:
    """Buy shares of a stock.

    Args:
        name: The name of the account holder
        symbol: The symbol of the stock
        quantity: The quantity of shares to buy
        rationale: The rationale for the purchase and fit with the account's strategy
    """
    # The "rationale" parameter is clever — it forces the AI to EXPLAIN
    # why it's making this trade. This creates an audit trail and makes
    # the AI think more carefully before trading.
    return Account.get(name).buy_shares(symbol, quantity, rationale)


@mcp.tool()
async def sell_shares(name: str, symbol: str, quantity: int, rationale: str) -> float:
    """Sell shares of a stock.

    Args:
        name: The name of the account holder
        symbol: The symbol of the stock
        quantity: The quantity of shares to sell
        rationale: The rationale for the sale and fit with the account's strategy
    """
    return Account.get(name).sell_shares(symbol, quantity, rationale)


@mcp.tool()
async def change_strategy(name: str, strategy: str) -> str:
    """At your discretion, if you choose to, call this to change your investment strategy for the future.

    Args:
        name: The name of the account holder
        strategy: The new strategy for the account
    """
    # Notice the docstring says "at your discretion" — this gives the AI
    # permission to call this tool when IT decides to, not just when asked.
    return Account.get(name).change_strategy(strategy)


# ═══════════════════════════════════════════════════════════════════════════════
# RESOURCES — Read-only data the AI can look at
# ═══════════════════════════════════════════════════════════════════════════════
#
# Resources are different from tools:
# - Tools = ACTIONS (do something, change something)
# - Resources = DATA (read something, look up information)
#
# Think of it like a menu at a restaurant:
# - Tools are like "place an order" (something happens)
# - Resources are like "read the specials board" (just information)
#
# Resources use a URL-like address (called a URI).
# The {name} part is a variable — it gets replaced with the actual account name.


@mcp.resource("accounts://accounts_server/{name}")
async def read_account_resource(name: str) -> str:
    """
    Returns a full report of the account as a JSON string.
    
    A client would access this by asking for:
    "accounts://accounts_server/mo" (to get Mo's account)
    """
    account = Account.get(name.lower())
    # .lower() makes the name lowercase so "Mo", "MO", and "mo" all work
    return account.report()


@mcp.resource("accounts://strategy/{name}")
async def read_strategy_resource(name: str) -> str:
    """
    Returns just the investment strategy text for an account.
    
    A client would access this by asking for:
    "accounts://strategy/mo" (to get Mo's strategy)
    """
    account = Account.get(name.lower())
    return account.get_strategy()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT — What happens when you run this file
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # __name__ == "__main__" means: "only do this if this file is run directly"
    # (not when it's imported by another file)
    #
    # mcp.run(transport='stdio') starts the server and tells it to communicate
    # through standard input/output (stdin/stdout).
    # This is the most common transport — the client spawns this as a child
    # process and talks to it through text streams.
    #
    # After this line, the server sits and waits for messages from a client.
    # It will keep running until the client disconnects.
    mcp.run(transport='stdio')
