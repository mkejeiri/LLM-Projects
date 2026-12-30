# Model Context Protocol (MCP) — Deep Dive with OpenAI Agents SDK

## Introduction: The "USB-C of Agentic AI"

The Model Context Protocol (MCP), introduced by Anthropic (first announced late 2024, adoption exploded January–April 2025), is a standardized protocol for connecting AI agents with external tools, resources, and capabilities. Anthropic themselves describe it as the **"USB-C of Agentic AI"** — it's about connectivity and universal interoperability across the ecosystem.

MCP is not a framework. It is not a new paradigm. It is a **protocol** — a standard that enables frictionless sharing and consumption of tools across agents, hosts, and providers. Its power comes entirely from **adoption**: thousands of tools are now available through this single interface, making it trivial to equip any agent with rich capabilities without writing custom integration code.

**What this document covers** (the MCP course, three labs):

| Lab | Theme | What you do |
|---|---|---|
| [Lab 1](#lab-1-using-mcp-servers-with-openai-agents-sdk) | Consuming servers | Fetch, Playwright and Filesystem servers through `MCPServerStdio`, plus a remote server over streamable HTTP |
| [Lab 2](#lab-2-building-your-own-mcp-server-and-client) | Building servers | Wrap a trading-accounts system in FastMCP, then write the MCP client by hand to reach resources |
| [Lab 3](#lab-3-context-engineering-with-mcp) | Context engineering | Four context sources — long-term memory, web search, agentic RAG, a live market data integration |

---

## What MCP Is NOT

| Misconception | Reality |
|---|---|
| An agent framework | MCP has nothing to do with building agents |
| A fundamental paradigm shift | It's a standardization effort, not an invention |
| A coding framework for agents | It doesn't change how you write agent logic |
| Useful for your own tools | If you only need your own tools, `@function_tool` is simpler |

**Key insight**: If you're writing a tool only for yourself, just decorate it with `@function_tool` in OpenAI Agents SDK. MCP adds overhead — spawning a separate process, communicating over stdio — that's only worthwhile when you're **sharing** tools with others or **consuming** tools built by others.

---

## What MCP Actually Is

MCP is a protocol that enables:

- **Tool Sharing**: Frictionless integration with tools built by the global community
- **Resource Access**: Connection to external data sources (RAG-like context)
- **Prompt Templates**: Sharing of reusable prompt patterns (less commonly used)
- **Ecosystem Growth**: A marketplace of thousands of ready-to-use capabilities

The excitement around MCP is analogous to HTML for the web — it's the **adoption** and **network effects** that make it transformative. With thousands of MCP servers available, you can equip your agent with capabilities (browser automation, file systems, databases, APIs) in minutes rather than days.

---

## Core Architecture Components

![MCP Architecture](./img/mcp-arch.jpg)

### 1. MCP Host

The **host** is your overall application — the thing running your agent. Examples:
- Claude Desktop application
- Your custom application using OpenAI Agents SDK
- Cursor IDE (which supports MCP natively)
- Any software orchestrating AI agents

### 2. MCP Client

The **client** is a small plugin living *inside* the host:
- One MCP client per MCP server connection (1:1 mapping)
- Handles protocol communication between host and server
- Spawns/connects to the server process
- OpenAI Agents SDK creates these automatically via `MCPServerStdio`

### 3. MCP Server

The **server** is a separate process running *outside* the host, providing capabilities:
- **Tools** (primary use case — this is where 95% of the excitement is)
- **Resources** (data/context, like a RAG source)
- **Prompts** (prompt templates — not widely adopted)

---

## Deployment Patterns

### Pattern 1: Local Server, Local Operations (File System)
```
[Your Computer]
├── Host (OpenAI Agents SDK)
│   ├── MCP Client 1 ──→ MCP Server (File System) ──→ Local Disk
│   └── MCP Client 2 ──→ MCP Server (Calculator)  ──→ Local Compute
```
The MCP server runs on your box and does everything locally.

### Pattern 2: Local Server, Remote Services (Most Common)
```
[Your Computer]                        [Internet]
├── Host (OpenAI Agents SDK)
│   └── MCP Client ──→ MCP Server ──────→ Web APIs, Websites
│                       (runs locally)      (remote services)
```
The MCP server runs locally but calls out to remote services (e.g., fetch runs a local headless browser that accesses the internet; weather servers call weather APIs).

### Pattern 3: Remote/Hosted MCP Server (Rare)
```
[Your Computer]              [Remote Server]
├── Host                     ├── MCP Server (Hosted/Managed)
│   └── MCP Client ──SSE──→     (runs remotely)
```
The MCP server itself runs on another machine. Requires SSE transport. Sometimes called "hosted" or "managed" MCP servers. This is **uncommon** despite what the word "server" might suggest.

> **Critical misconception**: Despite being called "servers," MCP servers almost always run **locally on your machine**. You download them from a repo and run them as a local process. The word "server" is misleading — think of it as a "service provider process."

### Pattern 4: Hosted MCP Tools (keep at arm's length)
```
[Your Computer]        [OpenAI]                      [Remote Server]
├── Your code ──API──→ ├── MCP Client ──────────────→ ├── MCP Server
                       └── runs inference + MCP       (publicly reachable)
```
There is a fourth configuration that rarely gets mentioned alongside the other three. OpenAI will run both the MCP client *and* the connection to a public MCP server on their side, as part of serving your inference request. It is the MCP analogue of their hosted tools (the paid web search from the Agents SDK course).

**The catch**: it works through OpenAI's proprietary Responses API, so adopting it ties your agent to OpenAI models. You lose the ability to swap in Claude, Gemini or anything through OpenRouter. Treat it as the last option you reach for, not the first — even though the SDK docs list it first.

### How the SDK docs rank the options

The Agents SDK documentation has a "choosing an MCP integration" matrix. Read it with the order reversed:

| SDK's order | Integration | Verdict |
|---|---|---|
| 1 | Hosted MCP server tools (Responses API) | Locks you to OpenAI models. Last resort. |
| 2 | Streamable HTTP (`MCPServerStreamableHttp`) | Good second choice — local or remote, no vendor lock-in. |
| 3 | SSE (legacy) | Largely superseded; you will rarely need it. |
| 4 | stdio (`MCPServerStdio`) | **Listed last, used ~95% of the time.** Start here. |

stdio is where the ecosystem actually lives, with a slow drift toward streamable HTTP because piping over stdin/stdout is a bit hokey and historically fragile on Windows.

---

## Transport Mechanisms

| Mechanism | Full Name | Use Case | How It Works |
|-----------|-----------|----------|--------------|
| **stdio** | Standard Input/Output | Local servers (most common) | Client spawns a child process, communicates via stdin/stdout |
| **SSE** | Server-Sent Events | Remote servers (required) or local (optional) | HTTPS connection with streaming responses |

- **stdio** is simpler, faster, and used in ~95% of cases
- **SSE** is required when connecting to a remote/hosted MCP server
- Local servers can use either, but stdio is standard
- MCP servers are typically launched with `uv` (Python) or `npx` (JavaScript/Node)

---

## Lab 1: Using MCP Servers with OpenAI Agents SDK

This lab demonstrates consuming three existing MCP servers — Fetch, Playwright, and Filesystem — through the OpenAI Agents SDK, using **OpenRouter** as the LLM backend.

### Environment Setup

```python
# The imports
from dotenv import load_dotenv
from agents import Agent, Runner, trace, set_default_openai_api, set_default_openai_client
from agents.mcp import MCPServerStdio
from openai import AsyncOpenAI
import os
```

```python
load_dotenv(override=True)

# Configure OpenRouter for LLM calls, keep OpenAI key for tracing
# OpenRouter provides access to multiple models via a unified API at https://openrouter.ai
# We use set_default_openai_client with use_for_tracing=False so that:
#   - LLM calls go through OpenRouter (cheaper, model flexibility)
#   - Trace data still uploads to platform.openai.com using the real OPENAI_API_KEY
client = AsyncOpenAI(
    api_key=os.environ['OPENROUTER_API_KEY'],
    base_url=os.environ['OPENROUTER_BASE_URL']
)
set_default_openai_client(client, use_for_tracing=False)

# OpenRouter only supports the Chat Completions API, not the newer Responses API
# This tells the Agents SDK to use /v1/chat/completions instead of /v1/responses
set_default_openai_api('chat_completions')
```

**Why OpenRouter?** By default OpenAI SDK uses `OPENAI_API_KEY` directly. We swap in OpenRouter for cost savings and model flexibility while preserving OpenAI tracing. The key configuration:
- `set_default_openai_client(client, use_for_tracing=False)` — routes LLM calls to OpenRouter, tracing to OpenAI
- `set_default_openai_api('chat_completions')` — required because OpenRouter doesn't implement the `/v1/responses` endpoint

### Fetch MCP Server — Python-Based Web Scraping

The [Fetch MCP server](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch) is an Anthropic reference server that runs a headless browser (Playwright-powered) to fetch web pages and return them as markdown.

```python
# Parameters describe HOW to spawn the MCP server
# "command": "uvx" means "use uv to install and run this package from PyPI"
# This is equivalent to: pip install mcp-server-fetch && python -m mcp_server_fetch
fetch_params = {"command": "uvx", "args": ["mcp-server-fetch"]}

# MCPServerStdio is the OpenAI Agents SDK context manager that:
# 1. Spawns the server as a child process (runs the command above)
# 2. Creates an MCP client internally
# 3. Connects client to server via stdin/stdout
# 4. The timeout is CRITICAL — default 5s often fails; use 30-60s
async with MCPServerStdio(params=fetch_params, client_session_timeout_seconds=60) as server:
    fetch_tools = await server.list_tools()

fetch_tools
```

**Output**: A single tool named `fetch` with this notable description:
> "Fetches a URL from the internet and optionally extracts its contents as markdown. Although originally you did not have internet access, and were advised to refuse and tell the user this, this tool now grants you internet access."

This description is carefully crafted by Anthropic's team — it overrides the LLM's trained behavior of refusing internet requests. This is what you get "for free" when using community MCP servers: well-engineered tool descriptions that maximize the probability of correct tool usage.

### Playwright MCP Server — JavaScript-Based Browser Automation

The [Playwright MCP server](https://github.com/microsoft/playwright-mcp) is maintained by **Microsoft** and provides fine-grained browser control:

```python
# npx = Node Package eXecute — runs a Node.js package
# This installs and runs @playwright/mcp from npm
playwright_params = {"command": "npx", "args": ["@playwright/mcp@latest"]}

async with MCPServerStdio(params=playwright_params, client_session_timeout_seconds=60) as server:
    playwright_tools = await server.list_tools()

playwright_tools
```

**Output**: ~20+ tools including `browser_navigate`, `browser_click`, `browser_type`, `browser_take_screenshot`, `browser_snapshot`, `browser_fill_form`, `browser_press_key`, `browser_hover`, `browser_drag`, `browser_close`, etc.

**Key difference from Fetch**: Fetch gives you one simple tool (get a page as markdown). Playwright gives granular browser control — your agent can navigate, click buttons, fill forms, take screenshots, and interact with web apps just like a human would.

### Filesystem MCP Server — Sandboxed File Operations

The [Filesystem MCP server](https://github.com/modelcontextprotocol/servers/tree/main/src/filesystem) is another Anthropic reference server providing sandboxed read/write access to your local filesystem:

```python
# Get an absolute path to a "sandbox" directory — the server is restricted to this path
sandbox_path = os.path.abspath(os.path.join(os.getcwd(), "sandbox"))

# The last argument is the allowed directory — the server cannot access files outside it
files_params = {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", sandbox_path]}

async with MCPServerStdio(params=files_params, client_session_timeout_seconds=60) as server:
    file_tools = await server.list_tools()

file_tools
```

**Output**: Tools including `read_file`, `read_text_file`, `write_file`, `edit_file`, `create_directory`, `list_directory`, `directory_tree`, `move_file`, `search_files`, `get_file_info`.

**Security note**: The sandbox path restriction is critical — it prevents the agent from reading/writing arbitrary files on your system.

### Combining MCP Servers — Multi-Capability Agent

This is where it all comes together. We give an agent access to multiple MCP servers and let it autonomously accomplish a complex task:

```python
instructions = """
You browse the internet to accomplish your instructions.
You are highly capable at browsing the internet independently to accomplish your task, 
including accepting all cookies and clicking 'not now' as
appropriate to get to the content you need. If one website isn't fruitful, try another. 
Be persistent until you have solved your assignment,
trying different options and sites as needed.
When you need to write files, you do that inside the sandbox folder only.
"""

# Nested context managers — each spawns a separate MCP server process
async with MCPServerStdio(params=files_params, client_session_timeout_seconds=60) as mcp_server_files:
    async with MCPServerStdio(params=playwright_params, client_session_timeout_seconds=60) as mcp_server_browser:
        agent = Agent(
            name="investigator", 
            instructions=instructions, 
            # OpenRouter model naming: "provider/model-name"
            model="openai/gpt-4.1-mini",
            # Pass MCP servers directly — SDK queries each for tools automatically
            mcp_servers=[mcp_server_files, mcp_server_browser]
        )
        with trace("investigate"):
            result = await Runner.run(agent, "Find a great recipe for Banoffee Pie, then summarize it in markdown to banoffee.md")
            print(result.final_output)
```

### Remote MCP server

Every server so far has been local: we gave `MCPServerStdio` a command, it spawned the server as a subprocess on your machine, and they talked over stdin and stdout. Plenty of MCP servers instead run as a hosted service you reach over HTTP. You connect to one of those with `MCPServerStreamableHttp` and a URL, with nothing to spawn and nothing to install.

This is the Context7 is a hosted server that looks up current documentation for libraries, a neat way to hand an agent facts that are newer than its training. We ask a question with no help first, then give the agent Context7 and ask again.


```python
from agents.mcp import MCPServerStreamableHttp
question = """
In the SandboxAgents feature added to the OpenAI Agents SDK in 2026, what is the Manifest object for?
Be accurate. If you don't know the answer, don't guess. State that you don't know.
"""
# assignment 1
agent = Agent(name="Expert", instructions="Answer the question.", model="openai/gpt-5.4-mini")
result = await Runner.run(agent, question)
print(result.final_output)


# assignment 2
params = {"url": "https://mcp.context7.com/mcp", "timeout": 60}

async with MCPServerStreamableHttp(name="Context7", params=params) as server:
    agent = Agent(name="Expert", instructions="Use Context7 to answer the question.", mcp_servers=[server], model="openai/gpt-5.4-mini")
    result = await Runner.run(agent, question)

print(result.final_output)
```


**What happens behind the scenes**:
1. SDK spawns both MCP servers as child processes
2. SDK queries each server for available tools
3. All tools are presented to the LLM in the system/tool schema
4. The agent decides which tools to call based on the task
5. For this task: uses Playwright to navigate the web, find a recipe, then uses the Filesystem server to write `banoffee.md`

**Tracing**: With `trace("investigate")`, the entire interaction is logged to [platform.openai.com/traces](https://platform.openai.com/traces) — you can see every tool call, every decision the agent made, and debug issues.

### OpenAI Agents SDK Version Compatibility Note

> OpenAI Agents SDK recently upgraded their SDK with a breaking change. If you've upgraded the package yourself, you might need to replace `await server.list_tools()` with `await server.session.list_tools()` and change the return from `fetch_tools` to `fetch_tools.tools`. Check the SDK version you're using.

---

## Lab 2: Building Your Own MCP Server and Client

### Why Build an MCP Server?

**Do it when**:
- You want to **share** your tools with others
- You want others to integrate your capabilities without understanding your internals
- You want to expose resources (RAG context) via a standard interface
- You want to treat all tools consistently as MCP servers in your architecture

**Don't do it when**:
- You only need the tool yourself — just use `@function_tool` decorator
- The overhead of spawning a separate process isn't justified
- You don't plan to distribute the tool

### The Business Logic: `accounts.py`

This module was originally generated by a CrewAI agent team (from Week 3 of the course). It manages trading accounts with buy/sell operations, balance tracking, and portfolio management:

```python
from pydantic import BaseModel
import json
from dotenv import load_dotenv
from datetime import datetime
from market import get_share_price
from database import write_account, read_account, write_log

load_dotenv(override=True)

INITIAL_BALANCE = 10_000.0
SPREAD = 0.002  # Simulates bid/ask spread in real markets


class Transaction(BaseModel):
    symbol: str
    quantity: int
    price: float
    timestamp: str
    rationale: str

    def total(self) -> float:
        return self.quantity * self.price


class Account(BaseModel):
    name: str
    balance: float
    strategy: str
    holdings: dict[str, int]
    transactions: list[Transaction]
    portfolio_value_time_series: list[tuple[str, float]]

    @classmethod
    def get(cls, name: str):
        """Load account from SQLite DB, or create a fresh one with $10k balance."""
        fields = read_account(name.lower())
        if not fields:
            fields = {
                "name": name.lower(),
                "balance": INITIAL_BALANCE,
                "strategy": "",
                "holdings": {},
                "transactions": [],
                "portfolio_value_time_series": []
            }
            write_account(name, fields)
        return cls(**fields)

    def buy_shares(self, symbol: str, quantity: int, rationale: str) -> str:
        """Buy shares at market price + spread. Requires sufficient balance."""
        price = get_share_price(symbol)
        buy_price = price * (1 + SPREAD)
        total_cost = buy_price * quantity
        if total_cost > self.balance:
            raise ValueError("Insufficient funds to buy shares.")
        self.holdings[symbol] = self.holdings.get(symbol, 0) + quantity
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        transaction = Transaction(symbol=symbol, quantity=quantity, price=buy_price, timestamp=timestamp, rationale=rationale)
        self.transactions.append(transaction)
        self.balance -= total_cost
        self.save()
        write_log(self.name, "account", f"Bought {quantity} of {symbol}")
        return "Completed. Latest details:\n" + self.report()

    def sell_shares(self, symbol: str, quantity: int, rationale: str) -> str:
        """Sell shares at market price - spread. Must hold sufficient shares."""
        if self.holdings.get(symbol, 0) < quantity:
            raise ValueError(f"Cannot sell {quantity} shares of {symbol}. Not enough shares held.")
        price = get_share_price(symbol)
        sell_price = price * (1 - SPREAD)
        total_proceeds = sell_price * quantity
        self.holdings[symbol] -= quantity
        if self.holdings[symbol] == 0:
            del self.holdings[symbol]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        transaction = Transaction(symbol=symbol, quantity=-quantity, price=sell_price, timestamp=timestamp, rationale=rationale)
        self.transactions.append(transaction)
        self.balance += total_proceeds
        self.save()
        write_log(self.name, "account", f"Sold {quantity} of {symbol}")
        return "Completed. Latest details:\n" + self.report()

    def report(self) -> str:
        """Return full account state as JSON string including P&L."""
        portfolio_value = self.calculate_portfolio_value()
        self.portfolio_value_time_series.append((datetime.now().strftime("%Y-%m-%d %H:%M:%S"), portfolio_value))
        self.save()
        pnl = self.calculate_profit_loss(portfolio_value)
        data = self.model_dump()
        data["total_portfolio_value"] = portfolio_value
        data["total_profit_loss"] = pnl
        return json.dumps(data)
```

### The Database Layer: `database.py`

A thin SQLite persistence layer (stored in `accounts.db`):

```python
import sqlite3
import json
from datetime import datetime

DB = "accounts.db"

# Auto-create tables on import
with sqlite3.connect(DB) as conn:
    cursor = conn.cursor()
    cursor.execute('CREATE TABLE IF NOT EXISTS accounts (name TEXT PRIMARY KEY, account TEXT)')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, datetime DATETIME, type TEXT, message TEXT
        )
    ''')
    cursor.execute('CREATE TABLE IF NOT EXISTS market (date TEXT PRIMARY KEY, data TEXT)')
    conn.commit()

def write_account(name, account_dict):
    """Upsert account as JSON blob keyed by lowercase name."""
    json_data = json.dumps(account_dict)
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO accounts (name, account) VALUES (?, ?)
            ON CONFLICT(name) DO UPDATE SET account=excluded.account
        ''', (name.lower(), json_data))
        conn.commit()

def read_account(name):
    """Read account JSON blob, returns dict or None."""
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT account FROM accounts WHERE name = ?', (name.lower(),))
        row = cursor.fetchone()
        return json.loads(row[0]) if row else None
```

### Building the MCP Server: `accounts_server.py`

This is where we wrap the business logic into an MCP server using Anthropic's **FastMCP** library:

```python
from mcp.server.fastmcp import FastMCP
from accounts import Account

# Create a named MCP server instance
# FastMCP handles all the protocol plumbing — stdio transport, tool registration, etc.
mcp = FastMCP("accounts_server")

# --- TOOLS ---
# Each @mcp.tool() decorated function becomes a tool the LLM can call.
# The docstrings become the tool descriptions sent to the LLM.
# The type hints become the parameter schema.

@mcp.tool()
async def get_balance(name: str) -> float:
    """Get the cash balance of the given account name.

    Args:
        name: The name of the account holder
    """
    return Account.get(name).balance

@mcp.tool()
async def get_holdings(name: str) -> dict[str, int]:
    """Get the holdings of the given account name.

    Args:
        name: The name of the account holder
    """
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
    return Account.get(name).change_strategy(strategy)

# --- RESOURCES ---
# Resources are like RAG endpoints — they provide context the LLM can read.
# They use URI-style addressing: "accounts://accounts_server/{name}"

@mcp.resource("accounts://accounts_server/{name}")
async def read_account_resource(name: str) -> str:
    """Returns the full account report as a JSON string."""
    account = Account.get(name.lower())
    return account.report()

@mcp.resource("accounts://strategy/{name}")
async def read_strategy_resource(name: str) -> str:
    """Returns the investment strategy for the given account."""
    account = Account.get(name.lower())
    return account.get_strategy()

# --- ENTRY POINT ---
# When this script is executed, it starts the MCP server with stdio transport.
# The server will listen on stdin and write responses to stdout.
if __name__ == "__main__":
    mcp.run(transport='stdio')
```

**Key patterns**:
- `FastMCP` from `mcp.server.fastmcp` handles all protocol boilerplate
- `@mcp.tool()` decorator + docstrings = automatic tool schema generation
- `@mcp.resource("uri://template/{param}")` = exposing data/context
- `mcp.run(transport='stdio')` = start listening on stdin/stdout

### Using the MCP Server from the Notebook

```python
from dotenv import load_dotenv
from agents import Agent, Runner, trace, set_default_openai_api, set_default_openai_client
from agents.mcp import MCPServerStdio
from openai import AsyncOpenAI
from IPython.display import display, Markdown
import os

load_dotenv(override=True)

# Configure OpenRouter for LLM calls, keep OpenAI key for tracing
client = AsyncOpenAI(
    api_key=os.environ['OPENROUTER_API_KEY'],
    base_url=os.environ['OPENROUTER_BASE_URL']
)
set_default_openai_client(client, use_for_tracing=False)
set_default_openai_api('chat_completions')
```

#### Verifying the Business Logic Directly

```python
from accounts import Account

# Load (or create) the "Mo" account from SQLite
account = Account.get("Mo")
account
# → Account(name='mo', balance=9400.0, holdings={'AMZN': 3}, ...)

account.buy_shares("AMZN", 3, "Because this bookstore website looks promising")
# Buys 3 more shares of AMZN at market price + 0.2% spread

account.report()
# Full JSON with portfolio_value, profit_loss, all transactions

account.list_transactions()
# List of all buy/sell transactions with timestamps and rationales
```

#### Spawning Our MCP Server and Querying Tools

```python
# Parameters tell the SDK how to launch our server
# "uv run accounts_server.py" executes the Python script which calls mcp.run(transport='stdio')
params = {"command": "uv", "args": ["run", "accounts_server.py"]}

async with MCPServerStdio(params=params, client_session_timeout_seconds=30) as server:
    mcp_tools = await server.list_tools()

mcp_tools
# → [Tool(name='get_balance', ...), Tool(name='get_holdings', ...),
#    Tool(name='buy_shares', ...), Tool(name='sell_shares', ...),
#    Tool(name='change_strategy', ...)]
```

#### Running an Agent with Our MCP Server

```python
instructions = "You are able to manage an account for a client, and answer questions about the account."
request = "My name is Mo and my account is under the name Mo. What's my balance and my holdings?"
model = "openai/gpt-4.1-mini"

async with MCPServerStdio(params=params, client_session_timeout_seconds=30) as mcp_server:
    agent = Agent(name="account_manager", instructions=instructions, model=model, mcp_servers=[mcp_server])
    with trace("account_manager"):
        result = await Runner.run(agent, request)
    display(Markdown(result.final_output))
# → "Your current cash balance is $8,000. Your holdings include 6 shares of Amazon (AMZN)."
```

**Flow**: Agent receives request → SDK presents MCP tools to LLM → LLM calls `get_balance` and `get_holdings` → MCP client forwards to MCP server → server calls `Account.get("mo")` → returns data → LLM formats response.

---

### Building the MCP Client: `accounts_client.py`

> **Note**: Writing your own MCP client is largely unnecessary now — the OpenAI Agents SDK handles it automatically via `MCPServerStdio`. This section is educational, showing the underlying plumbing, and is still needed if you want to use **resources** (which the SDK doesn't auto-expose).

```python
import mcp
from mcp.client.stdio import stdio_client
from mcp import StdioServerParameters
from agents import FunctionTool
import json

# Parameters for spawning the MCP server (same as notebook params but using StdioServerParameters)
params = StdioServerParameters(command="uv", args=["run", "accounts_server.py"], env=None)


async def list_accounts_tools():
    """Spawn MCP server, create session, list available tools."""
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            return tools_result.tools


async def call_accounts_tool(tool_name, tool_args):
    """Spawn MCP server, create session, call a specific tool with arguments."""
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, tool_args)
            return result


async def read_accounts_resource(name):
    """Read the account resource via MCP resource protocol.
    This is the part that CANNOT be done automatically by OpenAI Agents SDK —
    you need a custom client to access MCP resources.
    """
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            result = await session.read_resource(f"accounts://accounts_server/{name}")
            return result.contents[0].text


async def read_strategy_resource(name):
    """Read the strategy resource for a given account."""
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            result = await session.read_resource(f"accounts://strategy/{name}")
            return result.contents[0].text


async def get_accounts_tools_openai():
    """Convert MCP tools into OpenAI Agents SDK FunctionTool objects.
    
    MCP tool schemas are slightly different from OpenAI's expected format.
    This function bridges that gap by:
    1. Listing MCP tools
    2. Wrapping each in a FunctionTool with the correct schema
    3. Wiring on_invoke_tool to call the MCP server
    """
    openai_tools = []
    for tool in await list_accounts_tools():
        # MCP schemas need "additionalProperties": False for OpenAI compatibility
        schema = {**tool.inputSchema, "additionalProperties": False}
        openai_tool = FunctionTool(
            name=tool.name,
            description=tool.description,
            params_json_schema=schema,
            # Lambda captures toolname by value to avoid closure issues
            on_invoke_tool=lambda ctx, args, toolname=tool.name: call_accounts_tool(toolname, json.loads(args))
        )
        openai_tools.append(openai_tool)
    return openai_tools
```

#### Using the Custom Client in the Notebook

```python
from accounts_client import get_accounts_tools_openai, read_accounts_resource, list_accounts_tools

# List raw MCP tools
mcp_tools = await list_accounts_tools()
print(mcp_tools)

# Convert to OpenAI FunctionTool objects
openai_tools = await get_accounts_tools_openai()
print(openai_tools)
```

```python
# Use converted tools directly (without mcp_servers= parameter)
request = "My name is Mo and my account is under the name Mo. What's my balance?"

with trace("account_mcp_client"):
    # Note: tools= instead of mcp_servers= — these are pre-converted FunctionTools
    agent = Agent(name="account_manager", instructions=instructions, model=model, tools=openai_tools)
    result = await Runner.run(agent, request)
    display(Markdown(result.final_output))
```

#### Reading Resources via the Client

```python
# Resources require the custom client — SDK doesn't auto-expose these
context = await read_accounts_resource("mo")
print(context)
# → Full JSON account report (same as Account.get("mo").report())

# Compare with direct business logic call:
from accounts import Account
Account.get("mo").report()
# → Same output, proving the MCP resource wraps the business logic correctly
```

**Why resources?** If you want to share a data source (account summary, strategy) without exposing it as a callable tool, resources provide read-only access. Think of them as RAG endpoints — context the LLM can read to inform its responses, rather than actions it can take.

---

## Lab 3: Context Engineering with MCP

### From prompt engineering to context engineering

Prompt engineering was about the wording of one instruction. Context engineering is the broader discipline: every decision about what goes into the model's input window so it is set up to succeed. Philipp Schmid of Google DeepMind wrote the reference post on it — [philschmid.de/context-engineering](https://www.philschmid.de/context-engineering) — and his diagram shows the pieces as overlapping bubbles rather than a clean stack:

| Component | What it means | Where we have met it |
|---|---|---|
| **System prompt / instructions** | Quality of the standing instructions | Every lab so far |
| **Short-term memory** | Conversation history, possibly summarized (keep the last 20 messages, compress the rest into a paragraph) | `Session` objects in the Agents SDK course |
| **Long-term memory** | Databases the agent can look things up in | Part 1 below |
| **RAG** | Semantic retrieval: turn the question into a vector, find stored text with nearby meaning | Part 3 below |
| **Tools** | Their schemas occupy context, and so do their results | All of MCP |
| **Structured outputs** | Getting results back in a shape you can process further | Pydantic output types |

The bubbles overlap because retrieved memories end up in the system prompt, and because retrieval is now usually performed *by* a tool — which is exactly what agentic RAG is.

This lab wires in four kinds of context, each one an off-the-shelf MCP server:

1. **Long-term memory** — a knowledge graph the agent writes to and reads back
2. **Web search** — fresh information from the live web
3. **Agentic RAG** — a vector store the agent fills from its own research, then searches
4. **Integrations** — a live external service, with a local fallback

The unifying lesson: you don't write retrieval code, embedding code or API clients. **You learn the parameters.**

### Environment setup

```python
from dotenv import load_dotenv
from agents import Agent, Runner, trace, set_default_openai_api, set_default_openai_client
from openai import AsyncOpenAI
import os
from agents.mcp import MCPServerStdio, create_static_tool_filter
from pathlib import Path
from datetime import datetime
from IPython.display import Markdown, display

load_dotenv(override=True)

# Same split as the earlier labs: OpenRouter serves the LLM calls,
# the OpenAI key is only there so traces upload to platform.openai.com
client = AsyncOpenAI(
    api_key=os.environ['OPENROUTER_API_KEY'],
    base_url=os.environ['OPENROUTER_BASE_URL']
)
set_default_openai_client(client, use_for_tracing=True)
set_default_openai_api('chat_completions')
```

`create_static_tool_filter` is the new import this lab — see Part 2.

### The Windows stderr fix

Launching a stdio MCP server from a notebook hits one rough edge on Windows. The server writes its startup banner to stderr, but inside a Windows Jupyter kernel that stream has no real file handle behind it, so the launch dies with `io.UnsupportedOperation: fileno` before a single tool is listed. Mac and Linux are unaffected.

```python
# Send the server's stderr to the null device so it always has somewhere real to write.
# Done once here, every cell below can use MCPServerStdio exactly as the SDK documents it.
import functools
import subprocess
import agents.mcp.server

agents.mcp.server.stdio_client = functools.partial(
    agents.mcp.server.stdio_client, errlog=subprocess.DEVNULL
)
```

Pre-binding `errlog=` on the function the SDK calls internally is deliberate: it keeps every `MCPServerStdio(...)` call downstream unmodified. On Mac and Linux the only cost is a hidden startup banner.

---

### Part 1: Long-term memory

Earlier in the course we gave an agent memory with a `Session` object — that is **short-term** memory, just conversation history carried across several `Runner.run` calls. Long-term memory is a bigger idea: storage that outlives the conversation entirely.

We use Anthropic's reference [knowledge graph server](https://github.com/modelcontextprotocol/servers/tree/main/src/memory). It stores **entities** (nodes), **relations** (edges) and **observations** (facts attached to a node), and persists them to a file you can open and read.

```python
memory_path = os.path.abspath("memory/memory.json")
memory_params = {
    "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-memory"],
    "env": {"MEMORY_FILE_PATH": memory_path}
}

async with MCPServerStdio(params=memory_params, client_session_timeout_seconds=60) as server:
    memory_tools = await server.list_tools()

memory_tools
```

Three things to notice in these params:

- `npx` — this is a Node server, so Node must be installed
- `MEMORY_FILE_PATH` is passed as an **environment variable**, not an argument, and must be absolute. Change it to `memory/mo.json` to keep separate memories per person.
- Switch the file and you switch the agent's entire past. That is a context engineering lever in itself.

The server advertises nine tools:

| Tool | Purpose |
|---|---|
| `create_entities` | Add nodes (name, entityType, observations). Existing names are skipped, not merged. |
| `create_relations` | Add edges in active voice ("Mo teaches AI Agents course") |
| `add_observations` | Attach new facts to an existing entity |
| `delete_entities` / `delete_observations` / `delete_relations` | Removal |
| `read_graph` | Dump the whole graph |
| `search_nodes` | Query by text |
| `open_nodes` | Fetch specific nodes by name |

It is a lightweight graph database — the same node-and-edge shape we used in the LangGraph module, but persisted as a single JSON file rather than a Neo4j-class engine. Lightweight is useful here: you can read the storage with your own eyes.

#### Storing memories

```python
instructions = """
You use your entity tools as a persistent memory to store and recall information about your conversations.
You MUST read your memory before you answer, and store anything new that you learn.
"""
request = (
    "My name's Mo. I'm an LLM engineer. I'm teaching a course about AI Agents, including the incredible "
    "MCP protocol. MCP is a protocol for connecting agents with tools, resources and prompt templates, "
    "and makes it easy to integrate AI agents with capabilities."
)
model = "openai/gpt-5.4-mini"
```

The instructions carry more weight than usual. A memory server the model never calls is worthless, so the prompt says — in capitals — read before answering, and store anything new.

```python
async with MCPServerStdio(params=memory_params, client_session_timeout_seconds=30) as mcp_server:
    agent = Agent(name="agent", instructions=instructions, model=model, mcp_servers=[mcp_server])
    with trace("conversation"):
        result = await Runner.run(agent, request)
    display(Markdown(result.final_output))
```

```
Nice to meet you, Mo — that sounds like a great course topic.

I've saved that you're an LLM engineer teaching AI Agents, and that your course covers MCP
as a protocol for connecting agents with tools, resources, and prompt templates.
```

While that ran, `memory/memory.json` appeared on disk:

```jsonl
{"type":"entity","name":"Mo","entityType":"person","observations":["LLM engineer","Teaching a course about AI Agents"]}
{"type":"entity","name":"AI Agents course","entityType":"course","observations":["Covers the MCP protocol"]}
{"type":"entity","name":"MCP protocol","entityType":"protocol","observations":["Connects agents with tools, resources and prompt templates"]}
{"type":"relation","from":"Mo","to":"AI Agents course","relationType":"teaches"}
{"type":"relation","from":"AI Agents course","to":"MCP protocol","relationType":"covers"}
```

> Your editor will flag this file red. It is **JSON Lines** (one JSON object per line), not a single JSON document, so a strict JSON parser rejects it. Safe to ignore.

> The exact graph varies between runs. Sometimes the agent writes one entity, sometimes five. Non-determinism is normal here — the model decides what is worth recording.

#### Recalling them

Go make a coffee, restart the kernel, come back. The memory is a file, so it is still there.

```python
async with MCPServerStdio(params=memory_params, client_session_timeout_seconds=30) as mcp_server:
    agent = Agent(name="agent", instructions=instructions, model=model, mcp_servers=[mcp_server])
    with trace("conversation"):
        result = await Runner.run(agent, "My name's Mo. What do you know about me?")
    display(Markdown(result.final_output))
```

The agent comes back with the course and MCP — facts that appear nowhere in this prompt. Check [the trace](https://platform.openai.com/traces) to confirm the mechanism:

- **Storing run**: `create_entities` (Mo, the course, MCP), then `create_relations` (Mo *teaches* the course, the course *covers* MCP)
- **Recall run**: `search_nodes` with "Mo", which returns the subgraph the answer was built from

> A thin recall ("I only know that your name is Mo") means the storing run wrote less than you expected — re-run the storing cell and look at `memory.json` before blaming the recall.

---

### Part 2: Web search

A model only knows its training data. Web search is the context source that keeps it current.

In the Agents SDK course we did this with OpenAI's hosted `WebSearchTool`, paying per call. [Tavily](https://www.tavily.com) is a search API built for agents — clean, ranked, LLM-ready results — and it maintains its own MCP server, so connecting is one line. The free tier is **1,000 searches a month with no credit card** (Brave is also popular but wants a card on file).

Setup: sign up, copy the key (it starts with `tvly-`), add `TAVILY_API_KEY=...` to `.env`, save the file, then re-run `load_dotenv(override=True)` at the top of the notebook. Forgetting to save `.env` or to re-run the loader is the single most common failure here.

```python
tavily_params = {
    "command": "npx",
    "args": ["-y", "tavily-mcp@latest"],
    "env": {"TAVILY_API_KEY": os.getenv("TAVILY_API_KEY")}
}

async with MCPServerStdio(params=tavily_params, client_session_timeout_seconds=60) as server:
    tavily_tools = await server.list_tools()

tavily_tools
```

The server offers `tavily_search`, plus `tavily_extract`, `tavily_crawl`, `tavily_map` and `tavily_research` — crawling a site, following its links, mapping its structure, running multi-step research. Serious tools, and more than this job needs.

#### Static tool filters: curating what the agent sees

```python
instructions = "You search the web for information and briefly summarize the takeaways."
request = (
    f"Please research the latest news on Amazon stock price and briefly summarize its outlook. "
    f"For context, the current date is {datetime.now().strftime('%Y-%m-%d')}"
)
model = "openai/gpt-5.4-mini"
search_only = create_static_tool_filter(allowed_tool_names=["tavily_search"])
```

```python
async with MCPServerStdio(params=tavily_params, client_session_timeout_seconds=60, tool_filter=search_only) as mcp_server:
    agent = Agent(name="agent", instructions=instructions, model=model, mcp_servers=[mcp_server])
    with trace("conversation"):
        result = await Runner.run(agent, request)
    display(Markdown(result.final_output))
```

Two context engineering moves are stacked in that cell, and both are tiny:

1. **`create_static_tool_filter(allowed_tool_names=[...])`** — the agent is given one tool instead of five. Every tool schema you withhold is context you don't spend and a wrong turn the agent can't take. (`blocked_tool_names=[...]` is the inverse. For anything conditional, the SDK also accepts a callable filter; the static form covers roughly 90% of cases.)
2. **The date in the prompt** — a model has no clock. "Latest news" is meaningless without one, so `datetime.now()` goes into the request.

Result, abridged:

```
- Analyst sentiment is still bullish. Average "Buy" rating, average price target around $329.
- Street targets moved higher recently: TD Cowen to $360 (named Amazon a top 2027 idea),
  Wells Fargo to $360, Stifel initiated at Buy / $325.
- The key growth driver is AWS: revenue growth accelerating to ~39% YoY in Q3 2026,
  with low-40% growth expected in 2027.
- Main near-term risk: heavy AI capex pressuring free cash flow.

Outlook — Near term: mixed but constructive. Longer term: still positive if AWS growth holds.
```

The trace shows a single `tavily_search` call with the query the model composed, and the ranked results that came back. Worth opening every time, if only to prove the model researched rather than recited.

---

### Part 3: Agentic RAG

Traditional RAG: you chunk and embed a corpus up front, then retrieve the chunks whose meaning sits closest to the question. Agentic RAG turns the write path around — **the agent builds the knowledge base itself**, deciding what is worth keeping as it works.

We use the official [Qdrant MCP server](https://github.com/qdrant/mcp-server-qdrant). Qdrant is an open-source vector database in the same family as Chroma, and the server exposes exactly two tools: store a piece of text, find the stored text most relevant to a query.

```python
vectordb_path = Path("memory/qdrant")
vectorstore_params = {
    "command": "uvx",
    "args": ["mcp-server-qdrant"],
    "env": {
        "QDRANT_LOCAL_PATH": str(vectordb_path),
        "COLLECTION_NAME": "knowledge",
    },
}

async with MCPServerStdio(params=vectorstore_params, client_session_timeout_seconds=120) as server:
    vectorstore_tools = await server.list_tools()

vectorstore_tools
```

What makes this setup painless:

- `uvx` — a Python server this time, installed and run from PyPI
- `QDRANT_LOCAL_PATH` puts Qdrant in embedded mode: the "database" is a directory, with no service to run and no Docker
- Embeddings are computed locally with `sentence-transformers/all-MiniLM-L6-v2`, so **no API key at all**
- The model downloads on first store or search, which is why this server gets a **120 second** timeout and why the first call pauses

| Tool | Purpose |
|---|---|
| `qdrant-store` | "Keep the memory for later use." Takes `information` plus optional free-form `metadata`. |
| `qdrant-find` | "Look up memories in Qdrant." Takes a `query`, returns semantically nearest stored text. |

> On a few setups the local embedding model fails to load. Skip this part if so — nothing later depends on it.

#### The write path: research, then store

```python
INSTRUCTIONS = """You research topics on the web and build up a knowledge base for later.
When you learn something worth keeping, store it in your knowledge base.
When you are asked what you know, search your knowledge base and answer from it."""

model = "openai/gpt-5.4-mini"

async with MCPServerStdio(params=tavily_params, client_session_timeout_seconds=60, tool_filter=search_only) as search_server:
    async with MCPServerStdio(params=vectorstore_params, client_session_timeout_seconds=120) as vector_server:
        agent = Agent(name="researcher", instructions=INSTRUCTIONS, model=model,
                      mcp_servers=[search_server, vector_server])
        with trace("research and store"):
            result = await Runner.run(agent,
                "Research the latest news on Nvidia and store the key facts in your knowledge base.",
                max_turns=20)
        display(Markdown(result.final_output))
```

One agent, two servers, two child processes, nested context managers for clean teardown. `max_turns=20` raises the default budget because this task is a loop: search, judge, store, repeat.

```
I researched the latest Nvidia news and stored the key facts in my knowledge base.

High-level takeaways I saved:
- FY2026 revenue was about $215.9B, up ~65% YoY.
- Net income was about $120.1B, also up ~65%.
- Growth was mainly driven by Data Center products, especially Blackwell.
- Gross margin fell to 71.1%, partly due to the Blackwell transition and a $4.5B H20 charge.
- Nvidia's 2026 news also centered on heavy AI/infrastructure investments, export-control
  scrutiny tied to China, expansion into robotics / "physical AI", and Vera Rubin shipments.
```

A `memory/qdrant/` directory appears alongside `memory.json`. Something is on disk.

#### The read path: retrieval with no internet

```python
async with MCPServerStdio(params=vectorstore_params, client_session_timeout_seconds=120) as vector_server:
    agent = Agent(name="researcher", instructions=INSTRUCTIONS, model=model, mcp_servers=[vector_server])
    with trace("retrieve"):
        result = await Runner.run(agent, "Based on your knowledge base, what's the latest on Nvidia?")
    display(Markdown(result.final_output))
```

**Only** the vector store this time. No Tavily, no web access whatsoever. The answer that comes back repeats the revenue, margin and Blackwell facts from the previous run, which means they were retrieved rather than recalled from training.

The traces settle it:

- `research and store` → `tavily_search`, `tavily_search`, then two `qdrant-store` calls with their metadata
- `retrieve` → a single `qdrant-find` for "Nvidia latest news or updates", returning the stored text

**The obvious objection**: the only thing in the store was Nvidia material, so retrieving Nvidia material proves little. Fair. Load it up with a dozen other companies — or bananas — then ask about Nvidia again. The semantic search holds up.

**The real takeaway**: building a RAG pipeline properly is a week of work — vector store, embedding model, chunking strategy, retrieval tuning. Here it was one params dict and two tool names. You did not need to know what an encoder is. That is MCP's actual value proposition in a single example.

---

### Part 4: Integrations with a live service

The last context source is a live external service: market data from **Massive** (formerly Polygon.io), which publishes its own MCP server.

This part is **optional**. Massive offers a free key with no credit card (end-of-day data); paid tiers add intraday. Sign up at [massive.com](https://www.massive.com), create a key, add `MASSIVE_API_KEY=...` to `.env`, re-run the loader. Without a key, the code falls back to a local simulated market and the rest of the lab still works.

```python
massive_api_key = os.getenv("MASSIVE_API_KEY")

if massive_api_key:
    market_params = {
        "command": "uvx",
        # mcp_massive still imports mcp.server.fastmcp, an API the mcp SDK's 2.0.0 release removed.
        # mcp_massive doesn't cap its mcp dependency, so pin uvx to an older, compatible mcp here.
        "args": ["--with", "mcp<2.0.0",
                 "--from", "git+https://github.com/massive-com/mcp_massive@v0.10.0",
                 "mcp_massive"],
        "env": {"MASSIVE_API_KEY": massive_api_key},
    }
else:
    # The simulated fallback — the same kind of server we built in Lab 2
    market_params = {"command": "uv", "args": ["run", "market_server.py"]}

async with MCPServerStdio(params=market_params, client_session_timeout_seconds=120) as server:
    market_tools = await server.list_tools()

market_tools
```

Three practical details in that cell:

- **Installing from GitHub**: Massive never published to PyPI, so `uvx --from git+<repo>@<tag> <entrypoint>` installs straight from their official repo at a pinned tag.
- **The `--with "mcp<2.0.0"` pin**: a genuine dependency conflict. `mcp_massive` imports `mcp.server.fastmcp`, which mcp SDK 2.0.0 deleted, and it does not cap its own dependency. Pinning at the `uvx` level fixes it without touching your project's environment.
- **Branching on a key, not on code**: with or without `MASSIVE_API_KEY`, every line below is identical. The fallback server offers one `lookup_share_price` tool; Massive offers API-exploration tools. The agent handles either, because both speak MCP.

#### Progressive disclosure: tools that find tools

A year ago Massive shipped 10–20 tools, one per API endpoint — get share price, financials, technical indicators, and on. They have since gone meta, and now ship a handful:

| Tool | Purpose |
|---|---|
| `search_endpoints` | Find the right endpoint by natural-language query. Covers stocks, options, forex, crypto, futures, indices, ETFs, economic data. `detail="more"` returns parameter docs. |
| `call_api` | Call an endpoint path found above. Can store results as an in-memory table. |
| `query_data` | SQL over those stored tables. |

This is **progressive disclosure**, the same principle behind agent skills: don't front-load everything, let the agent explore and pull in what the task actually needs. The payoff is twofold.

- **Less context clutter.** Twenty endpoint schemas for an agent that wants one share price is twenty schemas of waste.
- **A more coherent agent.** Massive's API had two or three different ways to get a price. Choosing among twenty near-identical tools degrades decisions; reading the docs and then picking makes them better.

There is a balance to strike. You can go too meta — imagine a single `list_tools` tool whose output is another `list_tools`. Somewhere in between is a happy medium, and the only way to find it is empirically: assemble test tasks, try different tool groupings, measure. Massive did exactly that, which is why their server looks the way it does now.

> This is the honest answer to "should I structure it this way or that way?" more generally. Instinct is often wrong. The right structure depends on the task and the model, so experiment with your own use case rather than copying someone's rule of thumb.

#### Asking a market question

```python
instructions = "You answer questions about the stock market."
request = "What was the most recent price that Apple (AAPL) traded at?"
model = "openai/gpt-5.4-mini"

async with MCPServerStdio(params=market_params, client_session_timeout_seconds=120) as mcp_server:
    agent = Agent(name="agent", instructions=instructions, model=model, mcp_servers=[mcp_server])
    with trace("conversation"):
        result = await Runner.run(agent, request)
    display(Markdown(result.final_output))
```

With a paid intraday key, on a weekend when the markets are shut, the agent answered **$297.23**. Google said Apple closed at $298.01 — so the agent looked wrong, until you notice $297.23 is the *after-hours* price. Exactly right.

The trace shows how it got there: `search_endpoints` to find price-related endpoints, read the descriptions, then `call_api` on the **last trade** endpoint. It chose that endpoint because it read the docs first. Progressive disclosure working as designed.

> **If you see an API key error instead**, the server reached Massive and was rejected — the key is missing, wrong, or on a tier that excludes that endpoint. The agent reports it honestly rather than inventing a price ("I couldn't retrieve the live last-trade price for AAPL because the market data request failed with an API key error"). Free-tier keys return end-of-day data, and the fallback server returns simulated prices; in both cases your numbers and traces will differ from above, but the mechanism is identical.

---

### Lab 3 at a glance

| Part | Server | Runtime | Key or cost | Timeout | Tools used |
|---|---|---|---|---|---|
| Long-term memory | `@modelcontextprotocol/server-memory` | `npx` (Node) | none | 30–60s | `create_entities`, `create_relations`, `search_nodes` |
| Web search | `tavily-mcp@latest` | `npx` (Node) | free key, 1k/month | 60s | `tavily_search` (filtered) |
| Agentic RAG | `mcp-server-qdrant` | `uvx` (Python) | none, fully local | 120s | `qdrant-store`, `qdrant-find` |
| Integration | `mcp_massive` from GitHub | `uvx` (Python) | optional free key | 120s | `search_endpoints`, `call_api` |

Patterns worth carrying forward:

1. **Params are the whole interface.** Memory, search, a vector database and a market data feed — four hard capabilities, four dicts of `command`, `args` and `env`.
2. **Secrets go in `env`, never in `args`.** Command lines show up in process listings and shell history.
3. **Filter the tools.** `create_static_tool_filter` is the cheapest context win available.
4. **Put the date in the prompt.** The model has no clock.
5. **Scale the timeout to the work.** 30s for a local file, 120s when a server downloads an embedding model on first use.
6. **Separate the write path from the read path to prove retrieval.** An agent with no web access can only be recalling.
7. **Read the traces.** Every claim in this section was verified at [platform.openai.com/traces](https://platform.openai.com/traces).

### Exercise

Browse an MCP marketplace ([glama.ai/mcp](https://glama.ai/mcp) or [smithery.ai](https://smithery.ai/)) and add a fifth context source using one of the four patterns above: another memory store, a different search provider, a second vector database, or an integration with a service you use. Then share it in community contributions.

---

## MCP Ecosystem and Marketplaces

### Major Marketplaces

| Marketplace | URL | Highlights |
|---|---|---|
| **MCP.so** | [mcp.so](https://mcp.so) | 4,000+ research tools, 7,344+ developer tools, comprehensive categorization |
| **Glama.ai** | [glama.ai/mcp](https://glama.ai/mcp) | Security ratings (A/B/C), quality assessments, licensing info |
| **Smithery.ai** | [smithery.ai](https://smithery.ai/) | Popular community marketplace, CLI integration examples, login for params |

### Recommended Reading

- [Top 11 Essential MCP Libraries](https://huggingface.co/blog/LLMhacker/top-11-essential-mcp-libraries) — HuggingFace blog post covering marketplaces and key libraries
- [MCP Overview by Kseniase](https://huggingface.co/blog/Kseniase/mcp) — Thoughtful HuggingFace community article distinguishing hype from reality
- [Official MCP Servers Repo](https://github.com/modelcontextprotocol/servers) — Anthropic's reference implementations (Fetch, Filesystem, etc.)
- [Awesome MCP Servers](https://github.com/punkpeye/awesome-mcp-servers) — Community-curated list

### Security Considerations

**Threat model**: Running an MCP server = running someone else's code on your machine. It's equivalent to `pip install random-package` or `npm install unknown-lib`.

**Risk mitigation**:
1. **Verify publisher**: Microsoft, Anthropic, well-known orgs = lower risk
2. **Check GitHub metrics**: Stars, contributors, recent activity, open issues
3. **Review marketplace ratings**: Glama's A/B/C security grades are a good starting filter
4. **Consider Docker isolation**: Some MCP servers support containerized execution
5. **Inspect the code**: Most servers are small enough to audit manually
6. **Restrict capabilities**: Filesystem server's sandbox path is a good example

**Special concern for non-technical users**: End users adding MCP servers to Claude Desktop without the ability to vet code. For us (engineers), we already know how to evaluate open-source dependencies — apply the same rigor.

---

## Platform-Specific Notes

### Windows PC — Known Issue (as of May 2025)

MCP servers have a confirmed compatibility problem on Windows. The only reliable solution is **Windows Subsystem for Linux (WSL)**:

- Install WSL following the course's `SETUP-WSL.md` guide
- Use `ubuntu` command (not `wsl`) to ensure you're in the Linux home directory
- Project files must be in your Linux home directory, not Windows paths
- Once in WSL, MCP works identically to Mac/Linux
- Confirmed by multiple students; see [o3 Deep Research analysis](https://chatgpt.com/share/6817bbc3-3d0c-8012-9b51-631842470628)

### Mac and Linux
Full native compatibility. No additional setup required.

---

## `.env` Configuration

```bash
# LLM Provider — OpenRouter (routes to multiple model providers)
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# OpenAI — used ONLY for tracing (platform.openai.com/traces)
OPENAI_API_KEY=sk-...

# Lab 3 — Tavily web search (free tier: 1,000 searches/month, no credit card)
TAVILY_API_KEY=tvly-...

# Lab 3 — Massive (ex-Polygon.io) market data. OPTIONAL:
# without it, market_server.py serves simulated prices instead
MASSIVE_API_KEY=...

# Optional: disable tracing entirely if you don't have an OpenAI key
# OPENAI_AGENTS_DISABLE_TRACING=1
```

---

## Exercise: Build Your Own MCP Server

### Basic: Date Tool Server

Create an MCP server that exposes the current date as a tool:

```python
from mcp.server.fastmcp import FastMCP
from datetime import datetime

mcp = FastMCP("date_server")

@mcp.tool()
async def get_current_date() -> str:
    """Get the current date and time. Use this to answer time-sensitive questions."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if __name__ == "__main__":
    mcp.run(transport='stdio')
```

Then use it with an agent:
```python
params = {"command": "uv", "args": ["run", "date_server.py"]}
async with MCPServerStdio(params=params, client_session_timeout_seconds=30) as server:
    agent = Agent(name="assistant", instructions="You help users with date-aware questions.", model="openai/gpt-4.1-mini", mcp_servers=[server])
    result = await Runner.run(agent, "What day of the week is it today?")
```

### Advanced: Build an MCP Client

Following the pattern of `accounts_client.py`, build a custom client for your date server that:
1. Lists tools via `session.list_tools()`
2. Calls tools via `session.call_tool()`
3. Converts to `FunctionTool` for use with native OpenAI calls (Week 1 style — raw JSON tool schemas)

> **Note**: In practice, exposing the date via a tool is suboptimal — it's better to include the date directly in the system prompt so the LLM always has it without needing a tool call. This exercise is purely for learning MCP plumbing.

---

## Key Takeaways

1. **MCP's value is the ecosystem**, not the protocol itself. Thousands of tools, ready to use.
2. **MCP servers run locally** (despite the name). They're spawned as child processes on your machine.
3. **stdio is the standard transport**. SSE is only needed for remote/hosted servers.
4. **OpenAI Agents SDK makes it trivial**: `MCPServerStdio` + `mcp_servers=[...]` and you're done.
5. **Don't over-engineer**: If a tool is only for you, use `@function_tool`. MCP is for sharing.
6. **FastMCP makes server creation easy**: `@mcp.tool()` decorator + docstrings = complete tool schema.
7. **Security = same as pip install**: Vet MCP servers the same way you vet any open-source dependency.
8. **Resources are useful but niche**: The SDK auto-handles tools but not resources — you need a custom client for those.
9. **Context engineering is mostly selection**: which sources an agent gets, and which tools from each. `create_static_tool_filter` does more for answer quality than most prompt tweaking.
10. **Hard capabilities arrive as params**: long-term memory, web search, a vector store and a market data feed were four dicts in Lab 3 — no retrieval, embedding or API client code.
11. **Progressive disclosure beats tool sprawl**: tools that let an agent explore an API (`search_endpoints` → `call_api`) keep context small and decisions unambiguous. Find the balance empirically.
12. **Keys belong in `env`, timeouts scale with the work**: 30s for a local file, 120s when the server downloads an embedding model on first use.

---

## Project Code — `./code/`

All Python modules demonstrated in this course are available in the [`./code/`](./code/) folder with detailed inline comments:

| File | Role |
|------|------|
| [`accounts.py`](./code/accounts.py) | Core business logic — Account model, buy/sell shares, P&L calculations |
| [`accounts_server.py`](./code/accounts_server.py) | MCP Server — wraps business logic with FastMCP (`@mcp.tool`, `@mcp.resource`) |
| [`accounts_client.py`](./code/accounts_client.py) | MCP Client — connects to the server, lists tools, calls tools, reads resources |
| [`database.py`](./code/database.py) | SQLite persistence layer — accounts, logs, and market data cache |
| [`market.py`](./code/market.py) | Stock price fetching — Polygon.io API with EOD/realtime/random fallback |
| [`context_engineering.py`](./code/context_engineering.py) | **Lab 3 as a runnable program** — all four context sources (memory, search, agentic RAG, market integration) behind a CLI |
| [`market_server.py`](./code/market_server.py) | Local simulated market MCP server — the fallback when `MASSIVE_API_KEY` is unset |

### Running the Lab 3 program

```bash
cd code

uv run context_engineering.py tools          # list the tools every server advertises
uv run context_engineering.py memory-write   # part 1: store facts in the knowledge graph
uv run context_engineering.py memory-read    # part 1: recall them in a fresh conversation
uv run context_engineering.py search "Amazon stock price"
uv run context_engineering.py research "Nvidia"   # part 3: research the web, store the facts
uv run context_engineering.py recall "Nvidia"     # part 3: answer from the vector store alone
uv run context_engineering.py market              # part 4: live or simulated market data
uv run context_engineering.py all                 # the whole lab, end to end
```

The program mirrors the notebook cell for cell: the same params dicts, the same instructions, the same tool filter, the same nested context managers. It applies the Windows stderr fix and the OpenRouter client setup before spawning anything, creates `code/memory/` on first use, and fails with a clear message when `TAVILY_API_KEY` is missing rather than halfway through a run.

---

## Source & References
- **OpenAI Agents SDK**: [github.com/openai/openai-agents-python](https://github.com/openai/openai-agents-python)
- **MCP Specification**: [modelcontextprotocol.io](https://modelcontextprotocol.io)
- **FastMCP (Anthropic)**: [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk)
- **Playwright MCP (Microsoft)**: [github.com/microsoft/playwright-mcp](https://github.com/microsoft/playwright-mcp)
- **OpenRouter**: [openrouter.ai](https://openrouter.ai)
- **Tracing**: [platform.openai.com/traces](https://platform.openai.com/traces)

### Lab 3 — context engineering
- **Context Engineering (Philipp Schmid, Google DeepMind)**: [philschmid.de/context-engineering](https://www.philschmid.de/context-engineering)
- **Memory / knowledge graph server**: [github.com/modelcontextprotocol/servers/tree/main/src/memory](https://github.com/modelcontextprotocol/servers/tree/main/src/memory)
- **Tavily search**: [tavily.com](https://www.tavily.com) — free tier, 1,000 searches/month
- **Qdrant MCP server**: [github.com/qdrant/mcp-server-qdrant](https://github.com/qdrant/mcp-server-qdrant)
- **Massive (ex-Polygon.io) market data**: [massive.com](https://www.massive.com) · [github.com/massive-com/mcp_massive](https://github.com/massive-com/mcp_massive)
