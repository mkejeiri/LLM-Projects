# Model Context Protocol (MCP) — Deep Dive with OpenAI Agents SDK

## Introduction: The "USB-C of Agentic AI"

The Model Context Protocol (MCP), introduced by Anthropic (first announced late 2024, adoption exploded January–April 2025), is a standardized protocol for connecting AI agents with external tools, resources, and capabilities. Anthropic themselves describe it as the **"USB-C of Agentic AI"** — it's about connectivity and universal interoperability across the ecosystem.

MCP is not a framework. It is not a new paradigm. It is a **protocol** — a standard that enables frictionless sharing and consumption of tools across agents, hosts, and providers. Its power comes entirely from **adoption**: thousands of tools are now available through this single interface, making it trivial to equip any agent with rich capabilities without writing custom integration code.

**What this document covers** (the MCP course, five labs):

| Lab | Theme | What you do |
|---|---|---|
| [Lab 1](#lab-1-using-mcp-servers-with-openai-agents-sdk) | Consuming servers | Fetch, Playwright and Filesystem servers through `MCPServerStdio`, plus a remote server over streamable HTTP |
| [Lab 2](#lab-2-building-your-own-mcp-server-and-client) | Building servers | Wrap a trading-accounts system in FastMCP, then write the MCP client by hand to reach resources |
| [Lab 3](#lab-3-context-engineering-with-mcp) | Context engineering | Four context sources — long-term memory, web search, agentic RAG, a live market data integration |
| [Lab 4](#lab-4-the-capstone--autonomous-traders) | The capstone | Autonomous Traders: four trader agents, a researcher each, six MCP servers, a dashboard |
| [Lab 5](#lab-5-observability-the-feedback-loop-and-a-production-frontend) | Shipping it | Custom tracing, strategies that rewrite themselves, and a FastAPI + TypeScript frontend |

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

## Lab 4: The Capstone — Autonomous Traders

An equity trading simulation: four trader agents, each with a researcher, powered by six MCP servers and their tools and resources.

> ### ⚠️ Do not use this for actual trading decisions
> Fake accounts, educational project. Neither the author of the course nor the models are authorized financial professionals. The agents generate *plausible* trade rationales, which is not the same thing as *good* trades — that gap is the whole lesson of this lab.

### Why this project

| Feature | Why it matters |
|---|---|
| **Applied to a vertical** | Most agent demos are either technical (coding agents) or general (a sidekick). This one targets financial services specifically — and a variation of it probably targets your industry. |
| **Six MCP servers, 17 tools** | A realistic capability surface. It used to be nearer 40 tools; Massive's higher-level API-exploration tools cut that without losing capability. |
| **Both orchestration styles** | LLM orchestration (the trader chooses when to call the researcher, via `as_tool`) and code orchestration (the floor runs four traders on a timer, via `asyncio.gather`). |
| **Real autonomy** | The agents choose what to trade and can rewrite their own strategies. |
| **Measurable outcomes** | Unusually for an agent system, success has a number attached: the portfolio value. |
| **Shared history** | The accounts logic came from the CrewAI agent team (CrewAI module), the server from Lab 2, the memory and search servers from Lab 3. |

### The architecture

![Trading floor architecture](./img/trading-floor-architecture.png)

```
                        trading_floor.py  (code orchestration: 4 traders, on a timer)
                                 │
         ┌───────────────┬───────┴───────┬───────────────┐
      Warren          George            Ray           Cathie        ← Trader agents
     (Patience)       (Bold)        (Systematic)      (Crypto)
         │
         ├── MCP: accounts_server.py   (balance, holdings, buy, sell, strategy + resources)
         ├── MCP: push_server.py       (push notification)
         ├── MCP: market data          (Massive, or our simulated server)
         └── TOOL: Researcher ─────────► Researcher agent   (LLM orchestration, via as_tool)
                                              ├── MCP: mcp-server-fetch   (read a web page)
                                              ├── MCP: tavily-mcp         (web search)
                                              └── MCP: mcp-memory-libsql  (knowledge graph, per trader)
```

Four traders, one researcher each, six MCP servers per trader, 17 tools.

**On naming the agents "Trader" and "Researcher"**: this looks like the trap of copying a human org chart, and it isn't. These two agents exist because they need genuinely different prompts and genuinely different tools — one reads accounts and executes trades, the other reads the web and keeps a knowledge graph. Splitting them keeps each context small and each mission unambiguous. The architecture came out of experimentation, not a diagram drawn up front. Try the one-agent-with-all-17-tools version and compare; that comparison is the exercise.

### Setup

```python
from dotenv import load_dotenv
import json
from contextlib import AsyncExitStack
from openai import AsyncOpenAI
import os
from agents import Runner, trace, add_trace_processor, set_default_openai_client, set_default_openai_api
from IPython.display import Markdown, display
from backend.market import get_share_price
from backend.accounts import Account
from backend.accounts_client import read_accounts_resource
from backend.reset import reset_traders
from backend.mcp_servers import trader_mcp_servers, researcher_mcp_servers
from backend.traders import get_researcher, get_researcher_tool, Trader
from backend.tracers import LogTracer

load_dotenv(override=True)
client = AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'], base_url=os.environ['OPENROUTER_BASE_URL'])
set_default_openai_client(client, use_for_tracing=True)
set_default_openai_api('chat_completions')
```

Plus the Windows stderr fix from Lab 3, unchanged. Note that the whole system is a package — in the course it is `backend/`; in this repo's [`./code/`](./code/) folder the same modules sit flat next to the Lab 2 and Lab 3 files, so imports read `from traders import Trader` rather than `from backend.traders import Trader`.

You need a `TAVILY_API_KEY` for this lab, because the researcher searches with Tavily. Everything else is optional.

---

### Market data: `market.py`

```python
get_share_price("AAPL")
# → 343.4
```

No agents involved. `get_share_price` hits Massive (ex-Polygon.io) when `MASSIVE_API_KEY` is set and falls back to a simulator otherwise, so the floor runs either way. Two details worth knowing:

- **Prices are cached in SQLite.** Massive's free plan allows five calls a minute. A live price is reused for a minute, a closing price for an hour.
- **The simulator is deterministic.** `market_simulator.py` derives a price from the ticker and the timestamp with smooth value noise, so the same inputs always produce the same price and it wanders gently rather than jumping. Simulated prices that teleport would make portfolio charts meaningless.

### The traders' accounts: `reset.py`

```python
# reset_traders()        ← ⚠️ commented out on purpose
warren = Account.get("Warren")
print("Balance:", warren.balance)
print("Strategy:", warren.get_strategy())
```

```
Balance: 10000.0
Strategy: (empty until you reset)
```

> **Run `reset_traders()` exactly once.** It wipes balance, holdings and the entire transaction history. The notebook keeps the call commented out so that a year of accumulated trades is not erased by someone re-running cells from the top. Uncomment it for your first run, then comment it straight back.

Four accounts, $10,000 each, and a strategy written as a **paragraph of English** — no risk slider, no allocation table:

| Trader | Role model | Strategy, in brief |
|---|---|---|
| **Warren** (Patience) | Warren Buffett | Value investing. Quality companies below intrinsic value, held through fluctuations, fundamentals over momentum. |
| **George** (Bold) | George Soros | Aggressive macro. Contrarian bets on geopolitical and economic mispricings, decisive timing. |
| **Ray** (Systematic) | Ray Dalio | Systematic and principles-based. Broad diversification, risk parity, attention to central bank policy and cycles. |
| **Cathie** (Crypto) | Cathie Wood | Disruptive innovation, concentrated in crypto ETFs. High volatility accepted for high potential return. |

The strategy is stored on the account, read back through an MCP **resource** at the start of every run, and interpolated into the prompt. That is the entire mechanism — which is also why a trader can later rewrite its own strategy with the `change_strategy` tool. Cathie's "crypto ETFs" constraint shows the design working within the tools rather than around them: the accounts server trades equities only, so exposure to another market means buying an ETF that tracks it.

---

### The six MCP servers: `mcp_servers.py`

Prompts live in `templates.py`, MCP servers live in `mcp_servers.py`, and neither file contains agent logic. In an agentic system the prompts and the servers *are* the design, so collecting each in one place means you can read the whole capability surface on one screen and swap Playwright in for Fetch in two lines.

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from agents.mcp import MCPServerStdio, create_static_tool_filter
from .market import massive_api_key

load_dotenv(override=True)

PROJECT_DIR = str(Path(__file__).resolve().parent.parent)   # servers run from the project root
tavily_env = {"TAVILY_API_KEY": os.getenv("TAVILY_API_KEY")}
TIMEOUT = 120    # generous: cold uvx/npx installs can take a minute between them

# Market data: Massive's own server with a key, our simulated server without one.
if massive_api_key:
    market_params = {
        "command": "uvx",
        "args": ["--with", "mcp<2",
                 "--from", "git+https://github.com/massive-com/mcp_massive@v0.10.0",
                 "mcp_massive"],
        "env": {"MASSIVE_API_KEY": massive_api_key},
    }
else:
    market_params = {"command": "uv", "args": ["run", "-m", "backend.market_server"], "cwd": PROJECT_DIR}


def trader_mcp_servers() -> list[MCPServerStdio]:
    """The trader's MCP servers: our Accounts server, Push Notification and Market data."""
    params = [
        {"command": "uv", "args": ["run", "-m", "backend.accounts_server"], "cwd": PROJECT_DIR},
        {"command": "uv", "args": ["run", "-m", "backend.push_server"], "cwd": PROJECT_DIR},
        market_params,
    ]
    return [MCPServerStdio(p, client_session_timeout_seconds=TIMEOUT) for p in params]


def researcher_mcp_servers(name: str) -> list[MCPServerStdio]:
    """The researcher's MCP servers: Fetch, Tavily web search and Memory."""
    if not tavily_env["TAVILY_API_KEY"]:
        raise ValueError("Add TAVILY_API_KEY to your .env file. Part 2 of Lab 3 has the steps.")
    fetch = MCPServerStdio(
        {"command": "uvx", "args": ["--with", "mcp<2", "mcp-server-fetch"]},
        client_session_timeout_seconds=TIMEOUT,
    )
    search = MCPServerStdio(
        {"command": "npx", "args": ["-y", "tavily-mcp@latest"], "env": tavily_env},
        client_session_timeout_seconds=TIMEOUT,
        # Tavily also offers extract, crawl, map and deep research. The researcher
        # only needs plain search — curating tools is context engineering.
        tool_filter=create_static_tool_filter(allowed_tool_names=["tavily_search"]),
    )
    memory = MCPServerStdio(
        {"command": "npx", "args": ["-y", "mcp-memory-libsql"],
         "env": {"LIBSQL_URL": f"file:./memory/{name}.db"}},   # ← one database PER TRADER
        client_session_timeout_seconds=TIMEOUT,
    )
    return [fetch, search, memory]
```

| # | Server | Runtime | Whose | Notes |
|---|---|---|---|---|
| 1 | `accounts_server.py` | `uv` (ours) | Trader | 5 tools + 2 resources, from Lab 2 |
| 2 | `push_server.py` | `uv` (ours) | Trader | 1 tool: Pushover notification |
| 3 | `mcp_massive` / `market_server.py` | `uvx` / `uv` | Trader | Live or simulated prices |
| 4 | `mcp-server-fetch` | `uvx` | Researcher | Read a page as markdown |
| 5 | `tavily-mcp@latest` | `npx` | Researcher | Filtered to `tavily_search` |
| 6 | `mcp-memory-libsql` | `npx` | Researcher | Knowledge graph, per trader |

Four design decisions are visible in that file:

1. **Functions, not module constants.** `trader_mcp_servers()` returns *unstarted* `MCPServerStdio` objects. Entering one spawns a child process, exiting it kills the process, so the caller must own the lifetime — see `AsyncExitStack` in `traders.py`.
2. **A per-trader memory database.** `memory/warren.db`, `memory/george.db`, and so on. One shared graph would leak Cathie's crypto notes into Warren's value research and converge all four strategies — the opposite of the competition we want. This is the only reason `researcher_mcp_servers` takes a name.
3. **libSQL instead of the JSON knowledge graph from Lab 3.** Four researchers run concurrently, and concurrent writers to one JSON file corrupt it. A SQL-backed store handles that properly.
4. **Fail fast on a missing key.** Without the `ValueError`, Tavily's server would start, advertise its tools, and then fail on the first search — halfway into a trading run.

```python
from agents import Agent, RunContextWrapper
servers = trader_mcp_servers() + researcher_mcp_servers("Warren")
count = 0
dummy_context = RunContextWrapper(context=None)
dummy_agent = Agent(name="temp")

for server in servers:
    async with server:
        tools = await server.list_tools(run_context=dummy_context, agent=dummy_agent)
        count += len(tools)
print(f"We have {len(servers)} MCP servers, and {count} tools")
```

```
We have 6 MCP servers, and 17 tools
```

Run this first after setup: it proves every server installs and starts on your machine. Expect roughly 37 seconds the first time while `uvx` and `npx` download packages, and near-instant afterwards.

> Current SDK versions (0.3.x) accept an optional run context and agent on `list_tools`; passing throwaway ones mirrors what the SDK does internally during a real run. `await server.list_tools()` works too.

---

### The prompts: `templates.py`

Five functions, no logic. They are functions rather than constants so that each call re-renders `datetime.now()` — a floor running for days must never tell the model it is still Monday.

```python
# The market note is interpolated into every prompt that mentions market data,
# because the prompt has to match the tools the agent actually has.
if massive_api_key:
    note = ("You have access to live market data tools; use them to look up share prices, trends, "
            "technical indicators and fundamentals. When the market is closed, snapshot prices can "
            "be 0. Use the last trade or the previous day's close instead.")
else:
    note = ("You have access to a market data tool; use your lookup_share_price tool to get the "
            "current share price for any symbol.")
```

| Function | Goes to | Job |
|---|---|---|
| `researcher_instructions()` | Researcher, system | Search repeatedly, summarize, fall back to fetch on rate limits, read **and** write the knowledge graph |
| `research_tool()` | **Trader**, tool description | The only thing the trader knows about the researcher |
| `trader_instructions(name)` | Trader, system | Identity, account name, tool inventory, push-then-appraise |
| `trade_message(...)` | Trader, user | "Find new opportunities" |
| `rebalance_message(...)` | Trader, user | "Review what you hold" |

Several lines in these prompts are scar tissue from observed failures, and they are the most instructive part of the file:

- **`"Do not use the 'get company news' tool; use the research tool instead"`** — the market data server has its own news tool, which dumps raw headlines into the context. The researcher returns a digest.
- **`"Check the share price and your available cash before buying, and size each position so its total cost stays within your balance"`** — agents cheerfully attempt trades they cannot afford and then burn turns on the rejection.
- **`"You do not need to rebalance your portfolio; you will be asked to do so later"`** — one job per run keeps turn counts bounded and behaviour legible.
- **`"Review how your past trades have actually performed, and update your strategy"`** — the evaluation loop. Plausible rationales are not good trades, and making the agent examine its own results is the only way to close that gap.
- **The trader's name appears three times** in `trader_instructions`. Every account tool takes an account name as its first argument and the agent has no other way to know which account is its own. Repetition is what keeps Warren out of George's account.

```python
def research_tool():
    return "This tool researches online for news and opportunities, \
either based on your specific request to look into a certain stock, \
or generally for notable financial news and opportunities. \
Describe what kind of research you're looking for."
```

That string is the highest-leverage text in the project. The trader's LLM never sees the researcher's instructions, its tools or its memory — only this description. Everything the trader decides about *whether* to research and *what* to ask for comes from these four lines.

---

### The Researcher

```python
async with AsyncExitStack() as stack:
    servers = [await stack.enter_async_context(server) for server in researcher_mcp_servers("Warren")]
    researcher = await get_researcher(servers, "openai/gpt-5.4-mini")
    with trace("Researcher"):
        result = await Runner.run(researcher, "What's the latest news on Amazon?", max_turns=30)
display(Markdown(result.final_output))
```

`AsyncExitStack` is the idiom that makes three `async with` blocks into one line — and six, later. Each `enter_async_context` spawns a server and registers its teardown; leaving the stack closes them all in reverse order, whether the run succeeded or raised.

The answer (abridged) after about 40 seconds:

```
Here's the latest on Amazon (AMZN) from recent December 2026 coverage:

- Big theme: AI spending and AWS strategy. New chip and model announcements from re:Invent;
  Trainium4 expected to deliver much higher compute than Trainium3; a coding-focused model, Ergo.
- Market reaction: investors worried about the cost of the AI buildout, with a sharp swing in
  free cash flow from heavy data center and chip spending.
- Growth: AWS remains the major engine, with advertising, retail and logistics supporting.
- Automation: delivery robots being tested in Austin, expanded ultrafast delivery.
- Analyst tone: constructive on AI/robotics margins long term, cautious on capex and cloud competition.
```

The trace shows the order of operations: a Tavily search first, then a lookup in its own knowledge graph, then several fetches of specific pages, then the summary. Nobody told it that sequence — the researcher chose it. Equip it with Playwright instead of Fetch and you would watch browser windows open.

#### Wrapping the researcher as a tool

```python
researcher_tool = await get_researcher_tool(researcher_mcp_servers("Warren"), "openai/gpt-5.4-mini")
print("Tool name:", researcher_tool.name)
print("Description:", researcher_tool.description)
```

```
Tool name: Researcher
Description: This tool researches online for news and opportunities, either based on your specific
request to look into a certain stock, or generally for notable financial news and opportunities.
Describe what kind of research you're looking for.
```

```python
async def get_researcher_tool(mcp_servers, model_name) -> Tool:
    researcher = await get_researcher(mcp_servers, model_name)
    return researcher.as_tool(
        tool_name="Researcher", tool_description=research_tool(), max_turns=MAX_TURNS
    )
```

`as_tool` is the whole mechanism: the SDK takes an agent and produces a tool whose parameter is a plain text request and whose implementation is a nested `Runner.run` of that agent. To the trader it looks exactly like `get_balance` — one more callable with a name and a description.

> **Agent-as-tool vs handoff.** A tool call *returns*: the trader asks, the researcher answers, the trader keeps control and carries on with the reply in hand. A handoff would transfer the entire conversation to the researcher and never come back. We want an answer, not a transfer.

---

### The Trader: `traders.py`

#### Model routing

```python
# A missing key becomes "not-set" rather than None: the OpenAI client raises on a
# None key, which would make this module unimportable for anyone who has an
# OpenRouter key but no DeepSeek, xAI or Google account — and an explicit
# placeholder stops the library sending your OpenAI key to another provider.
openrouter_client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=openrouter_api_key or "not-set")
deepseek_client = AsyncOpenAI(base_url=DEEPSEEK_BASE_URL, api_key=deepseek_api_key or "not-set")
grok_client = AsyncOpenAI(base_url=GROK_BASE_URL, api_key=grok_api_key or "not-set")
gemini_client = AsyncOpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key or "not-set")


def get_model(model_name: str):
    if "/" in model_name:               # "openai/gpt-5.4-mini" → OpenRouter
        return OpenAIChatCompletionsModel(model=model_name, openai_client=openrouter_client)
    elif "deepseek" in model_name:      # "deepseek-v4-flash"   → DeepSeek directly
        return OpenAIChatCompletionsModel(model=model_name, openai_client=deepseek_client)
    elif "grok" in model_name:          # "grok-4.3"            → xAI directly
        return OpenAIChatCompletionsModel(model=model_name, openai_client=grok_client)
    elif "gemini" in model_name:        # "gemini-3.5-flash"    → Google directly
        return OpenAIChatCompletionsModel(model=model_name, openai_client=gemini_client)
    else:
        return model_name               # plain string → the SDK's default client
```

Four providers, one SDK class, because all four speak the OpenAI chat-completions wire format — only the base URL and the key differ. Routing by string shape keeps provider details out of every call site. Prefer the `provider/model` form unless you have a reason not to: one OpenRouter key then reaches every model, and `USE_MANY_MODELS` needs no extra accounts.

#### The class

```python
class Trader:
    def __init__(self, name: str, lastname="Trader", model_name="gpt-5.4-mini"):
        self.name = name              # account name — the only link to its money
        self.lastname = lastname      # display label for the dashboard
        self.agent = None             # rebuilt every run: agents hold MCP servers,
        self.model_name = model_name  # and those servers are short-lived
        self.do_trade = True          # alternates trade / rebalance, flipped in run()

    async def create_agent(self, trader_mcp_servers, researcher_mcp_servers) -> Agent:
        tool = await get_researcher_tool(researcher_mcp_servers, self.model_name)
        self.agent = Agent(
            name=self.name,
            instructions=trader_instructions(self.name),
            model=get_model(self.model_name),
            tools=[tool],                       # ← the researcher, as a tool
            mcp_servers=trader_mcp_servers,     # ← accounts, push, market
        )
        return self.agent
```

Note the asymmetry: the researcher's servers reach the trader *only* through the researcher tool. The trader cannot search the web itself, and the researcher cannot touch an account. Capability boundaries are drawn by deciding which servers go to which agent.

```python
    async def get_account_report(self) -> str:
        account = await read_accounts_resource(self.name)
        account_json = json.loads(account)
        account_json.pop("portfolio_value_time_series", None)   # ← trim before spending context
        return json.dumps(account_json)
```

Two things happen in those four lines. The account is read through an MCP **resource** rather than a tool, because a summary is context rather than an action — and resources are the half of MCP the Agents SDK does not expose automatically, which is why `accounts_client.py` exists at all. Then the portfolio time series is dropped: hundreds of numbers the model cannot use and would be charged for. Trimming context before it is spent is the entire job.

```python
    async def run_agent(self, trader_mcp_servers, researcher_mcp_servers):
        self.agent = await self.create_agent(trader_mcp_servers, researcher_mcp_servers)
        account = await self.get_account_report()
        strategy = await read_strategy_resource(self.name)   # re-read: the agent can rewrite it
        message = (trade_message(self.name, strategy, account) if self.do_trade
                   else rebalance_message(self.name, strategy, account))
        await Runner.run(self.agent, message, max_turns=MAX_TURNS)

    async def run_with_mcp_servers(self):
        async with AsyncExitStack() as stack:
            trader_servers = [await stack.enter_async_context(s) for s in trader_mcp_servers()]
            researcher_servers = [await stack.enter_async_context(s)
                                  for s in researcher_mcp_servers(self.name)]
            await self.run_agent(trader_servers, researcher_servers)

    async def run_with_trace(self):
        trace_name = f"{self.name}-trading" if self.do_trade else f"{self.name}-rebalancing"
        trace_id = make_trace_id(f"{self.name.lower()}")     # the name is hidden in the ID
        with trace(trace_name, trace_id=trace_id):
            await self.run_with_mcp_servers()

    async def run(self):
        try:
            await self.run_with_trace()
        except Exception as e:
            print(f"Error running trader {self.name}: {e}")
            write_log(self.name, "error", f"{type(e).__name__}: {e}")
        self.do_trade = not self.do_trade
```

`run()` never raises, and that is deliberate. Four traders run concurrently under `asyncio.gather` on an hourly loop; one of them hitting a rate limit or a dead server must not take down the floor. The error is printed *and* written to the log table so it appears in the dashboard next to that trader. The flag flips even on failure, so a persistently broken trader alternates rather than retrying the same failing mode forever.

---

### Observability: `tracers.py`

The SDK already traces to platform.openai.com. Excellent for debugging, useless for a dashboard — it is someone else's web page and we cannot query it. `LogTracer` plugs into the same stream and writes a copy of every event into our SQLite `logs` table.

The problem: four traders run concurrently and every span arrives on one shared stream with no "which trader was this?" field. The solution is a nice hack — trace IDs are ours to choose, so the trader's name is smuggled inside the ID:

```python
def make_trace_id(tag: str) -> str:
    """trace_warren0k3p9xq2m8vn4rt7wz1cy5hb
            ^^^^^^ ^ ^^^^^^^^^^^^^^^^^^^^^
            name  sep  random padding (total after 'trace_' is exactly 32 chars)"""
    tag += "0"
    pad_len = 32 - len(tag)
    random_suffix = ''.join(secrets.choice(ALPHANUM) for _ in range(pad_len))
    return f"trace_{tag}{random_suffix}"


class LogTracer(TracingProcessor):
    def get_name(self, trace_or_span: Trace | Span) -> str | None:
        """Recover the trader's name — or None for traces we did not mint,
        which is how notebook traces are ignored instead of writing junk rows."""
        name = trace_or_span.trace_id.split("_")[1]
        return name.split("0")[0] if '0' in name else None

    def on_span_start(self, span) -> None:
        name = self.get_name(span)
        type = span.span_data.type if span.span_data else "span"
        if name:
            message = "Started"
            if span.span_data:
                if span.span_data.type:
                    message += f" {span.span_data.type}"
                if hasattr(span.span_data, "name") and span.span_data.name:
                    message += f" {span.span_data.name}"
                if hasattr(span.span_data, "server") and span.span_data.server:
                    message += f" {span.span_data.server}"
            if span.error:
                message += f" {span.error}"
            write_log(name, type, message)
```

Names are lowercase letters, so the first `0` separates the name from the random padding. Every span inherits its trace's ID, so the attribution works for nested spans too — including the researcher's, which is how the dashboard shows a trader's research steps. Note the `hasattr` probing: `span_data` varies by span type (`.server` exists only on MCP spans), and reading an attribute blindly would crash the tracer and take the run with it.

### One trader, end to end

```python
add_trace_processor(LogTracer())          # register once per process: it is a global sink
warren = Trader("Warren", "Patience", "openai/gpt-5.4-mini")
await warren.run()
```

```python
resources = await read_accounts_resource("Warren")
info = json.loads(resources)
print(info["transactions"][-1] if info["transactions"] else "No trades yet")
```

What actually happened on the recorded run: Warren thought for 57 seconds and **decided not to trade**, because its cash balance was thin relative to its existing exposure and it did not want to sell anything it held. That is a decision, not a failure — and the news arrived by push notification before the cell finished: *"No trades executed due to limited cash relative to exposure"*, with a portfolio summary attached.

The trace tells the full story of a single run:

| Step | What the trace shows |
|---|---|
| 1 | `get_balance` and `get_holdings` on the accounts server |
| 2 | The `Researcher` tool is called — a nested agent run begins |
| 3 | Three Tavily searches, four page fetches |
| 4 | `create_entities` on the knowledge graph: the research is kept |
| 5 | Market data calls, including financial ratios from Massive's API |
| 6 | `push` — the summary to the phone |

Six MCP servers, 17 tools, one nested agent, some of it in parallel, about 40 seconds of wall clock. Worth reading through properly at least once.

> **"No trades yet" in the notebook output** means the account was reset and this was a first run that declined to trade. Nothing is broken. Check the push notification and the trace before assuming otherwise.

---

### The whole team, on a loop: `trading_floor.py`

```python
RUN_EVERY_N_MINUTES = int(os.getenv("RUN_EVERY_N_MINUTES", "60"))
RUN_EVEN_WHEN_MARKET_IS_CLOSED = os.getenv("RUN_EVEN_WHEN_MARKET_IS_CLOSED", "false").strip().lower() == "true"
USE_MANY_MODELS = os.getenv("USE_MANY_MODELS", "false").strip().lower() == "true"

names = ["Warren", "George", "Ray", "Cathie"]
lastnames = ["Patience", "Bold", "Systematic", "Crypto"]

if USE_MANY_MODELS:
    model_names = ["gpt-5.5", "deepseek-v4-flash", "gemini-3.5-flash", "grok-4.3"]
    short_model_names = ["GPT 5.5", "DeepSeek V4", "Gemini 3.5 Flash", "Grok 4.3"]
else:
    model_names = ["gpt-5.4-mini"] * 4
    short_model_names = ["GPT 5.4 mini"] * 4


async def run_every_n_minutes():
    add_trace_processor(LogTracer())
    traders = create_traders()
    while True:
        if RUN_EVEN_WHEN_MARKET_IS_CLOSED or is_market_open():
            await asyncio.gather(*[trader.run() for trader in traders])
        else:
            print("Market is closed, skipping run")
        await asyncio.sleep(RUN_EVERY_N_MINUTES * 60)
```

That is the entire orchestration layer, and its shortness is the point. The schedule is fixed and known: four traders, every N minutes, in parallel. Routing that through an LLM would be slower, costlier, less reliable, and would decide nothing we had not already decided. Autonomy belongs where the judgement is — picking trades — not where the loop is.

`asyncio.gather` runs all four concurrently rather than in sequence. Each starts six MCP servers and may call its researcher, so a pass has roughly **24 child processes alive at once** — worth knowing before you set `RUN_EVERY_N_MINUTES` to 1. The sleep comes *after* the run, so startup is immediate, and the interval is measured between the end of one pass and the start of the next rather than on a wall clock.

| `.env` setting | Default | Effect |
|---|---|---|
| `RUN_EVERY_N_MINUTES` | `60` | How often the team runs |
| `RUN_EVEN_WHEN_MARKET_IS_CLOSED` | `false` | Set true to trade at the weekend — useful for a demo |
| `USE_MANY_MODELS` | `false` | False: all four on one model, so differences come only from strategy. True: four different models, a better race but a confounded comparison |

### The dashboard

The Gradio UI lives in a separate `demo/` package — Gradio front ends are prototype UIs, so they belong apart from the backend — and `app.py` launches it. `demo/ui.py` reads `Account` and `read_log` directly from the backend, which is how the trader panels, the P&L charts and the colour-coded activity log get their data.

Two terminals:

```bash
# Terminal 1 — the dashboard
cd 6_mcp
uv run app.py

# Terminal 2 — the engine
cd 6_mcp
uv run -m backend.trading_floor
```

What you see: four traders with their model and strategy label, a portfolio value chart each, a colour-coded log of generations, tool calls and MCP calls, current holdings, and recent transactions.

On the recorded run — started more than a year earlier, run heavily at first and sporadically since — all four traders were up, with **George nearly tripling** his $10,000. Before reading too much into that: markets rose substantially over that period, and three of the four were heavily into Nvidia with the fourth in AMD and Qualcomm. Four agents that all piled into semiconductors during a semiconductor boom is not evidence of good prompting. Your freshly reset traders will start flat at $10,000 and may well dip first, because trading fees are charged.

> ### ⚠️ Watch your API usage
> The engine loops indefinitely, and each pass is four agents doing real research across six MCP servers. Stop it when you have seen enough.

---

### Lab 4 at a glance

| Piece | File | Role |
|---|---|---|
| Prompts | `templates.py` | Every instruction and message, nothing else |
| MCP servers | `mcp_servers.py` | All six servers, as parameters and builders |
| Agents | `traders.py` | Researcher, researcher-as-tool, Trader class |
| Observability | `tracers.py` | Mirrors SDK traces into our database |
| Orchestration | `trading_floor.py` | Four traders, on a timer, in parallel |
| Setup | `reset.py` | Four accounts, four strategies, run once |
| Dashboard | `app.py` + `demo/ui.py` | Gradio front end over the same data |

Patterns worth carrying forward:

1. **Separate prompts, servers and logic into their own modules.** In an agentic system the prompts and the server list are the design; bury them in plumbing and you cannot iterate on them.
2. **Choose your orchestrator per decision.** LLM where judgement is needed, code where the sequence is already known.
3. **Agent-as-tool for collaboration that returns a value**, handoff for transferring a conversation.
4. **Draw capability boundaries with server assignment.** The trader cannot search; the researcher cannot trade.
5. **Give each agent its own memory** when you want independent behaviour, and pick a store that tolerates concurrent writers.
6. **Trim context before you spend it.** Dropping the time series from the account JSON costs one line.
7. **Build your own observability.** Vendor traces are for debugging; a trace processor writing to your own database is for everything else.
8. **Let failures be local.** `run()` catches, logs and flips state, so one broken trader never stops the floor.
9. **Close the evaluation loop.** Make the agent review how its past decisions actually performed — plausible output is not good output.

### The capstone challenge

This code is meant to be taken and made your own:

- **Add MCP servers.** Playwright instead of Fetch for interactive browsing. Qdrant from Lab 3 as a second kind of memory. Anything from a marketplace that enriches the context.
- **Rework `templates.py`.** The prompts are where most of the behaviour lives.
- **Change the roster.** More traders, different strategies, different models per trader.
- **Measure properly.** The portfolio value is a real number — use it to compare prompt variants, model choices, or one-agent-with-17-tools against this two-agent split.

---

## Lab 5: Observability, the Feedback Loop, and a Production Frontend

The finale. The traders, the six MCP servers and the database are all unchanged from Lab 4 — this lab is about the three things that turn a working agent system into one you can operate: seeing what it does, letting it learn from results, and putting a real frontend in front of it.

### Improvement 1: Observability

The live activity log in each trader panel is your own work, not a feature of the SDK. `tracers.py` defines `LogTracer`, a `TracingProcessor` that writes every span to the database as the trader runs, registered once with `add_trace_processor(LogTracer())`. The API reads those rows back and the frontend colours them by type, so the thinking you watch scroll past comes straight from the SDK's trace stream, captured by your own processor.

The full mechanism — including the trace-ID trick that attributes concurrent spans to the right trader — is in [the Lab 4 section](#observability-tracerspy). What Lab 5 adds is the far end of that pipeline:

```
SDK span → LogTracer → SQLite logs table → GET /api/traders/{name}/logs → browser
```

The colour mapping lives server-side, in `api.py`, because what a log type *means* is the backend's business:

| Log type | Colour | What it marks |
|---|---|---|
| `trace` | sky blue | a trace starting or ending |
| `agent` | cyan | an agent run, including the nested researcher |
| `function` | green | a tool call |
| `generation` | yellow | an LLM generation |
| `response` | magenta | a model response |
| `account` | red | account activity: buy, sell, strategy change |
| `error` | orange | a failed run, written by `Trader.run()` |

### Improvement 2: Evaluation and feedback

Each trader's strategy is displayed at the top of its panel, and the traders are not locked into it. `change_strategy` is one of their tools, defined in `accounts_server.py`, and their instructions tell them to examine how their trades have actually performed and fold those lessons back into the strategy:

```python
# templates.py — in rebalance_message
"""You also have a tool to change your strategy. Look at how your holdings have actually
performed and fold those lessons into your strategy so it improves over time; you can
evolve or even switch it whenever you wish."""
```

```python
# accounts.py — the tool behind it
def change_strategy(self, strategy: str) -> str:
    """Update the investment strategy."""
    self.strategy = strategy
    self.save()
    write_log(self.name, "account", f"Changed strategy")
    return "Changed strategy"
```

When a trader does this you see two things in the dashboard: the strategy text at the top of the panel rewrites itself, and a red `account` line saying "Changed strategy" appears in the log.

This closes a feedback loop that is one of the most important ideas in agentic AI. A real-world outcome — here the portfolio's actual returns — feeds back into how the agent decides next time. The agent uses the consequences of its own actions to rewrite its own instructions. It is also the reason this project was worth building in a vertical with measurable results: "the portfolio is up 12%" is a signal you can act on, where "the summary looked good" is not.

> Everything else in this course is the agent acting on the world. This is the world acting on the agent.

### Improvement 3: The production frontend

Lab 4's dashboard was a Gradio app: it ran inside the Python process and read `accounts.db` directly. Quick to build, ideal as an internal tool. Production systems are usually arranged the other way round — the backend publishes data over HTTP and a separate web app consumes it — and that is what this lab does.

| | Lab 4: Gradio (`demo/`) | Lab 5: API + SPA (`backend/api.py` + `frontend/`) |
|---|---|---|
| **Data access** | Reads `accounts.db` in-process | HTTP JSON from FastAPI |
| **Language** | Python | TypeScript |
| **Coupling** | Imports the backend package | Talks only over HTTP |
| **Deployment** | One process | Two, hostable separately |
| **Good for** | Internal tools, prototypes, demos | Products, multiple clients, public surfaces |
| **Build step** | None | `npm install`, `vite build` |

Neither is better. Gradio got the dashboard working in a day; the split version is what you ship. The traders could not care less — they write to a database either way.

#### How it is split

```
┌─────────────────────┐     writes      ┌──────────────┐     reads     ┌─────────────────┐
│ trading_floor.py    │ ──────────────► │ accounts.db  │ ◄──────────── │ api.py (FastAPI)│
│ 4 traders, 6 MCP    │   accounts,     │   SQLite     │               │  4 GET endpoints│
│ servers, on a timer │   logs          └──────────────┘               └────────┬────────┘
└─────────────────────┘                                                         │ HTTP /api
                                                                                ▼
                                                                    ┌───────────────────────┐
                                                                    │ frontend/ (Vite + TS) │
                                                                    │ polls every 2-6s      │
                                                                    └───────────────────────┘
```

Three processes that share nothing but a database and an HTTP contract. The engine does not know the API exists. The API does not run agents. The frontend cannot write anything at all.

---

### The API layer: `api.py`

```python
"""HTTP API over the trading floor, for a separate frontend to consume.

The Gradio dashboard in demo/ reads accounts.db in-process. This serves the same
data as JSON so a decoupled web frontend can render it. Everything here is
read-only; the trading floor writes the database out of band.
"""

from fastapi import FastAPI, HTTPException

from backend import market
from backend.accounts import Account
from backend.database import read_log
from backend.trading_floor import names, lastnames, short_model_names

# Mirrors the log colours in demo/ so the frontend reproduces the same panel.
LOG_COLORS = {"trace": "#87CEEB", "agent": "#00dddd", "function": "#00dd00",
              "generation": "#dddd00", "response": "#aa00dd", "account": "#dd0000",
              "error": "#ff7800"}
DEFAULT_LOG_COLOR = "#87CEEB"

# The roster comes from trading_floor, so the API and the engine can never
# disagree about who is on the floor or which model each trader runs.
roster = [
    {"name": name, "lastname": lastname, "model_name": model_name}
    for name, lastname, model_name in zip(names, lastnames, short_model_names)
]
roster_by_name = {trader["name"].lower(): trader for trader in roster}

app = FastAPI(title="Trading Floor")
```

The whole API is four read-only endpoints:

```python
from backend.api import app

for route in app.routes:
    methods = getattr(route, "methods", None)
    if methods and route.path.startswith("/api"):
        print(sorted(methods), route.path)
```

```
['GET'] /api/traders
['GET'] /api/market
['GET'] /api/traders/{name}
['GET'] /api/traders/{name}/logs
```

| Endpoint | Returns | Polled |
|---|---|---|
| `GET /api/traders` | The roster: name, lastname, model | Once, at startup |
| `GET /api/market` | `{"source": "massive"\|"simulator", "is_market_open": bool}` | Once, at startup |
| `GET /api/traders/{name}` | Balance, strategy, portfolio value, P&L, holdings, transactions, time series | Every 6s |
| `GET /api/traders/{name}/logs?last_n=13` | Recent log rows with their colour | Every 2s |

#### The computation the API does

The account stores only `{symbol: quantity}`. Everything a dashboard wants — what a holding is worth now, what it cost, whether it is up — is derived here, which keeps that arithmetic out of every client that renders it:

```python
def average_cost(account: Account, symbol: str) -> float:
    """Average price paid across this symbol's buys, for per-holding profit."""
    # Buys have a positive quantity, sells a negative one, so `quantity > 0`
    # isolates purchases. A simple average over all buys — good enough for a
    # dashboard, not a FIFO tax-lot calculation.
    spend = sum(t.price * t.quantity for t in account.transactions
                if t.symbol == symbol and t.quantity > 0)
    bought = sum(t.quantity for t in account.transactions
                 if t.symbol == symbol and t.quantity > 0)
    return spend / bought if bought else 0.0


def holdings_detail(account: Account) -> list[dict]:
    """Current holdings enriched with price, market value and unrealised profit."""
    details = []
    for symbol, quantity in account.holdings.items():
        price = market.get_share_price(symbol)      # cached: 1 min live, 1 hour closing
        cost = average_cost(account, symbol)
        details.append({
            "symbol": symbol,
            "quantity": quantity,
            "price": price,
            "avg_cost": cost,
            "market_value": price * quantity,
            "unrealized_pnl": (price - cost) * quantity,
        })
    return details


def require_trader(name: str) -> dict:
    """Look up a trader by name, case-insensitively, or raise a 404."""
    # Validated against the roster, not the database — `Account.get()` CREATES on
    # miss, so an arbitrary path segment would otherwise mint empty accounts.
    trader = roster_by_name.get(name.lower())
    if not trader:
        raise HTTPException(status_code=404, detail=f"Unknown trader {name}")
    return trader
```

That the market price lookup is cached matters here: without it, four panels polling every six seconds would hammer the market data API and exhaust a free plan's five-calls-a-minute allowance within seconds.

#### The trader endpoint

```python
@app.get("/api/traders/{name}")
def get_trader(name: str) -> dict:
    """A trader's full state: value, profit, holdings, transactions and history."""
    trader = require_trader(name)
    account = Account.get(name)
    holdings = holdings_detail(account)
    # Marked to market: cash plus what every holding is worth right now
    portfolio_value = account.balance + sum(h["market_value"] for h in holdings)
    return {
        "name": trader["name"],
        "lastname": trader["lastname"],
        "model_name": trader["model_name"],
        "balance": account.balance,
        "strategy": account.strategy,           # ← changes when the agent rewrites it
        "portfolio_value": portfolio_value,
        "pnl": account.calculate_profit_loss(portfolio_value),
        "holdings": holdings,
        "transactions": account.list_transactions(),
        "time_series": [{"datetime": ts, "value": value}
                        for ts, value in account.portfolio_value_time_series],
    }


@app.get("/api/traders/{name}/logs")
def get_trader_logs(name: str, last_n: int = 13) -> list[dict]:
    """Recent trace and account log lines, oldest first, with their panel colour."""
    require_trader(name)
    rows = list(read_log(name, last_n))
    return [{"datetime": ts, "type": kind, "message": message,
             "color": LOG_COLORS.get(kind, DEFAULT_LOG_COLOR)}
            for ts, kind, message in rows]
```

`strategy` is in the payload precisely because it is not static — it is how the frontend shows the feedback loop from Improvement 2. `time_series` seeds the client's chart with the history already on the account, after which the client appends a point per poll so the line keeps moving while you watch.

---

### The frontend: `frontend/`

A Vite and TypeScript app with one runtime dependency — uPlot for the charts. No framework, which keeps the whole thing readable in an afternoon.

| File | Role |
|---|---|
| `src/api.ts` | Typed client: one interface per payload, one function per endpoint |
| `src/main.ts` | Entry point: build the panels, then poll |
| `src/state.ts` | Per-trader client state: chart points, previous prices for tick flashes |
| `src/panel.ts` | One trader's quadrant: header, chart, heatmap, log, recent trades |
| `src/chart.ts` | uPlot wrapper for the portfolio value line |
| `src/heatmap.ts` | Holdings tiles, sized by market value, coloured by profit |
| `src/log.ts` | The activity log, coloured by the server-supplied colour |
| `src/transactions.ts` | Recent trades, newest first |
| `src/theme.ts` | Dark/light toggle via a `data-theme` attribute, saved in localStorage |
| `vite.config.ts` | Dev server and the `/api` proxy |

#### No CORS, because of the proxy

```typescript
// vite.config.ts
// The browser only ever talks to the Vite dev server. Calls to /api are proxied
// to the FastAPI backend, so there is no cross-origin request and no CORS to set up.
export default defineConfig({
  server: {
    port: 5173,
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } },
  },
  build: { outDir: "dist" },
});
```

This is the detail worth stealing. Two servers on two ports is a cross-origin setup, which normally means configuring CORS middleware on the API and getting the preflight right. Proxying `/api` through the dev server instead means the browser sees a single origin and the problem never exists. In production you do the same thing with a reverse proxy in front of both.

#### A typed client, with the contract written down

```typescript
// src/api.ts — all paths relative, so the proxy does its job
export interface Holding {
  symbol: string;
  quantity: number;
  price: number;
  avg_cost: number;
  market_value: number;
  unrealized_pnl: number;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} failed: ${r.status}`);
  return r.json() as Promise<T>;
}

export function getTrader(name: string): Promise<TraderDetail> {
  return get(`/api/traders/${encodeURIComponent(name)}`);
}
```

The interfaces are the API contract, restated in the client's own language. Change a field name in `api.py` without changing `api.ts` and `tsc` tells you at build time instead of the panel silently rendering `undefined`.

#### Two polling loops, deliberately at different speeds

```typescript
// src/main.ts
const DATA_POLL_MS = 6000;   // portfolio, holdings, transactions
const LOG_POLL_MS = 2000;    // the activity log

async function main(): Promise<void> {
  await loadMarket();        // once: the live/simulated badge
  await buildPanels();       // once: a panel per trader from /api/traders
  await pollData();
  await pollLogs();
  setInterval(pollData, DATA_POLL_MS);
  setInterval(pollLogs, LOG_POLL_MS);
}
```

The log is what changes second by second while an agent thinks, so it is polled three times as often as the portfolio. Each loop catches its own errors per trader (`console.error` and carry on), so one failing request does not stop the others or kill the interval. Polling, rather than websockets, because the data is a few KB and arrives on a timer anyway — the simpler mechanism is the right one here.

```typescript
// src/state.ts — the chart is seeded once from history, then grows live
recordDetail(detail: TraderDetail): void {
  this.detail = detail;
  if (!this.seeded) {
    this.chart = detail.time_series.map((p) => ({ t: toUnixSeconds(p.datetime), value: p.value }));
    this.seeded = true;
  }
  this.chart.push({ t: Date.now() / 1000, value: detail.portfolio_value });
  if (this.chart.length > CHART_MAX_POINTS) {
    this.chart.splice(0, this.chart.length - CHART_MAX_POINTS);
  }
}
```

A capped array is the whole memory management story for a page you might leave open for hours.

#### Touches that make it feel live

- **Price tick flashes** — `state.ts` remembers the previous price per symbol, so `heatmap.ts` can flash a tile green or red for 600ms when it moves.
- **A leader crown** — `markLeader()` highlights the trader with the highest portfolio value, and deliberately highlights nobody on a tie, so four freshly reset traders at $10,000 do not all light up.
- **A returns table** — the sidebar ranks traders by percentage return, derived client-side as `pnl / (portfolio_value - pnl)`.
- **Chart ranging for a single point** — a one-point series would auto-range to a span of years, so `chart.ts` shows a five-minute window until enough points arrive.
- **The market badge** — "Live market" or "Simulated", from `/api/market`. A chart of simulated prices looks exactly like a chart of real ones, and nobody should have to guess.

---

### Running the whole thing

One-time setup — the frontend is a Node project, and Node is already installed from the labs that used `npx`:

```bash
cd 6_mcp/frontend
npm install
```

Then three terminals:

```bash
# Terminal 1 — the API
cd 6_mcp
uv run uvicorn backend.api:app --port 8000
# interactive docs at http://localhost:8000/docs

# Terminal 2 — the frontend
cd 6_mcp/frontend
npm run dev
# open http://localhost:5173

# Terminal 3 — the engine, which brings the traders to life
cd 6_mcp
uv run -m backend.trading_floor
```

The four traders appear straight away, reading from the API; they only start *doing* anything once the engine is up.

| Symptom | Fix |
|---|---|
| The page is empty | Check the API is running, then reload |
| Port 8000 is in use | Start the API with `--port 8001` and change 8000 to 8001 in `frontend/vite.config.ts` |
| Panels render but never change | The engine is not running — that is terminal 3 |
| "Simulated" badge when you expected live | `MASSIVE_API_KEY` is not reaching the API process; it reads `.env` from where you launched it |

> ### ⚠️ One last reminder to watch your API usage
> The engine loops every `RUN_EVERY_N_MINUTES`, and each pass is four agents doing real research across six MCP servers. Stop it when you have seen enough.

### Lab 5 at a glance

| Improvement | Where it lives | The idea |
|---|---|---|
| **Observability** | `tracers.py` → `logs` table → `/api/traders/{name}/logs` | Plug into the SDK's trace stream and keep the data yourself |
| **Evaluation and feedback** | `change_strategy` tool + the rebalance prompt | Real outcomes rewrite the agent's own instructions |
| **Production frontend** | `api.py` + `frontend/` | Publish JSON over HTTP; let any client render it |

Patterns worth carrying forward:

1. **Own your telemetry.** A vendor trace viewer is for debugging. A trace processor writing to your database is what you build products on.
2. **Derive on the server, render on the client.** Market value, cost basis and log colours are computed once in `api.py` rather than in every client.
3. **Make the data source visible.** Simulated and live data look identical in a chart; a badge costs one endpoint.
4. **Read-only is a feature.** The frontend cannot corrupt the trading floor, because there is no write path to corrupt it through.
5. **Derive the roster from one place.** `api.py` imports `names` from `trading_floor`, so adding a trader grows a panel with no frontend change.
6. **A dev proxy beats CORS configuration.** One origin in the browser, no preflight, no middleware.
7. **Poll at the speed of the data.** Logs every 2s, portfolios every 6s, the roster once.
8. **Close the loop.** The feedback from real results into the agent's own strategy is the difference between an agent that acts and an agent that improves.

### That's the course

Over five labs this went from calling someone else's MCP server in a notebook to an autonomous trading floor: four agents with their own researchers, six MCP servers, persistent memory, self-revising strategies, custom observability, an HTTP API and a live dashboard.

The through-line is that almost none of it required building infrastructure. Memory, web search, a vector database, browser automation, market data — each arrived as a `command`, some `args` and an `env`. What was left to build was the part that was actually yours: the prompts, the tool boundaries, the orchestration choices, and the feedback loop. That is the real lesson of MCP, and it is why the capstone is worth making your own.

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

# Lab 4 — Pushover notifications. OPTIONAL: the trader's push tool still
# "succeeds" without these, the notification just never arrives
PUSHOVER_USER=...
PUSHOVER_TOKEN=...

# Lab 4 — engine settings, all optional
RUN_EVERY_N_MINUTES=60                   # how often the four traders run
RUN_EVEN_WHEN_MARKET_IS_CLOSED=false     # true to trade at the weekend
USE_MANY_MODELS=false                    # true gives each trader a different model

# Lab 4 — only needed if USE_MANY_MODELS=true AND you use bare model names.
# OpenRouter slugs ("provider/model") reach all of these with one key instead.
# DEEPSEEK_API_KEY=...
# GOOGLE_API_KEY=...
# GROK_API_KEY=...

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
13. **Split agents by prompt and tools, not by job title**: the Trader/Researcher split exists because the two need different instructions and different servers, not because trading desks are organized that way.
14. **Pick the orchestrator per decision**: `as_tool` where judgement is needed, a `for` loop where the sequence is already known.
15. **Build your own observability**: a `TracingProcessor` writing to your database turns vendor traces into a dashboard you control.
16. **Make failures local**: a trader that catches, logs and moves on keeps the other three trading.
17. **Close the evaluation loop**: real outcomes feeding back into the agent's own instructions is what separates an agent that acts from an agent that improves.
18. **Publish data, don't couple to it**: a read-only HTTP layer over the same database lets any client render the system, and none of them can break it.
19. **Derive on the server**: market value, cost basis and log colours computed once in the API beat the same arithmetic repeated in every client.
20. **Prototype UI and product UI are different tools**: Gradio got the dashboard working in a day; the API-plus-SPA split is what ships.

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
| [`push_server.py`](./code/push_server.py) | **Lab 4** — MCP Server for Pushover notifications, one `push` tool |
| [`mcp_servers.py`](./code/mcp_servers.py) | **Lab 4** — all six MCP servers: params, timeouts, the Tavily tool filter, per-trader memory |
| [`templates.py`](./code/templates.py) | **Lab 4** — every prompt: researcher, trader, tool description, trade and rebalance messages |
| [`traders.py`](./code/traders.py) | **Lab 4** — model routing, the Researcher, `as_tool` wrapping, and the `Trader` class |
| [`tracers.py`](./code/tracers.py) | **Lab 4** — `LogTracer` and the trace-ID trick that attributes spans to a trader |
| [`reset.py`](./code/reset.py) | **Lab 4** — creates the four traders and their strategies (run once) |
| [`trading_floor.py`](./code/trading_floor.py) | **Lab 4** — the engine: four traders, in parallel, on a timer |
| [`autonomous_traders.py`](./code/autonomous_traders.py) | **Lab 4 as a runnable tour** — every step of the capstone behind a CLI |
| [`api.py`](./code/api.py) | **Lab 5** — the FastAPI layer: four read-only endpoints over the same accounts and logs |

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

### Running the Lab 4 capstone

```bash
cd code

uv run autonomous_traders.py price AAPL       # market data, no agents involved
uv run autonomous_traders.py reset            # ⚠️ create/WIPE the four accounts (asks to confirm)
uv run autonomous_traders.py account Warren   # balance, holdings and strategy
uv run autonomous_traders.py tools            # start all six servers, count the 17 tools
uv run autonomous_traders.py research "What's the latest news on Amazon?"
uv run autonomous_traders.py researcher-tool  # what the trader sees of the researcher
uv run autonomous_traders.py trade Warren     # one full trading run
uv run autonomous_traders.py report Warren    # read the account MCP resource
uv run autonomous_traders.py floor            # the engine loop — Ctrl-C to stop
```

The modules are the course's `backend` package, flattened: `from traders import Trader` rather than `from backend.traders import Trader`, and servers are spawned by file path instead of `-m backend.x`. They share the Lab 2 and Lab 3 files in this folder — `accounts.py`, `accounts_server.py`, `accounts_client.py`, `database.py`, `market.py`, `market_server.py` — so the capstone runs on the same business logic documented earlier.

Start with `tools` to confirm every server installs, then `reset` once, then `trade Warren`. Only `TAVILY_API_KEY` is required; without `MASSIVE_API_KEY` you get simulated prices, and without `PUSHOVER_*` the push tool reports success but nothing arrives.

### Running the Lab 5 API

```bash
cd code
uv run uvicorn api:app --port 8000
```

Then `http://localhost:8000/docs` for FastAPI's interactive docs, or straight to the data:

```bash
curl localhost:8000/api/traders
curl localhost:8000/api/market
curl localhost:8000/api/traders/Warren
curl "localhost:8000/api/traders/Warren/logs?last_n=20"
```

Launch it from the directory holding `accounts.db` so it reads the same database the engine writes. The course's TypeScript frontend lives in `6_mcp/frontend/` and expects the API on port 8000 — see [the Lab 5 section](#the-frontend-frontend) for its structure and the Vite proxy that avoids CORS.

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

### Lab 4 — the capstone
- **libSQL memory server**: [npmjs.com/package/mcp-memory-libsql](https://www.npmjs.com/package/mcp-memory-libsql) — knowledge graph backed by SQL, safe for concurrent writers
- **Fetch server**: [github.com/modelcontextprotocol/servers/tree/main/src/fetch](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch)
- **Pushover**: [pushover.net](https://pushover.net) — push notifications, used by `push_server.py`
- **Agents as tools**: [openai.github.io/openai-agents-python/tools/#agents-as-tools](https://openai.github.io/openai-agents-python/tools/#agents-as-tools)
- **Tracing processors**: [openai.github.io/openai-agents-python/tracing](https://openai.github.io/openai-agents-python/tracing/) — the `TracingProcessor` interface behind `LogTracer`
- **Gradio**: [gradio.app](https://www.gradio.app) — the dashboard in `demo/ui.py`

### Lab 5 — shipping it
- **FastAPI**: [fastapi.tiangolo.com](https://fastapi.tiangolo.com) — the API layer, with `/docs` for free
- **Uvicorn**: [uvicorn.org](https://www.uvicorn.org) — the ASGI server that runs it
- **Vite**: [vite.dev](https://vite.dev) — dev server, the `/api` proxy, and the production build
- **uPlot**: [github.com/leeoniya/uPlot](https://github.com/leeoniya/uPlot) — the portfolio charts, the frontend's only runtime dependency
- **Vite server proxy options**: [vite.dev/config/server-options#server-proxy](https://vite.dev/config/server-options#server-proxy) — how one origin replaces CORS configuration
