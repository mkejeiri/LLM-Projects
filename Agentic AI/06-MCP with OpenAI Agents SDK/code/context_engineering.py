# context_engineering.py — Lab 3: four context sources wired into agents over MCP
#
# WHAT IS THIS FILE?
# A single runnable program that reproduces every experiment from Lab 3 of the
# MCP course. In Lab 1 we *consumed* off-the-shelf MCP servers; in Lab 2 we
# *built* our own server and client. Lab 3 is about deciding WHICH context an
# agent should have — that decision work is what people now call
# "context engineering" (see https://www.philschmid.de/context-engineering).
#
# THE FOUR CONTEXT SOURCES
#   1. Long-term memory  — a knowledge graph the agent writes to and reads back
#                          (@modelcontextprotocol/server-memory, Node)
#   2. Web search        — fresh facts from the live web (tavily-mcp, Node)
#   3. Agentic RAG       — a vector store the agent fills from its own research
#                          and then searches (mcp-server-qdrant, Python)
#   4. Integration       — a live external service: Massive (ex-Polygon.io)
#                          market data, with a local simulated fallback
#
# Every one of them is just a set of MCP parameters. That is the whole point of
# MCP: you do not write retrieval code, embedding code or API clients. You learn
# the parameters, hand them to MCPServerStdio, and the capability shows up as
# tools on your agent.
#
# HOW TO RUN IT
#   uv run context_engineering.py memory-write
#   uv run context_engineering.py memory-read
#   uv run context_engineering.py search "Amazon stock price"
#   uv run context_engineering.py research "Nvidia"
#   uv run context_engineering.py recall "Nvidia"
#   uv run context_engineering.py market "What price did Apple (AAPL) last trade at?"
#   uv run context_engineering.py tools          # list the tools of every server
#   uv run context_engineering.py all            # run the whole lab end to end
#
# WHAT YOU NEED IN .env (names only — never commit the values)
#   OPENROUTER_API_KEY / OPENROUTER_BASE_URL   required: the LLM calls
#   OPENAI_API_KEY                             optional: uploads traces
#   TAVILY_API_KEY                             required for parts 2 and 3
#   MASSIVE_API_KEY                            optional for part 4 (falls back)

import argparse
import asyncio
import functools
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agents import (
    Agent,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    trace,
)
from agents.mcp import MCPServerStdio, create_static_tool_filter

# Read .env from the project root so this file works no matter where it is run
# from. override=True means a value in .env wins over one already exported in
# the shell — handy when you edit a key and re-run without a fresh terminal.
load_dotenv(override=True)

# The model string is an OpenRouter identifier ("<provider>/<model>"), not a
# bare OpenAI model name, because every LLM call below is routed via OpenRouter.
MODEL = "openai/gpt-5.4-mini"

# Where the two on-disk context stores live. Both are created on first use.
MEMORY_DIR = Path(__file__).parent / "memory"
MEMORY_FILE = MEMORY_DIR / "memory.json"      # knowledge graph, one JSON object per line
VECTORDB_DIR = MEMORY_DIR / "qdrant"          # local Qdrant collection (a directory)


# ═══════════════════════════════════════════════════════════════════════════════
# SETUP — the LLM client, and one Windows-only patch
# ═══════════════════════════════════════════════════════════════════════════════


def configure_llm() -> None:
    """Point the Agents SDK at OpenRouter while keeping OpenAI for tracing.

    Two separate things happen here, and it is worth keeping them apart:

    * set_default_openai_client(...) — every chat completion is sent to
      OpenRouter, which fans out to many model providers behind one API.
    * set_default_openai_api('chat_completions') — OpenRouter implements the
      classic /v1/chat/completions endpoint, not OpenAI's newer /v1/responses,
      so we tell the SDK which shape to speak.

    Traces still land on platform.openai.com as long as OPENAI_API_KEY is set.
    """
    client = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.environ["OPENROUTER_BASE_URL"],
    )
    set_default_openai_client(client, use_for_tracing=True)
    set_default_openai_api("chat_completions")


def patch_windows_stdio() -> None:
    """Give a stdio MCP server a real stderr handle on Windows.

    A stdio MCP server is a child process: the client writes requests to its
    stdin and reads replies from its stdout. The server also writes a startup
    banner to stderr. Inside a Windows Jupyter kernel (and some Windows consoles)
    stderr has no file descriptor behind it, so the launch dies with
    `io.UnsupportedOperation: fileno` before a single tool is listed.

    The fix is to hand the child process the null device for stderr. We do it by
    pre-binding errlog= on the stdio_client the SDK calls, which leaves every
    `MCPServerStdio(...)` below exactly as the OpenAI Agents SDK documents it.
    Mac and Linux are unaffected; the only cost there is a hidden banner.
    """
    import agents.mcp.server

    agents.mcp.server.stdio_client = functools.partial(
        agents.mcp.server.stdio_client, errlog=subprocess.DEVNULL
    )


# ═══════════════════════════════════════════════════════════════════════════════
# THE FOUR SETS OF MCP PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════
#
# "params" always answers one question: what command do I run to get this
# server, and what environment does it need? "command" + "args" is literally a
# shell invocation — npx for Node servers, uvx for Python servers published to
# PyPI, uv run for a script of our own.


def memory_params() -> dict:
    """Anthropic's reference knowledge-graph server, persisted to memory.json.

    MEMORY_FILE_PATH must be absolute: the server process does not inherit our
    working directory in a way we should rely on. Point it at a per-user file
    (memory/mo.json, say) if you want separate memories per person.
    """
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-memory"],
        "env": {"MEMORY_FILE_PATH": str(MEMORY_FILE.resolve())},
    }


def tavily_params() -> dict:
    """Tavily's own MCP server: web search shaped for LLM consumption.

    The free tier is 1,000 searches a month with no credit card. The key is read
    here and passed to the child process as an environment variable — it is
    never written into args, so it stays out of your shell history and out of
    any process listing that shows command lines.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is not set. Sign up at https://www.tavily.com, then "
            "add TAVILY_API_KEY=... to .env and re-run."
        )
    return {
        "command": "npx",
        "args": ["-y", "tavily-mcp@latest"],
        "env": {"TAVILY_API_KEY": api_key},
    }


def vectorstore_params() -> dict:
    """Qdrant's MCP server, running fully locally with no API key at all.

    QDRANT_LOCAL_PATH switches Qdrant into embedded mode: the "database" is just
    a directory. Text is embedded with a small local model
    (sentence-transformers/all-MiniLM-L6-v2), which is downloaded on first
    store or search — that is why this server gets a 120 second timeout and why
    the first call pauses for a while.
    """
    VECTORDB_DIR.parent.mkdir(parents=True, exist_ok=True)
    return {
        "command": "uvx",
        "args": ["mcp-server-qdrant"],
        "env": {
            "QDRANT_LOCAL_PATH": str(VECTORDB_DIR),
            "COLLECTION_NAME": "knowledge",
        },
    }


def market_params() -> dict:
    """Massive (ex-Polygon.io) market data if a key is set, else our own server.

    Massive has not published its MCP server to PyPI, so uvx installs it
    straight from the GitHub tag: `uvx --from git+<repo>@<tag> <entrypoint>`.
    The `--with "mcp<2.0.0"` pin is a real-world dependency fix — mcp_massive
    still imports mcp.server.fastmcp, which the mcp SDK removed in 2.0.0, and it
    does not cap the dependency itself.

    With no key we fall back to market_server.py from Lab 2, which serves
    simulated prices. Everything downstream of this function is identical, which
    is the useful property: the agent code does not know or care which server it
    is talking to.
    """
    api_key = os.getenv("MASSIVE_API_KEY")
    if api_key:
        return {
            "command": "uvx",
            "args": [
                "--with", "mcp<2.0.0",
                "--from", "git+https://github.com/massive-com/mcp_massive@v0.10.0",
                "mcp_massive",
            ],
            "env": {"MASSIVE_API_KEY": api_key},
        }
    print("[market] No MASSIVE_API_KEY found — using the local simulated market server.")
    return {"command": "uv", "args": ["run", str(Path(__file__).parent / "market_server.py")]}


# Tavily exposes search, extract, crawl, map and research. For this lab the
# agent only needs plain search, so we hand it only plain search. A static tool
# filter is the cheapest piece of context engineering there is: fewer tools means
# a smaller prompt, fewer wrong turns and a more predictable agent.
SEARCH_ONLY = create_static_tool_filter(allowed_tool_names=["tavily_search"])


# ═══════════════════════════════════════════════════════════════════════════════
# PART 0 — inspect what each server offers
# ═══════════════════════════════════════════════════════════════════════════════


async def list_all_tools() -> None:
    """Spawn each server in turn and print the tool names it advertises.

    This is the first thing to run against any new MCP server. `list_tools()`
    returns the exact schemas the LLM will see, so it tells you both what the
    server can do and how much context those tools will consume.
    """
    servers = {
        "memory": (memory_params(), 60),
        "tavily": (tavily_params(), 60),
        "qdrant": (vectorstore_params(), 120),
        "market": (market_params(), 120),
    }
    for name, (params, timeout) in servers.items():
        async with MCPServerStdio(params=params, client_session_timeout_seconds=timeout) as server:
            tools = await server.list_tools()
        print(f"\n{name}: {len(tools)} tools")
        for tool in tools:
            summary = (tool.description or "").split("\n")[0][:100]
            print(f"  - {tool.name}: {summary}")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1 — Long-term memory (a knowledge graph on disk)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Lab 1 of the Agents SDK course gave an agent SHORT-term memory: a Session
# object holding the conversation history. This is the long-term counterpart. It
# survives process restarts because it is a file, and it is structured: entities
# (nodes), relations (edges) and observations (facts attached to a node). The
# agent decides what is worth storing.
#
# The instructions matter more than usual here. A memory server the model never
# calls is worthless, so we tell it, in capitals, to read before answering and to
# write whatever is new.

MEMORY_INSTRUCTIONS = """
You use your entity tools as a persistent memory to store and recall information about your conversations.
You MUST read your memory before you answer, and store anything new that you learn.
"""


async def memory_write(request: str | None = None) -> str:
    """Tell the agent something about ourselves and let it write the graph."""
    request = request or (
        "My name's Mo. I'm an LLM engineer. I'm teaching a course about AI Agents, "
        "including the incredible MCP protocol. MCP is a protocol for connecting agents "
        "with tools, resources and prompt templates, and makes it easy to integrate AI "
        "agents with capabilities."
    )
    async with MCPServerStdio(params=memory_params(), client_session_timeout_seconds=30) as mcp_server:
        agent = Agent(
            name="agent",
            instructions=MEMORY_INSTRUCTIONS,
            model=MODEL,
            mcp_servers=[mcp_server],
        )
        with trace("conversation"):
            result = await Runner.run(agent, request)
    print(result.final_output)
    print(f"\n[memory] Graph written to {MEMORY_FILE} — open it and read the entities and relations.")
    return result.final_output


async def memory_read(question: str | None = None) -> str:
    """A brand-new agent, same memory file. Nothing is carried in the prompt.

    Whatever comes back about Mo was read from disk through create/search node
    tools. Confirm it in the trace: you will see search_nodes before the answer.
    """
    question = question or "My name's Mo. What do you know about me?"
    async with MCPServerStdio(params=memory_params(), client_session_timeout_seconds=30) as mcp_server:
        agent = Agent(
            name="agent",
            instructions=MEMORY_INSTRUCTIONS,
            model=MODEL,
            mcp_servers=[mcp_server],
        )
        with trace("conversation"):
            result = await Runner.run(agent, question)
    print(result.final_output)
    return result.final_output


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 — Web search (facts newer than the training cut-off)
# ═══════════════════════════════════════════════════════════════════════════════


async def web_search(topic: str) -> str:
    """Research a topic with Tavily, restricted to the single search tool.

    Note the date in the request. A model has no clock, and "latest news" means
    nothing without one, so putting today's date in the prompt is a small,
    high-value piece of context engineering.
    """
    instructions = "You search the web for information and briefly summarize the takeaways."
    request = (
        f"Please research the latest news on {topic} and briefly summarize its outlook. "
        f"For context, the current date is {datetime.now().strftime('%Y-%m-%d')}"
    )
    async with MCPServerStdio(
        params=tavily_params(),
        client_session_timeout_seconds=60,
        tool_filter=SEARCH_ONLY,
    ) as mcp_server:
        agent = Agent(name="agent", instructions=instructions, model=MODEL, mcp_servers=[mcp_server])
        with trace("conversation"):
            result = await Runner.run(agent, request)
    print(result.final_output)
    return result.final_output


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3 — Agentic RAG (the agent builds its own knowledge base)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Classic RAG: you chunk and embed a corpus up front, then retrieve from it.
# Agentic RAG: the agent is given a store tool and a find tool, and it decides
# what goes in. The write path and the read path are two separate runs below,
# which is what makes the retrieval provable — the second agent has no web
# access at all.

RESEARCH_INSTRUCTIONS = """You research topics on the web and build up a knowledge base for later.
When you learn something worth keeping, store it in your knowledge base.
When you are asked what you know, search your knowledge base and answer from it."""


async def research_and_store(topic: str) -> str:
    """Two servers on one agent: search the web, keep what is worth keeping.

    Nested context managers spawn two child processes and tear both down
    cleanly. max_turns=20 raises the default turn budget because this task is a
    loop: search, judge, store, repeat.
    """
    async with MCPServerStdio(
        params=tavily_params(), client_session_timeout_seconds=60, tool_filter=SEARCH_ONLY
    ) as search_server:
        async with MCPServerStdio(
            params=vectorstore_params(), client_session_timeout_seconds=120
        ) as vector_server:
            agent = Agent(
                name="researcher",
                instructions=RESEARCH_INSTRUCTIONS,
                model=MODEL,
                mcp_servers=[search_server, vector_server],
            )
            with trace("research and store"):
                result = await Runner.run(
                    agent,
                    f"Research the latest news on {topic} and store the key facts in your knowledge base.",
                    max_turns=20,
                )
    print(result.final_output)
    return result.final_output


async def recall_from_knowledge_base(topic: str) -> str:
    """Only the vector store. No Tavily. Anything it says is retrieval."""
    async with MCPServerStdio(
        params=vectorstore_params(), client_session_timeout_seconds=120
    ) as vector_server:
        agent = Agent(
            name="researcher",
            instructions=RESEARCH_INSTRUCTIONS,
            model=MODEL,
            mcp_servers=[vector_server],
        )
        with trace("retrieve"):
            result = await Runner.run(agent, f"Based on your knowledge base, what's the latest on {topic}?")
    print(result.final_output)
    return result.final_output


# ═══════════════════════════════════════════════════════════════════════════════
# PART 4 — Integration with a live service
# ═══════════════════════════════════════════════════════════════════════════════


async def market(question: str | None = None) -> str:
    """Ask a market-data question through whichever market server is configured.

    Massive's server is a good example of progressive disclosure: instead of one
    tool per API endpoint, it gives the agent search_endpoints to explore the API
    and call_api to invoke what it found. Two tools instead of twenty keeps the
    context small and the choice unambiguous.
    """
    question = question or "What was the most recent price that Apple (AAPL) traded at?"
    instructions = "You answer questions about the stock market."
    async with MCPServerStdio(params=market_params(), client_session_timeout_seconds=120) as mcp_server:
        agent = Agent(name="agent", instructions=instructions, model=MODEL, mcp_servers=[mcp_server])
        with trace("conversation"):
            result = await Runner.run(agent, question)
    print(result.final_output)
    return result.final_output


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════


async def run_all() -> None:
    """The whole lab, in order, the way the notebook runs it."""
    banner = lambda title: print(f"\n{'=' * 79}\n{title}\n{'=' * 79}")

    banner("Part 0: tools offered by each MCP server")
    await list_all_tools()

    banner("Part 1a: writing to long-term memory")
    await memory_write()

    banner("Part 1b: reading it back in a fresh conversation")
    await memory_read()

    banner("Part 2: web search with Tavily")
    await web_search("Amazon stock price")

    banner("Part 3a: agentic RAG — research and store")
    await research_and_store("Nvidia")

    banner("Part 3b: agentic RAG — retrieve, with no web access")
    await recall_from_knowledge_base("Nvidia")

    banner("Part 4: market data integration")
    await market()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lab 3 — context engineering with MCP servers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tools", help="list the tools every server advertises")
    sub.add_parser("memory-write", help="part 1: store facts in the knowledge graph")
    sub.add_parser("memory-read", help="part 1: recall them in a fresh conversation")

    p_search = sub.add_parser("search", help="part 2: research a topic on the web")
    p_search.add_argument("topic", nargs="?", default="Amazon stock price")

    p_research = sub.add_parser("research", help="part 3: research a topic and store the facts")
    p_research.add_argument("topic", nargs="?", default="Nvidia")

    p_recall = sub.add_parser("recall", help="part 3: answer from the vector store alone")
    p_recall.add_argument("topic", nargs="?", default="Nvidia")

    p_market = sub.add_parser("market", help="part 4: ask a market data question")
    p_market.add_argument("question", nargs="?", default=None)

    sub.add_parser("all", help="run the entire lab end to end")

    args = parser.parse_args()

    # Order matters: patch stdio before any server is spawned, configure the LLM
    # before any agent is constructed.
    patch_windows_stdio()
    configure_llm()

    commands = {
        "tools": list_all_tools,
        "memory-write": memory_write,
        "memory-read": memory_read,
        "search": lambda: web_search(args.topic),
        "research": lambda: research_and_store(args.topic),
        "recall": lambda: recall_from_knowledge_base(args.topic),
        "market": lambda: market(args.question),
        "all": run_all,
    }

    try:
        asyncio.run(commands[args.command]())
    except RuntimeError as exc:
        # Raised by tavily_params() when the key is missing, among other things.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    print("\nTraces: https://platform.openai.com/traces")


if __name__ == "__main__":
    main()
