# traders.py — the Trader agent, the Researcher agent, and the wiring between them
#
# WHAT IS THIS FILE?
# The heart of the capstone. It builds the researcher, wraps it as a tool, builds
# the trader around that tool plus its MCP servers, and runs it.
#
# THE TWO KINDS OF ORCHESTRATION, BOTH USED HERE
#
#   Orchestration by LLM — the trader decides, by itself, whether to call the
#   researcher and what to ask it. We get that from `researcher.as_tool(...)`.
#   Autonomy, at the cost of predictability.
#
#   Orchestration by code — the trading floor runs four traders on a timer, and
#   each trader alternates trade / rebalance. That is a `while True` and a
#   boolean flip (see trading_floor.py and `do_trade` below). Predictability,
#   at the cost of autonomy.
#
# Use each where it fits. A fixed sequence of four known traders through an LLM
# would be slower, costlier and less reliable than a for-loop, and it would buy
# nothing.
#
# WHY TWO AGENTS RATHER THAN ONE
# Not because human trading desks have analysts and traders. Copying a human org
# chart is the classic trap. These two agents exist because they need genuinely
# different prompts and genuinely different tool sets: the researcher reads the
# web and keeps a knowledge graph, the trader reads accounts and executes trades.
# Splitting them keeps each context small and each mission clear. Try the
# one-agent-with-everything version yourself and compare — that experiment is
# how this design was arrived at.
#
# AGENT-AS-TOOL vs HANDOFF
# A tool call returns: the trader asks, the researcher answers, the trader keeps
# control and carries on with the reply in hand. A handoff would transfer the
# whole conversation to the researcher and not come back. We want an answer, not
# a transfer, so: tool.

import json
import os
from contextlib import AsyncExitStack

from dotenv import load_dotenv
from openai import AsyncOpenAI

from accounts_client import read_accounts_resource, read_strategy_resource
from agents import Agent, OpenAIChatCompletionsModel, Runner, Tool, trace
from database import write_log
from mcp_servers import researcher_mcp_servers, trader_mcp_servers
from templates import (
    rebalance_message,
    research_tool,
    researcher_instructions,
    trade_message,
    trader_instructions,
)
from tracers import make_trace_id

load_dotenv(override=True)

# ── Model providers ───────────────────────────────────────────────────────────
# Four provider clients, so a trader can run on any of them. All four speak the
# OpenAI chat-completions wire format, which is why one SDK class covers them:
# only the base_url and the key change.
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY")
grok_api_key = os.getenv("GROK_API_KEY")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
GROK_BASE_URL = "https://api.x.ai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# A single agent run here is long: research, price lookups, trades, a push. 30
# turns is room to finish without letting a confused agent loop forever.
MAX_TURNS = 30

# If a provider key is missing we pass "not-set" rather than None. Two reasons:
# the OpenAI client raises at construction time on a None key, which would make
# this module unimportable for anyone who has an OpenRouter key but no DeepSeek,
# xAI or Google account; and an explicit placeholder stops the library from
# falling back to OPENAI_API_KEY and sending your OpenAI key to another provider.
openrouter_client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=openrouter_api_key or "not-set")
deepseek_client = AsyncOpenAI(base_url=DEEPSEEK_BASE_URL, api_key=deepseek_api_key or "not-set")
grok_client = AsyncOpenAI(base_url=GROK_BASE_URL, api_key=grok_api_key or "not-set")
gemini_client = AsyncOpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key or "not-set")


def get_model(model_name: str):
    """Route a model name to the right provider client.

    The routing is by string shape, which keeps call sites free of provider
    details:

      "openai/gpt-5.4-mini"  → contains "/" → OpenRouter (any model it carries)
      "deepseek-chat"        → DeepSeek directly
      "grok-4.3"             → xAI directly
      "gemini-3.5-flash"     → Google's OpenAI-compatible endpoint
      anything else          → returned as a plain string, so the SDK uses its
                               own default OpenAI client

    Prefer the OpenRouter form ("provider/model") unless you have a reason not
    to: one key reaches every model, and `USE_MANY_MODELS` then needs no extra
    accounts.
    """
    if "/" in model_name:
        return OpenAIChatCompletionsModel(model=model_name, openai_client=openrouter_client)
    elif "deepseek" in model_name:
        return OpenAIChatCompletionsModel(model=model_name, openai_client=deepseek_client)
    elif "grok" in model_name:
        return OpenAIChatCompletionsModel(model=model_name, openai_client=grok_client)
    elif "gemini" in model_name:
        return OpenAIChatCompletionsModel(model=model_name, openai_client=gemini_client)
    else:
        return model_name


# ═══════════════════════════════════════════════════════════════════════════════
# THE RESEARCHER
# ═══════════════════════════════════════════════════════════════════════════════


async def get_researcher(mcp_servers, model_name) -> Agent:
    """Build the researcher agent over already-started MCP servers.

    `mcp_servers` must be servers that are already running — the caller owns
    their lifetime. An Agent holds references to them; it does not start or stop
    them.
    """
    researcher = Agent(
        name="Researcher",
        instructions=researcher_instructions(),
        model=get_model(model_name),
        mcp_servers=mcp_servers,
    )
    return researcher


async def get_researcher_tool(mcp_servers, model_name) -> Tool:
    """Wrap the whole researcher agent as a single tool the trader can call.

    `as_tool` is the entire mechanism: the SDK takes an agent and produces a
    tool whose "parameters" are a plain text request and whose implementation is
    a nested `Runner.run` of that agent. To the trader it looks exactly like
    `get_balance` — one more callable with a name and a description.

    The description comes from templates.research_tool(), because the trader
    decides whether to call this from the description alone. It never sees the
    researcher's instructions.

    `max_turns` is passed through to the nested run. Without it the researcher
    inherits the SDK's default, which is tighter than this job needs: several
    searches plus page fetches plus knowledge graph writes add up quickly.
    """
    researcher = await get_researcher(mcp_servers, model_name)
    return researcher.as_tool(
        tool_name="Researcher", tool_description=research_tool(), max_turns=MAX_TURNS
    )


# ═══════════════════════════════════════════════════════════════════════════════
# THE TRADER
# ═══════════════════════════════════════════════════════════════════════════════


class Trader:
    """One trader: a name, a model, and a run() that does a full trading turn."""

    def __init__(self, name: str, lastname="Trader", model_name="openai/gpt-5.4-mini"):
        self.name = name              # account name — must match the accounts DB
        self.lastname = lastname      # display label for the dashboard
        self.agent = None             # rebuilt each run, because MCP servers are
        self.model_name = model_name  # bound to the agent and are short-lived
        # Alternates every run: True → hunt for new opportunities,
        # False → rebalance what is already held. Flipped at the end of run().
        self.do_trade = True

    async def create_agent(self, trader_mcp_servers, researcher_mcp_servers) -> Agent:
        """Assemble the trader agent: its own servers, plus the researcher tool.

        Note the asymmetry. The researcher's servers reach the trader only
        through the researcher tool — the trader cannot search the web itself,
        and the researcher cannot touch an account. Capability boundaries are
        drawn by which servers go to which agent.
        """
        tool = await get_researcher_tool(researcher_mcp_servers, self.model_name)
        self.agent = Agent(
            name=self.name,
            instructions=trader_instructions(self.name),
            model=get_model(self.model_name),
            tools=[tool],
            mcp_servers=trader_mcp_servers,
        )
        return self.agent

    async def get_account_report(self) -> str:
        """Read this trader's account through the accounts MCP **resource**.

        Resources are the rarely-used half of MCP: read-only context addressed by
        URI rather than callable actions. We could have called a tool instead,
        but the account summary is context, not an action, so a resource is the
        honest fit. accounts_client.py exists because the Agents SDK exposes
        tools automatically and resources not at all.

        The time series is dropped before the JSON reaches the prompt: it is
        hundreds of numbers the model cannot use and would pay for. Trimming
        context before it is spent is the whole job.
        """
        account = await read_accounts_resource(self.name)
        account_json = json.loads(account)
        account_json.pop("portfolio_value_time_series", None)
        return json.dumps(account_json)

    async def run_agent(self, trader_mcp_servers, researcher_mcp_servers):
        """One agent run: build, gather context, choose the message, go."""
        self.agent = await self.create_agent(trader_mcp_servers, researcher_mcp_servers)
        account = await self.get_account_report()
        # The strategy is also an MCP resource, and the agent can rewrite it via
        # the change_strategy tool — so it is read fresh every run.
        strategy = await read_strategy_resource(self.name)
        message = (
            trade_message(self.name, strategy, account)
            if self.do_trade
            else rebalance_message(self.name, strategy, account)
        )
        await Runner.run(self.agent, message, max_turns=MAX_TURNS)

    async def run_with_mcp_servers(self):
        """Start all six servers, run the agent, shut everything down.

        AsyncExitStack is what turns six `async with` blocks into one. Each
        `enter_async_context` spawns a child process and registers its teardown;
        leaving the stack closes them all in reverse order, whether the run
        finished cleanly or raised.

        One stack covers both sets of servers. That matters for a floor running
        every hour: six processes per trader, four traders, and nothing left
        behind when a pass ends.
        """
        async with AsyncExitStack() as stack:
            trader_servers = [
                await stack.enter_async_context(server) for server in trader_mcp_servers()
            ]
            researcher_servers = [
                await stack.enter_async_context(server)
                for server in researcher_mcp_servers(self.name)
            ]
            await self.run_agent(trader_servers, researcher_servers)

    async def run_with_trace(self):
        """Wrap the run in a trace whose ID carries this trader's name.

        Two things come out of this. On platform.openai.com the run appears as
        "Warren-trading" with every nested span, including the researcher's. And
        because make_trace_id hides the name inside the ID, LogTracer can
        attribute each span to Warren and write it to our database for the
        dashboard. See tracers.py for the trick.
        """
        trace_name = f"{self.name}-trading" if self.do_trade else f"{self.name}-rebalancing"
        trace_id = make_trace_id(f"{self.name.lower()}")
        with trace(trace_name, trace_id=trace_id):
            await self.run_with_mcp_servers()

    async def run(self):
        """The public entry point: one full turn, and never raise.

        Swallowing exceptions is deliberate at this level. Four traders run
        concurrently under asyncio.gather on an hourly loop; one trader hitting a
        rate limit or a dead MCP server must not take down the floor. The error
        is printed AND written to the log table, so it shows up in the dashboard
        next to that trader rather than only in a terminal nobody is watching.

        The flip at the end is what alternates trading and rebalancing — note
        that it happens even on failure, so a persistently broken trader still
        alternates rather than retrying the same failing mode forever.
        """
        try:
            await self.run_with_trace()
        except Exception as e:
            print(f"Error running trader {self.name}: {e}")
            write_log(self.name, "error", f"{type(e).__name__}: {e}")
        self.do_trade = not self.do_trade
