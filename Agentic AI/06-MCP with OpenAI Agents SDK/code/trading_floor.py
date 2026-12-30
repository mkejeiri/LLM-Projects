# trading_floor.py — the engine: four traders, running on a timer, forever
#
# WHAT IS THIS FILE?
# The whole orchestration layer of the capstone, and it is deliberately tiny. No
# prompts, no tools, no agents of its own — just "run all four traders, wait,
# repeat".
#
# WHY THERE IS SO LITTLE CODE HERE
# This is orchestration by code, the counterpart to the LLM orchestration inside
# traders.py. The schedule is fixed and known: four traders, every N minutes, in
# parallel. An LLM deciding which trader goes next would be slower, costlier and
# less reliable, and would decide nothing we had not already decided. Autonomy
# belongs where the judgement is — picking trades — not where the loop is.
#
# HOW TO RUN IT
#   uv run -m trading_floor          # or: uv run trading_floor.py
#
# Run it alongside the dashboard (`uv run app.py`) in a second terminal, and
# watch the traders work.
#
# ⚠️  WATCH YOUR API USAGE. This loops indefinitely and each pass is four agents
# doing real research across six MCP servers. Stop it when you have seen enough.

import asyncio
import os
from typing import List

from dotenv import load_dotenv

from agents import add_trace_processor
from market import is_market_open
from tracers import LogTracer
from traders import Trader

load_dotenv(override=True)

# ── Settings, all optional, all from .env ─────────────────────────────────────
# How often the whole team runs. 60 minutes is a sane default; drop it to 5 while
# you are watching the dashboard, and remember to put it back.
RUN_EVERY_N_MINUTES = int(os.getenv("RUN_EVERY_N_MINUTES", "60"))

# Out of hours the market data barely moves, so by default the floor idles. Set
# this true to keep trading on a Saturday — useful for a demo, and the reason the
# transcript's run happened at all.
RUN_EVEN_WHEN_MARKET_IS_CLOSED = (
    os.getenv("RUN_EVEN_WHEN_MARKET_IS_CLOSED", "false").strip().lower() == "true"
)

# False: all four traders run the same model, so differences in behaviour come
# only from their strategies. True: each gets a different model, which is a more
# interesting race but confounds the comparison.
USE_MANY_MODELS = os.getenv("USE_MANY_MODELS", "false").strip().lower() == "true"

# Account names — these must match the names reset.py created, because the name
# is the only link between an agent and its money.
names = ["Warren", "George", "Ray", "Cathie"]
# Display surnames for the dashboard, one word each, describing the strategy.
lastnames = ["Patience", "Bold", "Systematic", "Crypto"]

if USE_MANY_MODELS:
    # OpenRouter slugs ("provider/model"), so one key reaches all four. Check
    # openrouter.ai/models for current names — provider catalogues change often,
    # and a stale slug fails at the first LLM call.
    model_names = [
        "openai/gpt-5.5",
        "deepseek/deepseek-v4",
        "google/gemini-3.5-flash",
        "x-ai/grok-4.3",
    ]
    short_model_names = ["GPT-5.5", "DeepSeek V4", "Gemini 3.5 Flash", "Grok 4.3"]
else:
    model_names = ["openai/gpt-5.4-mini"] * 4
    short_model_names = ["GPT-5.4 mini"] * 4


def create_traders() -> List[Trader]:
    """Build the four Trader objects. Cheap: no agents, no servers yet.

    A Trader holds a name, a model and the do_trade flag. The agent and its six
    MCP servers are constructed and torn down inside each run(), so nothing
    persists between passes except the account in SQLite and the researcher's
    knowledge graph.
    """
    traders = []
    for name, lastname, model_name in zip(names, lastnames, model_names):
        traders.append(Trader(name, lastname, model_name))
    return traders


async def run_every_n_minutes():
    """The engine loop.

    `add_trace_processor(LogTracer())` is registered once for the process, not
    once per trader: it is a global sink, and every trace from here on is
    mirrored into our database for the dashboard.

    `asyncio.gather` runs all four traders concurrently rather than in sequence.
    Each of them starts six MCP servers and may call its researcher, so a pass is
    roughly twenty-four child processes alive at once — which is why this is
    worth knowing before you set RUN_EVERY_N_MINUTES to 1.

    Trader.run() never raises (it catches and prints), so one trader failing
    cannot break gather and stop the floor.
    """
    add_trace_processor(LogTracer())
    traders = create_traders()
    while True:
        if RUN_EVEN_WHEN_MARKET_IS_CLOSED or is_market_open():
            await asyncio.gather(*[trader.run() for trader in traders])
        else:
            print("Market is closed, skipping run")
        # Sleeps AFTER the run, so startup is immediate rather than an hour away.
        # Note the interval is measured between the END of one pass and the start
        # of the next, not on a fixed wall-clock schedule.
        await asyncio.sleep(RUN_EVERY_N_MINUTES * 60)


if __name__ == "__main__":
    print(f"Starting scheduler to run every {RUN_EVERY_N_MINUTES} minutes")
    asyncio.run(run_every_n_minutes())
