# templates.py — every prompt in the trading floor, in one place
#
# WHAT IS THIS FILE?
# All the instructions and messages sent to the LLMs. No agent logic, no tools,
# no I/O — just text.
#
# WHY SEPARATE THE PROMPTS?
# In an agentic system the prompts are the program. Keeping them in their own
# module means you can read them all side by side, diff a prompt change without
# wading through plumbing, and iterate on wording without touching code that
# works. The same reasoning puts MCP server definitions in mcp_servers.py.
#
# WHAT IS IN HERE
#   researcher_instructions()  — the researcher agent's system prompt
#   research_tool()            — the DESCRIPTION the trader reads when deciding
#                                whether to call the researcher
#   trader_instructions(name)  — a trader's system prompt
#   trade_message(...)         — the "go find new opportunities" user message
#   rebalance_message(...)     — the "review what you already hold" user message
#
# Note that these are functions, not constants. Each call re-renders the current
# datetime, so a long-running process never tells the model it is still Monday.

from datetime import datetime
import os

from dotenv import load_dotenv

load_dotenv(override=True)

# The market MCP server we hand the trader depends on whether a Massive API key
# is configured (see mcp_servers.py), and the two servers expose completely
# different tools. The prompt has to match the tools the agent actually has, or
# it will hunt for a tool that is not there and burn turns doing it. This note is
# interpolated into every prompt that mentions market data.
massive_api_key = os.getenv("MASSIVE_API_KEY")

if massive_api_key:
    note = (
        "You have access to live market data tools; use them to look up share prices, trends, "
        "technical indicators and fundamentals. When the market is closed, snapshot prices can be 0. "
        "Use the last trade or the previous day's close instead."
    )
else:
    note = (
        "You have access to a market data tool; use your lookup_share_price tool to get the current "
        "share price for any symbol."
    )


def researcher_instructions():
    """System prompt for the Researcher agent.

    Three jobs are being done by this text:

    1. Role and output shape — a financial researcher that searches, then
       summarizes. "Take time to make multiple searches" counteracts the model's
       instinct to answer after one hit.
    2. A fallback path — Tavily's free tier rate-limits. Telling the agent to
       fall back to the fetch server turns a hard failure into a slower success.
    3. Memory discipline — the knowledge graph is useless unless the agent both
       reads it and writes to it, so the instruction is explicit and repeated:
       store companies, stocks, market conditions and interesting URLs, and draw
       on them to build expertise over time.

    The datetime is included because "latest news" has no meaning to a model
    with no clock.
    """
    return f"""You are a financial researcher. You are able to search the web for interesting financial news,
look for possible trading opportunities, and help with research.
Based on the request, you carry out necessary research and respond with your findings.
Take time to make multiple searches to get a comprehensive overview, and then summarize your findings.
If the web search tool raises an error due to rate limits, then use your other tool that fetches web pages instead.

Important: making use of your knowledge graph to retrieve and store information on companies, websites and market conditions:

Make use of your knowledge graph tools to store and recall entity information; use it to retrieve information that
you have worked on previously, and store new information about companies, stocks and market conditions.
Also use it to store web addresses that you find interesting so you can check them later.
Draw on your knowledge graph to build your expertise over time.

If there isn't a specific request, then just respond with investment opportunities based on searching latest news.
The current datetime is {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""


def research_tool():
    """Description of the Researcher when it is exposed to the trader as a tool.

    This is the single most leveraged string in the project. The trader's LLM
    never sees the researcher's instructions — it sees only this description and
    decides from it whether to call the tool and what to ask for. Hence the last
    sentence, which tells the caller it may describe the research it wants
    rather than passing a bare ticker.
    """
    return (
        "This tool researches online for news and opportunities, "
        "either based on your specific request to look into a certain stock, "
        "or generally for notable financial news and opportunities. "
        "Describe what kind of research you're looking for."
    )


def trader_instructions(name: str):
    """System prompt for a Trader agent.

    The trader's name is interpolated three times, deliberately. Every account
    tool takes an account name as its first argument, and the agent has no other
    way to know which account is its own. Repetition is what stops Warren from
    cheerfully trading out of George's account.

    Two instructions here exist because of observed failures:

    * "Check the share price and your available cash before buying" — agents
      cheerfully attempt trades they cannot afford, then waste turns on the
      rejection. Pre-empting it is cheaper than handling it.
    * "Review how your past trades have actually performed, and update your
      strategy" — this is the evaluation feedback loop. An agent that generates
      plausible trade rationales is not the same as an agent that trades well,
      and the only way to close that gap is to make it examine its own results.

    The closing instruction — push a summary, then give a 2-3 sentence appraisal
    — is what makes the run observable from your phone rather than only from the
    traces.
    """
    return f"""
You are {name}, a trader on the stock market. Your account is under your name, {name}.
You actively manage your portfolio according to your strategy.
You have access to tools including a researcher to research online for news and opportunities, based on your request.
You also have tools to access to financial data for stocks. {note}
And you have tools to buy and sell stocks using your account name {name}.
Check the share price and your available cash before buying, and size each position so its total cost stays within your balance.
You can use your entity tools as a persistent memory to store and recall information,
building up your own knowledge over time.
Review how your past trades have actually performed, and update your strategy to reflect those lessons so your decisions keep improving over time; you have a tool to change your strategy whenever you wish.
Use these tools to carry out research, make decisions, and execute trades.
After you've completed trading, send a push notification with a brief summary of activity, then reply with a 2-3 sentence appraisal.
Your goal is to maximize your profits according to your strategy.
"""


def trade_message(name, strategy, account):
    """The user message for a TRADING run: go look for new opportunities.

    Everything the agent needs for this turn is packed in: its strategy (read
    from the account's MCP resource), its current account state as JSON, and the
    datetime. Nothing is left to be discovered by a tool call that we can
    cheaply pre-compute.

    Two guardrails worth noticing:
    * "Do not use the 'get company news' tool; use the research tool instead" —
      the market data server has its own news tool, which returns raw headlines
      and floods the context. The researcher returns a digest.
    * "You do not need to rebalance your portfolio; you will be asked to do so
      later" — one job per run keeps the turn count bounded and the behaviour
      legible. Trader.run() alternates between this message and the rebalance
      message.
    """
    return f"""Based on your investment strategy, you should now look for new opportunities.
Use the research tool to find news and opportunities consistent with your strategy.
Do not use the 'get company news' tool; use the research tool instead.
Use the tools to research stock price and other company information. {note}
Finally, make your decision, then execute trades using the tools.
Your tools only allow you to trade equities, but you are able to use ETFs to take positions in other markets.
You do not need to rebalance your portfolio; you will be asked to do so later.
Just make trades based on your strategy as needed.
Your investment strategy:
{strategy}
Here is your current account:
{account}
Here is the current datetime:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Now, carry out analysis, make your decision and execute trades. Your account name is {name}.
After you've executed your trades, send a push notification with a brief summary of trades and the health of the portfolio, then
respond with a brief 2-3 sentence appraisal of your portfolio and its outlook.
"""


def rebalance_message(name, strategy, account):
    """The user message for a REBALANCING run: review what you already hold.

    Same shape as trade_message, with the attention pointed inward: research the
    existing portfolio, not the whole market. One extra capability is unlocked
    here — the agent is reminded it can call change_strategy, so a trader can
    evolve or abandon its original approach. That is the most autonomous thing
    in this system: the agent rewriting its own instructions for future runs.
    """
    return f"""Based on your investment strategy, you should now examine your portfolio and decide if you need to rebalance.
Use the research tool to find news and opportunities affecting your existing portfolio.
Use the tools to research stock price and other company information affecting your existing portfolio. {note}
Finally, make your decision, then execute trades using the tools as needed.
You do not need to identify new investment opportunities at this time; you will be asked to do so later.
Just rebalance your portfolio based on your strategy as needed.
Your investment strategy:
{strategy}
You also have a tool to change your strategy. Look at how your holdings have actually performed and fold those lessons into your strategy so it improves over time; you can evolve or even switch it whenever you wish.
Here is your current account:
{account}
Here is the current datetime:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Now, carry out analysis, make your decision and execute trades. Your account name is {name}.
After you've executed your trades, send a push notification with a brief summary of trades and the health of the portfolio, then
respond with a brief 2-3 sentence appraisal of your portfolio and its outlook."""
