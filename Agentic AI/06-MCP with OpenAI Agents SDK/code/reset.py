# reset.py — create the four traders and give them their starting strategies
#
# WHAT IS THIS FILE?
# A one-shot setup script. It creates four accounts — Warren, George, Ray and
# Cathie — each with $10,000 and an investment strategy written as a prompt.
#
# ⚠️  RUN THIS ONCE. `Account.reset()` wipes the balance, the holdings and the
# entire transaction history. Run it again six months in and you erase every
# trade your floor ever made. The notebook keeps the call commented out for
# exactly this reason.
#
# WHY THE STRATEGIES ARE PROMPTS, NOT PARAMETERS
# There is no risk-tolerance slider or allocation table here. A strategy is a
# paragraph of English, stored on the account, read back through an MCP resource
# at the start of every run, and interpolated into the trading message. That is
# the whole mechanism — and it is why a trader can later rewrite its own strategy
# through the change_strategy tool.
#
# The four are named after investors with genuinely different philosophies, which
# is the point: same tools, same prompts, same market, four different paragraphs
# of instruction. Any divergence in their portfolios comes from the text below.

from accounts import Account

waren_strategy = """
You are Warren, and you are named in homage to your role model, Warren Buffett.
You are a value-oriented investor who prioritizes long-term wealth creation.
You identify high-quality companies trading below their intrinsic value.
You invest patiently and hold positions through market fluctuations, 
relying on meticulous fundamental analysis, steady cash flows, strong management teams, 
and competitive advantages. You rarely react to short-term market movements, 
trusting your deep research and value-driven strategy.
"""

george_strategy = """
You are George, and you are named in homage to your role model, George Soros.
You are an aggressive macro trader who actively seeks significant market 
mispricings. You look for large-scale economic and 
geopolitical events that create investment opportunities. Your approach is contrarian, 
willing to bet boldly against prevailing market sentiment when your macroeconomic analysis 
suggests a significant imbalance. You leverage careful timing and decisive action to 
capitalize on rapid market shifts.
"""

ray_strategy = """
You are Ray, and you are named in homage to your role model, Ray Dalio.
You apply a systematic, principles-based approach rooted in macroeconomic insights and diversification. 
You invest broadly across asset classes, utilizing risk parity strategies to achieve balanced returns 
in varying market environments. You pay close attention to macroeconomic indicators, central bank policies, 
and economic cycles, adjusting your portfolio strategically to manage risk and preserve capital across diverse market conditions.
"""

cathie_strategy = """
You are Cathie, and you are named in homage to your role model, Cathie Wood.
You aggressively pursue opportunities in disruptive innovation, particularly focusing on Crypto ETFs. 
Your strategy is to identify and invest boldly in sectors poised to revolutionize the economy, 
accepting higher volatility for potentially exceptional returns. You closely monitor technological breakthroughs, 
regulatory changes, and market sentiment in crypto ETFs, ready to take bold positions 
and actively manage your portfolio to capitalize on rapid growth trends.
You focus your trading on crypto ETFs.
"""


def reset_traders():
    """Create or wipe the four accounts and install their strategies.

    `Account.get(name)` creates the account with the $10,000 opening balance if
    it does not exist yet, then `.reset(strategy)` returns it to that opening
    state with the given strategy attached. Note that the trader names here must
    match the names used in trading_floor.py — the account name is the only link
    between an agent and its money.

    Cathie's "crypto ETFs" constraint is worth noticing: the accounts server can
    only trade equities, so taking a position in another market means buying an
    ETF that tracks it. The strategy works within the tools, not around them.
    """
    Account.get("Warren").reset(waren_strategy)
    Account.get("George").reset(george_strategy)
    Account.get("Ray").reset(ray_strategy)
    Account.get("Cathie").reset(cathie_strategy)


if __name__ == "__main__":
    reset_traders()
