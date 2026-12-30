# push_server.py — a home-made MCP server that sends push notifications
#
# WHAT IS THIS FILE?
# The second server we wrote ourselves (accounts_server.py was the first). It
# exposes exactly one tool: send a short message to your phone via Pushover.
#
# WHY A TRADER NEEDS IT
# The trading floor runs unattended on a timer. Without notifications the only
# evidence a run happened is in the traces or the dashboard. With them, the last
# thing each trader does is summarize its activity to your phone — which is how
# you learn that Warren declined to trade today because of a thin cash balance,
# seconds after it decided so.
#
# SETUP (optional)
# Create a free account at https://pushover.net, install the app, then add to .env:
#   PUSHOVER_USER=<your user key>
#   PUSHOVER_TOKEN=<an application token you create>
# Without these the tool still "succeeds" — the HTTP POST just gets rejected by
# Pushover. Keep that in mind if notifications never arrive.

import os

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

load_dotenv(override=True)

pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_url = "https://api.pushover.net/1/messages.json"

mcp = FastMCP("push_server")


class PushModelArgs(BaseModel):
    """The tool's argument schema, declared as a Pydantic model.

    accounts_server.py used plain type hints on the function signature; this one
    uses a model instead. Both work — FastMCP turns either into the JSON schema
    the LLM sees. A model buys you Field(description=...), which puts
    per-argument documentation in front of the model, and it is the better
    choice as soon as a tool takes more than two or three arguments.
    """

    message: str = Field(description="A brief message to push")


@mcp.tool()
def push(args: PushModelArgs):
    """Send a push notification with this brief message"""
    # The docstring above is the tool description the LLM reads. Keep it short
    # and imperative: the model decides whether to call this from that one line.
    #
    # This tool is sync, not async. FastMCP accepts both. requests.post blocks,
    # which is fine for a single fast call to Pushover, though httpx with async
    # would be the better choice if this were on a hot path.
    print(f"Push: {args.message}")
    payload = {"user": pushover_user, "token": pushover_token, "message": args.message}
    requests.post(pushover_url, data=payload)
    # Always return something. The return value goes back to the LLM as the tool
    # result; returning None reads as a failure and invites a pointless retry.
    return "Push notification sent"


if __name__ == "__main__":
    # One wart to be aware of: the print() in push() writes to stdout, which is
    # also the MCP transport. Anything on stdout that is not protocol framing
    # risks corrupting the stream. It is inherited from the course code and has
    # not caused trouble in practice, but in your own servers send diagnostics to
    # stderr (print(..., file=sys.stderr)) instead.
    mcp.run(transport="stdio")
