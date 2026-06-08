# accounts_client.py — A custom MCP Client for talking to our accounts server
#
# WHAT IS THIS FILE?
# A "client" is a program that connects to a "server" and asks it to do things.
# This file creates a client that can:
#   1. Connect to our accounts_server.py
#   2. Ask "what tools do you have?"
#   3. Call those tools (like "get_balance" or "buy_shares")
#   4. Read resources (like account reports)
#
# DO I NEED THIS?
# Honestly, NO — for most use cases. The OpenAI Agents SDK (the "agents" library)
# does all of this automatically when you pass mcp_servers=[...] to an Agent.
# This file exists for two reasons:
#   1. LEARNING: to understand what happens "under the hood"
#   2. RESOURCES: the SDK only auto-handles tools, NOT resources.
#      If you want to read MCP resources, you still need a custom client.

import mcp
# The official MCP Python library from Anthropic.
# It provides classes for creating clients and sessions.

from mcp.client.stdio import stdio_client
# stdio_client is a helper that spawns a server process and connects to it
# through standard input/output streams (like two programs talking via text).

from mcp import StdioServerParameters
# A data class that describes HOW to launch the server.
# It's like a recipe: "run this command with these arguments."

from agents import FunctionTool
# FunctionTool is from OpenAI's Agents SDK.
# It's the format that the SDK expects tools to be in.
# We need to convert MCP tools into FunctionTools.

import json
# json lets us convert between JSON strings and Python dicts.
# When the AI calls a tool, it sends arguments as a JSON string like '{"name": "mo"}'.
# We need to convert that string into an actual Python dictionary.

# --- SERVER PARAMETERS ---
# This tells the client how to launch our MCP server.
# It's the same as typing "uv run accounts_server.py" in a terminal.
# "uv" is a Python package runner (like pip but faster).
params = StdioServerParameters(
    command="uv",                    # The program to run
    args=["run", "accounts_server.py"],  # Arguments passed to that program
    env=None                         # None = use current environment variables
)


async def list_accounts_tools():
    """
    Connect to the server and ask: "What tools do you offer?"
    
    Here's what happens step by step:
    1. stdio_client(params) launches accounts_server.py as a child process
    2. It gives us two streams: one to send messages, one to receive
    3. We create a ClientSession (like opening a phone call)
    4. We "initialize" (like saying hello — required handshake)
    5. We ask for the list of tools
    6. When we exit the "async with" blocks, everything is cleaned up
    """
    async with stdio_client(params) as streams:
        # "async with" is like "with" but for things that take time (network/IO).
        # When this block ends, the server process is shut down automatically.
        
        async with mcp.ClientSession(*streams) as session:
            # *streams unpacks the tuple into separate arguments (read_stream, write_stream)
            # ClientSession wraps the raw streams into a proper MCP conversation
            
            await session.initialize()
            # "await" means "wait for this to finish before continuing"
            # initialize() is the MCP handshake — client and server agree on capabilities
            
            tools_result = await session.list_tools()
            # Ask the server: "what tools do you have?"
            # The server responds with names, descriptions, and parameter schemas
            
            return tools_result.tools
            # Return just the list of Tool objects


async def call_accounts_tool(tool_name, tool_args):
    """
    Connect to the server and run a specific tool.
    
    For example: call_accounts_tool("get_balance", {"name": "mo"})
    This would ask the server to run the get_balance function with name="mo".
    
    Note: Each call spawns a NEW server process. This is simple but slow.
    The OpenAI Agents SDK keeps the connection open (more efficient).
    """
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, tool_args)
            # call_tool sends: "please execute this tool with these arguments"
            # The server runs the function and sends back the result
            return result


async def read_accounts_resource(name):
    """
    Read an account resource from the server.
    
    Resources are READ-ONLY data — like looking at a report.
    They use URL-like addresses (URIs) to identify what you want.
    
    Example: read_accounts_resource("mo") reads the URI:
    "accounts://accounts_server/mo"
    
    IMPORTANT: This is the main reason you'd write a custom client!
    The OpenAI Agents SDK does NOT support reading resources automatically.
    If you need resources, you need this kind of code.
    """
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            # read_resource takes the full URI (address) of the resource
            result = await session.read_resource(f"accounts://accounts_server/{name}")
            # f"..." is an f-string — the {name} gets replaced with the actual name
            
            # Resources can return multiple pieces of content.
            # We just want the first one, as text.
            return result.contents[0].text


async def read_strategy_resource(name):
    """
    Read just the investment strategy for an account.
    Uses a different URI: "accounts://strategy/{name}"
    """
    async with stdio_client(params) as streams:
        async with mcp.ClientSession(*streams) as session:
            await session.initialize()
            result = await session.read_resource(f"accounts://strategy/{name}")
            return result.contents[0].text


async def get_accounts_tools_openai():
    """
    Convert MCP tools into OpenAI Agents SDK format (FunctionTool objects).
    
    WHY IS THIS NEEDED?
    MCP and OpenAI use slightly different formats to describe tools.
    It's like having instructions in French (MCP) and needing them in English (OpenAI).
    This function translates between the two.
    
    After this conversion, you can pass the tools directly to an Agent:
        agent = Agent(name="my_agent", tools=openai_tools)
    
    (Instead of using mcp_servers=[...] which does this automatically.)
    """
    openai_tools = []  # We'll build up a list of converted tools
    
    for tool in await list_accounts_tools():
        # Loop through each MCP tool that the server offers
        
        # OpenAI requires this extra field in the schema.
        # It means "don't accept any parameters I haven't explicitly defined."
        schema = {**tool.inputSchema, "additionalProperties": False}
        # {**dict} is "dictionary unpacking" — copies all key-value pairs into a new dict

        openai_tool = FunctionTool(
            name=tool.name,              # e.g., "get_balance"
            description=tool.description, # e.g., "Get the cash balance..."
            params_json_schema=schema,   # The parameter definitions
            
            # on_invoke_tool = "what to do when the AI calls this tool"
            # It's a function that will be called with the AI's arguments.
            #
            # TRICKY PYTHON BIT: lambda captures variables by reference.
            # Without "toolname=tool.name", ALL lambdas would use the LAST tool's name.
            # By writing "toolname=tool.name", we capture the CURRENT value.
            # This is a common Python gotcha with closures in loops.
            on_invoke_tool=lambda ctx, args, toolname=tool.name: call_accounts_tool(
                toolname,        # Which tool to call on the MCP server
                json.loads(args) # Convert JSON string to Python dict
                # json.loads('{"name": "mo"}') → {"name": "mo"}
            )
        )
        openai_tools.append(openai_tool)  # Add to our list
    
    return openai_tools
