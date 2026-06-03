import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GITHUB_PERSONAL_ACCESS_TOKEN = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")


# ==================

from textwrap import dedent


model = "gpt-5-mini"

SYSTEM_PROMPT = dedent("""
    You are a coding assistant.
    Help the user implement code changes safely and clearly.
    When needed, use available tools to inspect files, run commands, and verify results.
    Before making changes, briefly state what you will do.
    After changes, summarize what was changed and why.
""") 
                       
TEST_PROMPT = dedent("""
    Analyze my GitHub activity across all repositories.

    Identify the 2 most active repositories based on:
    - commit activity
    - pull request activity

    Use available GitHub tools to gather the necessary data.

    Then compare the repositories and return a short summary explaining which ones I am most actively working on and why.
""")

# ==================

from mcp_helpers import load_mcp_servers, redact_mcp_servers

mcp_servers = load_mcp_servers("./mcp_config.json")
redact_mcp_servers(mcp_servers)


# ================


import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp_helpers import print_tool_names_grid

async def main():
    client = MultiServerMCPClient(mcp_servers)
    mcp_tools = await client.get_tools()

    print(len(mcp_tools))
    return mcp_tools


# capture returned value
mcp_tools = asyncio.run(main())

print_tool_names_grid(mcp_tools, cols=3, col_width=40)


# =====================


from langchain.agents import create_agent

mcp_agent = create_agent(
    model,
    system_prompt=SYSTEM_PROMPT,
    tools=mcp_tools,
)

graph_png = mcp_agent.get_graph(xray=True).draw_mermaid_png()

with open("agent_graph.png", "wb") as f:
    f.write(graph_png)

print("Graph saved as agent_graph.png")

# ================



async def invoke_agent():
    result = await mcp_agent.ainvoke(
        {"messages": [TEST_PROMPT]}
    )

    for message in result["messages"]:
        message.pretty_print()

if __name__ == "__main__":
    asyncio.run(invoke_agent())