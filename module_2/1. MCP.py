import asyncio
from pprint import pprint

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = init_chat_model(model="llama-3.3-70b-versatile", model_provider="groq")

async def get_kiwi_tools():
    client = MultiServerMCPClient(
        {
            "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com"
            }
        }
    )

    return await client.get_tools()

async def get_time_tools():
    client = MultiServerMCPClient(
        {
            "time": {
                "transport": "stdio",
                "command": "uvx",
                "args": [
                    "mcp-server-time",
                    "--local-timezone=Europe/Bucharest"
                ]
            }
        }
    )
    return await client.get_tools()


def run_time_check():
    time_tools = asyncio.run(get_time_tools())
    agent = create_agent(
        model=model,
        tools=time_tools
    )

    question = HumanMessage(content="What time is it?")
    response = asyncio.run(agent.ainvoke(
        {"messages": [question]}
    ))
    pprint(response)

async def run_kiwi_check():
    time_tools = await get_kiwi_tools()
    agent = create_agent(
        model=model,
        tools=time_tools,
        checkpointer=InMemorySaver(),
        system_prompt="You are a travel agent. No follow up questions."
    )

    question = HumanMessage(content="Give me the cheapest flight to Barcelona on July 1st 2026 from Cluj-Napoca?")
    config = {"configurable": {"thread_id": "1"}}

    response = await agent.ainvoke(
        {"messages": [question]},
        config,
    )

    pprint(response)

if __name__ == "__main__":
    asyncio.run(run_kiwi_check())
