import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
        env=os.environ.copy()
    )

    async with stdio_client(params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print("\nDISCOVERED MCP TOOLS:")

            for tool in tools.tools:
                print(tool.name)
                print(tool.input_schema)

            request = (
                " ".join(sys.argv[1:])
                or "Find an available shinobi with medical skills."
            )

            result = await session.call_tool(
                "kurama",
                arguments={"request": request}
            )

            print("\nKURAMA RESPONSE:")

            for content in result.content:
                if content.type == "text":
                    print(content.text)


if __name__ == "__main__":
    asyncio.run(main())
