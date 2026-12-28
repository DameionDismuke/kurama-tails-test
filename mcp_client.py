import asyncio
import argparse
import json
import os
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parent


async def main():

    parser = argparse.ArgumentParser(
        description="KURAMA MCP Client"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="Discover available MCP tools"
    )

    parser.add_argument(
        "--tool",
        default="kurama",
        help="Name of the MCP tool to invoke"
    )

    parser.add_argument(
        "--args",
        help="JSON arguments for the selected tool"
    )

    parser.add_argument(
        "request",
        nargs="*"
    )

    args = parser.parse_args()

    if args.args is not None:

        try:
            arguments = json.loads(args.args)
        except json.JSONDecodeError:
            parser.error("--args must contain valid JSON")

        if not isinstance(arguments, dict):
            parser.error("--args must be a JSON object")

    elif args.tool == "kurama":

        arguments = {
            "request": (
                " ".join(args.request)
                or "Find an available medical specialist."
            )
        }

    else:

        arguments = {}

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "mcp_server.py")],
        cwd=str(ROOT),
        env=os.environ.copy()
    )

    async with stdio_client(params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            discovered = await session.list_tools()

            print("\nDISCOVERED MCP TOOLS:")

            for tool in discovered.tools:

                print(f"- {tool.name}")

                if args.list:
                    print(
                        json.dumps(
                            tool.input_schema,
                            indent=2
                        )
                    )

            if args.list:
                return 0

            names = {
                tool.name
                for tool in discovered.tools
            }

            if args.tool not in names:
                parser.error("Unknown MCP tool")

            result = await session.call_tool(
                args.tool,
                arguments=arguments
            )

            print(f"\nRESPONSE FROM {args.tool}:")

            if result.structured_content is not None:

                print(
                    json.dumps(
                        result.structured_content,
                        indent=2,
                        ensure_ascii=False
                    )
                )

            else:

                for content in result.content:

                    if content.type == "text":
                        print(content.text)

            return 1 if result.is_error else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
