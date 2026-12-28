from dotenv import load_dotenv

load_dotenv("kurama/.env")

from google.adk.tools.mcp_tool import to_mcp_server

from kurama.agent import root_agent
from kurama.mcp_tools import register_tools


server = to_mcp_server(root_agent)

register_tools(server)


if __name__ == "__main__":
    server.run(transport="stdio")
