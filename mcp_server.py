from dotenv import load_dotenv

load_dotenv("kurama/.env")

from google.adk.tools.mcp_tool import to_mcp_server
from kurama.agent import root_agent

server = to_mcp_server(root_agent)

if __name__ == "__main__":
    server.run(transport="stdio")
