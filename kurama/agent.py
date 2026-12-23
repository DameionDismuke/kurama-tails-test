
from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool

from .config import MODEL
from .instructions import INSTRUCTIONS

from .specialists.squad_agent import squad_agent
from .specialists.strategy_agent import strategy_agent


root_agent = Agent(
    name="kurama",
    model=MODEL,
    description="Shinobi mission control supervisor.",
    instruction=INSTRUCTIONS,
    tools=[
        AgentTool(agent=squad_agent),
        AgentTool(agent=strategy_agent)
    ]
)
