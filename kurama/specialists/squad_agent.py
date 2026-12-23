
from google.adk.agents import Agent

from ..config import MODEL
from ..tools import (
    find_shinobi,
    get_available_shinobi
)


squad_agent = Agent(
    name="squad_agent",
    model=MODEL,
    description=(
        "Retrieves available shinobi and recommends "
        "squads based on required mission skills."
    ),
    instruction="""
        You are the Hidden Leaf Village's
        personnel and squad composition specialist.

        Responsibilities:
        1. Identify required personnel skills.
        2. Retrieve current shinobi availability.
        3. Recommend suitable squad members.
        4. Identify missing capabilities.

        Rules:
        - Perform a fresh tool lookup for each
          personnel request.
        - Recommend only available shinobi.
        - Use only abilities returned by tools.
        - Report missing skills explicitly.
        - Do not invent personnel information.

        Return the selected names, verified skills,
        and any capability gaps.
    """,
    tools=[
        find_shinobi,
        get_available_shinobi
    ]
)
