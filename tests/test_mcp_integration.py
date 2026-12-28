import asyncio
import os
import sys
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parents[1]


class TestMCPIntegration(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        folder = TemporaryDirectory()

        self.addCleanup(folder.cleanup)

        self.db_path = str(
            Path(folder.name) / "test.db"
        )

    @asynccontextmanager
    async def connect(self):

        params = StdioServerParameters(
            command=sys.executable,
            args=[str(ROOT / "mcp_server.py")],
            cwd=str(ROOT),
            env={
                **os.environ,
                "KURAMA_PROVIDER": "gemini",
                "GOOGLE_GENAI_USE_VERTEXAI": "FALSE",
                "KURAMA_MISSION_DB": self.db_path
            }
        )

        async with asyncio.timeout(60):

            async with stdio_client(params) as (read, write):

                async with ClientSession(
                    read,
                    write
                ) as session:

                    await session.initialize()

                    await session.list_tools()

                    yield session

    async def invoke(
        self,
        session,
        tool_name,
        arguments=None
    ):

        result = await session.call_tool(
            tool_name,
            arguments=arguments or {}
        )

        self.assertFalse(
            result.is_error,
            str(result.content)
        )

        self.assertIsNotNone(
            result.structured_content
        )

        return result.structured_content

    async def test_tool_discovery(self):

        async with self.connect() as session:

            discovered = await session.list_tools()

            names = {
                tool.name
                for tool in discovered.tools
            }

            self.assertEqual(names, {
                "kurama",
                "find_shinobi",
                "get_available_shinobi",
                "build_squad",
                "search_knowledge",
                "search_mission_history",
                "get_mission",
                "plan_mission"
            })

    async def test_find_shinobi(self):

        async with self.connect() as session:

            result = await self.invoke(
                session,
                "find_shinobi",
                {"skill": "medical support"}
            )

            self.assertEqual(result["count"], 1)

            self.assertEqual(
                result["shinobi"][0]["name"],
                "Sakura"
            )

    async def test_available_roster(self):

        async with self.connect() as session:

            result = await self.invoke(
                session,
                "get_available_shinobi"
            )

            self.assertEqual(result["count"], 5)

    async def test_squad_optimization(self):

        async with self.connect() as session:

            result = await self.invoke(
                session,
                "build_squad",
                {
                    "required_skills": [
                        "medical",
                        "stealth",
                        "strategy"
                    ],
                    "squad_size": 3
                }
            )

            self.assertTrue(
                result["validation_passed"]
            )

            self.assertEqual(
                result["actual_size"],
                3
            )

            names = {
                ninja["name"]
                for ninja in result["selected_squad"]
            }

            self.assertEqual(
                names,
                {"Shikamaru", "Sakura", "Sai"}
            )

    async def test_knowledge_retrieval(self):

        async with self.connect() as session:

            result = await self.invoke(
                session,
                "search_knowledge",
                {
                    "objective": "Rescue Kazekage Gaara",
                    "required_skills": ["medical"],
                    "mode": "lexical",
                    "limit": 1
                }
            )

            self.assertEqual(result["count"], 1)

            self.assertEqual(
                result["missions"][0]["mission_id"],
                "CANON-003"
            )

    async def test_mission_memory_roundtrip(self):

        async with self.connect() as session:

            mission = await self.invoke(
                session,
                "plan_mission",
                {
                    "objective": "Test evacuation",
                    "required_skills": [
                        "medical",
                        "teleportation"
                    ],
                    "save": True,
                    "mode": "none"
                }
            )

            self.assertEqual(
                mission["status"],
                "needs_review"
            )

            self.assertIsNone(mission["strategy"])

            self.assertIn(
                "strategy_skipped",
                mission["execution_trace"]
            )

            mission_id = mission["mission_id"]

        # Start a new server process to verify persistence.

        async with self.connect() as session:

            restored = await self.invoke(
                session,
                "get_mission",
                {"mission_id": mission_id}
            )

            self.assertTrue(restored["found"])

            self.assertEqual(
                restored["mission"]["mission_id"],
                mission_id
            )

            history = await self.invoke(
                session,
                "search_mission_history",
                {
                    "required_skills": ["medical"]
                }
            )

            self.assertEqual(history["count"], 1)

            self.assertEqual(
                history["missions"][0]["mission_id"],
                mission_id
            )


if __name__ == "__main__":
    unittest.main()
