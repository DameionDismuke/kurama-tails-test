import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from kurama.mission_state import (
    MissionRequest,
    MissionState
)

from kurama.mission_store import MissionStore
from kurama.mission_workflow import plan_mission


class TestMissionState(
    unittest.IsolatedAsyncioTestCase
):

    async def test_invalid_squad_size(self):

        with self.assertRaises(ValidationError):

            await plan_mission(
                "Rescue mission",
                ["medical"],
                -1
            )

    def test_empty_objective(self):

        with self.assertRaises(ValidationError):

            MissionRequest(
                objective=" ",
                required_skills=["medical"]
            )

    async def test_persistent_memory(self):

        result = await plan_mission(
            "Test mission",
            ["teleportation"],
            3
        )

        state = MissionState.model_validate(
            result
        )

        with TemporaryDirectory() as folder:

            path = str(
                Path(folder) / "test.db"
            )

            store = MissionStore(path)

            store.save(state)

            new_store = MissionStore(path)

            restored = new_store.get(
                state.mission_id
            )

            self.assertIsNotNone(restored)

            self.assertEqual(
                restored.model_dump(),
                state.model_dump()
            )

    async def test_recent_missions(self):

        first = MissionState.model_validate(
            await plan_mission(
                "First mission",
                ["teleportation"]
            )
        )

        second = MissionState.model_validate(
            await plan_mission(
                "Second mission",
                ["teleportation"]
            )
        )

        with TemporaryDirectory() as folder:

            path = str(
                Path(folder) / "test.db"
            )

            store = MissionStore(path)

            store.save(first)
            store.save(second)

            history = store.recent(limit=1)

            self.assertEqual(len(history), 1)

            self.assertEqual(
                history[0].mission_id,
                second.mission_id
            )


if __name__ == "__main__":
    unittest.main()
