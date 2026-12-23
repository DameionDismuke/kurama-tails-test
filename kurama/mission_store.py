import sqlite3
import json

from pathlib import Path
from contextlib import closing

from .mission_state import MissionState


class MissionStore:

    def __init__(
        self,
        db_path: str = ".adk/missions.db"
    ):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with closing(
            sqlite3.connect(self.db_path)
        ) as connection, connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
            """)

    def save(self, state: MissionState):

        with closing(
            sqlite3.connect(self.db_path)
        ) as connection, connection:

            connection.execute("""
                INSERT INTO missions (
                    mission_id,
                    created_at,
                    status,
                    payload
                )
                VALUES (?, ?, ?, ?)
            """, (
                state.mission_id,
                state.created_at.isoformat(),
                state.status,
                state.model_dump_json()
            ))

    def get(
        self,
        mission_id: str
    ) -> MissionState | None:

        with closing(
            sqlite3.connect(self.db_path)
        ) as connection:

            row = connection.execute("""
                SELECT payload
                FROM missions
                WHERE mission_id = ?
            """, (mission_id,)).fetchone()

        if row is None:
            return None

        return MissionState.model_validate_json(
            row[0]
        )

    def recent(
        self,
        limit: int = 5
    ) -> list[MissionState]:

        if limit < 1:
            raise ValueError("Limit must be positive")

        with closing(
            sqlite3.connect(self.db_path)
        ) as connection:

            rows = connection.execute("""
                SELECT payload
                FROM missions
                ORDER BY rowid DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [
            MissionState.model_validate_json(row[0])
            for row in rows
        ]


if __name__ == "__main__":

    store = MissionStore()

    history = [
        mission.model_dump(mode="json")
        for mission in store.recent()
    ]

    print(json.dumps(history, indent=2))
