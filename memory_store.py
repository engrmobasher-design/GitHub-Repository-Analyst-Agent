"""Optional long-term memory in MongoDB Atlas.

Each user picks a private memory code. Only its hash is stored, and it separates
one visitor's preferences and history from another's.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

DB_NAME = "repopilot"
MIN_CODE_LENGTH = 8


class MemoryError_(Exception):
    """A storage problem with a message that is safe to show."""


def profile_id(code: str) -> str | None:
    code = (code or "").strip()
    if len(code) < MIN_CODE_LENGTH:
        return None
    return hashlib.pbkdf2_hmac("sha256", code.encode(), b"repopilot-v1", 100_000).hex()


class MemoryStore:
    def __init__(self, uri: str) -> None:
        try:
            from pymongo import MongoClient

            self._client = MongoClient(uri, serverSelectionTimeoutMS=4000,
                                       appname="RepoPilot")
            self._client.admin.command("ping")
        except Exception:
            # Driver errors can contain the connection string, so hide them.
            raise MemoryError_(
                "Could not connect to MongoDB. Check MONGODB_URI, the database "
                "user and Atlas Network Access."
            ) from None
        self._db = self._client[DB_NAME]

    def _safe(self, action):
        try:
            return action()
        except Exception:
            raise MemoryError_("A MongoDB operation failed.") from None

    def load_preferences(self, profile: str) -> dict:
        return self._safe(
            lambda: self._db.preferences.find_one({"_id": profile}) or {}
        )

    def save_preferences(self, profile: str, style: str) -> None:
        self._safe(lambda: self._db.preferences.update_one(
            {"_id": profile},
            {"$set": {"style": style, "updated_at": datetime.now(timezone.utc)}},
            upsert=True,
        ))

    def save_repository(self, profile: str, info: dict, summary: str) -> None:
        self._safe(lambda: self._db.repositories.update_one(
            {"profile": profile, "full_name": info["full_name"]},
            {"$set": {
                "url": info["url"],
                "stars": info["stars"],
                "summary": summary[:4000],
                "analyzed_at": datetime.now(timezone.utc),
            }},
            upsert=True,
        ))

    def recent_repositories(self, profile: str, limit: int = 8) -> list[dict]:
        return self._safe(lambda: list(
            self._db.repositories.find({"profile": profile}, {"_id": 0})
            .sort("analyzed_at", -1)
            .limit(limit)
        ))

    def forget(self, profile: str) -> None:
        def delete() -> None:
            self._db.preferences.delete_many({"_id": profile})
            self._db.repositories.delete_many({"profile": profile})

        self._safe(delete)
