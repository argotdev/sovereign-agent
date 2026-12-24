"""Memory and logs, in one SQLite file you hold.

Two tables. `messages` is the agent's memory: what was said, encrypted with a
key that you supply. `events` is the log: one row per model, speech or tool
call, saying where the data went and how long it took.

The log holds no conversation content. Content is stored in one place, the
`messages` table, so deleting it there deletes it everywhere.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from .models import Message, ToolCall

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, conversation TEXT, user TEXT, at REAL, body BLOB);
CREATE TABLE IF NOT EXISTS events   (id INTEGER PRIMARY KEY, conversation TEXT, user TEXT, at REAL, kind TEXT, data TEXT);
"""


class Store:
    def __init__(self, path: str = ":memory:", key: str | None = None):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.encrypted = bool(key)
        self._cipher = Fernet(key) if key else None
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA secure_delete = ON")  # deleted rows are overwritten, not just unlinked
        self._db.executescript(SCHEMA)

    # --- memory -----------------------------------------------------------

    def append(self, conversation: str, user: str, message: Message) -> None:
        body = json.dumps(asdict(message)).encode()
        if self._cipher:
            body = self._cipher.encrypt(body)
        self._write("INSERT INTO messages (conversation, user, at, body) VALUES (?, ?, ?, ?)",
                    (conversation, user, time.time(), body))

    def history(self, conversation: str, limit: int = 40) -> list[Message]:
        rows = self._db.execute(
            "SELECT body FROM messages WHERE conversation = ? ORDER BY id DESC LIMIT ?", (conversation, limit)
        ).fetchall()
        messages = [self._decode(body) for (body,) in reversed(rows)]
        while messages and messages[0].role != "user":
            messages.pop(0)  # a window must not open halfway through a tool exchange
        return messages

    # --- logs -------------------------------------------------------------

    def log(self, conversation: str, user: str, kind: str, **data) -> None:
        self._write("INSERT INTO events (conversation, user, at, kind, data) VALUES (?, ?, ?, ?, ?)",
                    (conversation, user, time.time(), kind, json.dumps(data)))

    def events(self) -> list[dict]:
        rows = self._db.execute("SELECT conversation, user, at, kind, data FROM events ORDER BY id")
        return [{"conversation": c, "user": u, "at": at, "kind": kind, **json.loads(data)}
                for c, u, at, kind, data in rows]

    # --- control ----------------------------------------------------------

    def purge(self, older_than_days: float) -> int:
        """Retention. Deletes messages and log rows past the limit, together."""
        cutoff = time.time() - older_than_days * 86400
        return self._write("DELETE FROM messages WHERE at < ?", (cutoff,)) + \
               self._write("DELETE FROM events WHERE at < ?", (cutoff,))

    def forget(self, user: str) -> int:
        """Erasure. Deletes everything held about one person."""
        return self._write("DELETE FROM messages WHERE user = ?", (user,)) + \
               self._write("DELETE FROM events WHERE user = ?", (user,))

    def export(self, path: str) -> int:
        """Portability. Writes everything as plain JSON Lines, decrypted, readable without this code."""
        rows = self._db.execute("SELECT conversation, user, at, body FROM messages ORDER BY id").fetchall()
        lines = [{"type": "message", "conversation": c, "user": u, "at": at, **asdict(self._decode(body))}
                 for c, u, at, body in rows]
        lines += [{"type": "event", **event} for event in self.events()]
        Path(path).write_text("".join(json.dumps(line) + "\n" for line in lines))
        return len(lines)

    # --- internals --------------------------------------------------------

    def _write(self, sql: str, params: tuple) -> int:
        with self._db:
            return self._db.execute(sql, params).rowcount

    def _decode(self, body: bytes) -> Message:
        if self._cipher:
            try:
                body = self._cipher.decrypt(body)
            except InvalidToken:
                raise ValueError(f"cannot decrypt {self.path}: it was written with a different key") from None
        fields = json.loads(body)
        fields["tool_calls"] = [ToolCall(**call) for call in fields["tool_calls"]]
        return Message(**fields)
