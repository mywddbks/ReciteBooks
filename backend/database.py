"""SQLite 存储：用户、登录会话、书籍目录和按用户/书籍隔离的复习进度。

所有 Web 应用状态都放在一个数据库文件里，默认是 data/app.db。
连接由一把可重入锁保护，FastAPI 的同步线程池里可以安全共享。
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from . import config


SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    data_dir TEXT NOT NULL,
    model_dir TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at REAL NOT NULL,
    active_book_id TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS progress (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    sentence_id INTEGER NOT NULL,
    reps INTEGER NOT NULL DEFAULT 0,
    ease REAL NOT NULL DEFAULT 2.5,
    interval_days REAL NOT NULL DEFAULT 0.0,
    due REAL NOT NULL DEFAULT 0.0,
    lapses INTEGER NOT NULL DEFAULT 0,
    last REAL,
    quality INTEGER,
    PRIMARY KEY (user_id, book_id, sentence_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_progress_book ON progress(user_id, book_id);
"""


def _card_from_row(row: sqlite3.Row) -> dict:
    """把 progress 行转成与旧 JSON ProgressStore 相同的卡片字典。"""
    return {
        "reps": int(row["reps"]),
        "ease": float(row["ease"]),
        "interval": float(row["interval_days"]),
        "lapses": int(row["lapses"]),
        "due": float(row["due"]),
        "last": row["last"],
        "quality": row["quality"],
    }


class Database:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or config.APP_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self.lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self.lock:
            self._conn.close()

    # ---------- 书籍目录 ----------

    def ensure_default_book(
        self,
        book_id: str,
        name: str,
        data_dir: Path | str,
        model_dir: Path | str,
    ) -> None:
        """目录为空时登记默认书籍；已有其它书籍时不动。"""
        with self.lock:
            count = self._conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
            if count:
                return
            self._conn.execute(
                "INSERT INTO books(id, name, data_dir, model_dir, created_at) VALUES (?, ?, ?, ?, ?)",
                (book_id, name, str(data_dir), str(model_dir), time.time()),
            )
            self._conn.commit()

    def list_books(self) -> list[dict]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT id, name, data_dir, model_dir, created_at FROM books "
                "ORDER BY created_at, id"
            ).fetchall()
            return [dict(row) for row in rows]

    def get_book(self, book_id: str) -> dict | None:
        with self.lock:
            row = self._conn.execute(
                "SELECT id, name, data_dir, model_dir, created_at FROM books WHERE id = ?",
                (book_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_book_by_name(self, name: str) -> dict | None:
        with self.lock:
            row = self._conn.execute(
                "SELECT id, name, data_dir, model_dir, created_at FROM books WHERE name = ? COLLATE NOCASE",
                (name.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def add_book(
        self,
        book_id: str,
        name: str,
        data_dir: Path | str,
        model_dir: Path | str,
    ) -> dict:
        book_id, name = book_id.strip(), name.strip()
        if not book_id or not name:
            raise ValueError("书籍 id 和书名不能为空")
        if self.get_book(book_id) is not None:
            raise ValueError(f"书籍 id 已存在：{book_id}")
        if self.get_book_by_name(name) is not None:
            raise ValueError(f"书名已存在：{name}")
        created = time.time()
        with self.lock:
            self._conn.execute(
                "INSERT INTO books(id, name, data_dir, model_dir, created_at) VALUES (?, ?, ?, ?, ?)",
                (book_id, name, str(data_dir), str(model_dir), created),
            )
            self._conn.commit()
        return {
            "id": book_id,
            "name": name,
            "data_dir": str(data_dir),
            "model_dir": str(model_dir),
            "created_at": created,
        }

    # ---------- 用户与会话 ----------

    def get_or_create_user(self, username: str, now: float) -> dict:
        name = username.strip()
        if not name:
            raise ValueError("用户名不能为空")
        with self.lock:
            row = self._conn.execute(
                "SELECT id, username, created_at, active_book_id FROM users WHERE username = ? COLLATE NOCASE",
                (name,),
            ).fetchone()
            if row is None:
                cur = self._conn.execute(
                    "INSERT INTO users(username, created_at, active_book_id) VALUES (?, ?, NULL)",
                    (name, now),
                )
                self._conn.commit()
                row = self._conn.execute(
                    "SELECT id, username, created_at, active_book_id FROM users WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
            return dict(row)

    def get_user(self, user_id: int) -> dict | None:
        with self.lock:
            row = self._conn.execute(
                "SELECT id, username, created_at, active_book_id FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def set_active_book(self, user_id: int, book_id: str) -> None:
        with self.lock:
            self._conn.execute(
                "UPDATE users SET active_book_id = ? WHERE id = ?",
                (book_id, user_id),
            )
            self._conn.commit()

    def create_session(
        self, token_hash: str, user_id: int, now: float, expires_at: float
    ) -> None:
        with self.lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO sessions(token_hash, user_id, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (token_hash, user_id, now, expires_at),
            )
            self._conn.commit()

    def get_session_user(self, token_hash: str, now: float) -> dict | None:
        with self.lock:
            row = self._conn.execute(
                "SELECT u.id, u.username, u.created_at, u.active_book_id, s.expires_at "
                "FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                self._conn.commit()
                return None
            return {
                "id": row["id"],
                "username": row["username"],
                "created_at": row["created_at"],
                "active_book_id": row["active_book_id"],
            }

    def delete_session(self, token_hash: str) -> None:
        with self.lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            self._conn.commit()

    # ---------- 复习进度 ----------

    def get_progress_card(self, user_id: int, book_id: str, sentence_id: int) -> dict | None:
        with self.lock:
            row = self._conn.execute(
                "SELECT * FROM progress WHERE user_id = ? AND book_id = ? AND sentence_id = ?",
                (user_id, book_id, sentence_id),
            ).fetchone()
            return _card_from_row(row) if row else None

    def upsert_progress_card(
        self, user_id: int, book_id: str, sentence_id: int, card: dict
    ) -> None:
        with self.lock:
            self._conn.execute(
                "INSERT INTO progress(user_id, book_id, sentence_id, reps, ease, interval_days, "
                "due, lapses, last, quality) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(user_id, book_id, sentence_id) DO UPDATE SET "
                "reps=excluded.reps, ease=excluded.ease, interval_days=excluded.interval_days, "
                "due=excluded.due, lapses=excluded.lapses, last=excluded.last, quality=excluded.quality",
                (
                    user_id,
                    book_id,
                    sentence_id,
                    int(card.get("reps", 0)),
                    float(card.get("ease", 2.5)),
                    float(card.get("interval", 0.0)),
                    float(card.get("due", 0.0)),
                    int(card.get("lapses", 0)),
                    card.get("last"),
                    card.get("quality"),
                ),
            )
            self._conn.commit()

    def load_progress_cards(self, user_id: int, book_id: str) -> dict[int, dict]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT * FROM progress WHERE user_id = ? AND book_id = ?",
                (user_id, book_id),
            ).fetchall()
            return {int(row["sentence_id"]): _card_from_row(row) for row in rows}

    def clear_progress(self, user_id: int, book_id: str) -> None:
        with self.lock:
            self._conn.execute(
                "DELETE FROM progress WHERE user_id = ? AND book_id = ?",
                (user_id, book_id),
            )
            self._conn.commit()

    def count_progress(self, user_id: int | None = None, book_id: str | None = None) -> int:
        clauses, params = [], []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if book_id is not None:
            clauses.append("book_id = ?")
            params.append(book_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self.lock:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM progress" + where, tuple(params)
                ).fetchone()[0]
            )
