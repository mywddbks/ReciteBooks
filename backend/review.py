"""复习进度：简化版 SM-2 间隔重复。

每句话是一张卡片，记录复习次数、难度系数和下次复习时间。
评分四档：again（忘了）/ hard（模糊）/ good（记得）/ easy（熟练），
分别对应 SM-2 的质量分 1 / 3 / 4 / 5。

Web 应用使用 DatabaseProgressStore，把进度按 (用户, 书籍, 句子) 存到 SQLite；
ProgressStore 是旧的单用户 JSON 实现，保留用于兼容和测试。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .database import Database

QUALITY = {"again": 1, "hard": 3, "good": 4, "easy": 5}
MASTERED_INTERVAL = 21.0  # 间隔达到这么多天算“已掌握”
AGAIN_DELAY = 600.0       # “忘了”的卡片 10 分钟后重现（秒）
DAY = 86400.0


def card_status(card: dict | None) -> str:
    if card is None:
        return "new"
    return "mastered" if card.get("interval", 0.0) >= MASTERED_INTERVAL else "learning"


def schedule(card: dict, quality: int, now: float) -> dict:
    """按 SM-2 更新一张卡片并返回（不修改原字典）。"""
    card = dict(card)
    if quality < 3:
        card["reps"] = 0
        card["interval"] = 0.0
        card["lapses"] = card.get("lapses", 0) + 1
        card["due"] = now + AGAIN_DELAY
    else:
        reps = card.get("reps", 0) + 1
        if reps == 1:
            interval = 1.0
        elif reps == 2:
            interval = 6.0
        else:
            interval = round(card.get("interval", 6.0) * card.get("ease", 2.5), 1)
        card["reps"] = reps
        card["interval"] = interval
        card["due"] = now + interval * DAY
    ease = card.get("ease", 2.5)
    card["ease"] = round(max(1.3, ease + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))), 4)
    card["last"] = now
    card["quality"] = quality
    return card


class ProgressStore:
    def __init__(self, path: Path | str, valid_ids: Iterable[int] | None = None):
        self.path = Path(path)
        self.valid_ids = set(valid_ids) if valid_ids is not None else None
        self._lock = threading.Lock()
        self._data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("cards"), dict):
                    return data
            except (json.JSONDecodeError, OSError):
                pass
        return {"cards": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _is_valid(self, sentence_id: int) -> bool:
        return self.valid_ids is None or sentence_id in self.valid_ids

    def get(self, sentence_id: int) -> dict | None:
        return self._data["cards"].get(str(sentence_id))

    def review(self, sentence_id: int, quality: int, now: float | None = None) -> dict:
        if not 0 <= quality <= 5:
            raise ValueError("quality 必须在 0 到 5 之间")
        with self._lock:
            now = time.time() if now is None else now
            key = str(sentence_id)
            card = self._data["cards"].get(key, {"reps": 0, "ease": 2.5, "interval": 0.0, "lapses": 0})
            card = schedule(card, quality, now)
            self._data["cards"][key] = card
            self._save()
            return dict(card)

    def reviewed_ids(self) -> set[int]:
        return {int(sid) for sid in self._data["cards"] if self._is_valid(int(sid))}

    def reset(self) -> None:
        with self._lock:
            self._data = {"cards": {}}
            self._save()

    def stats(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        cards = [c for sid, c in self._data["cards"].items() if self._is_valid(int(sid))]
        mastered = sum(1 for c in cards if c.get("interval", 0.0) >= MASTERED_INTERVAL)
        return {
            "reviewed": len(cards),
            "mastered": mastered,
            "learning": len(cards) - mastered,
            "due": sum(1 for c in cards if c.get("due", 0.0) <= now),
        }

    def due_ids(self, now: float | None = None) -> list[int]:
        now = time.time() if now is None else now
        ids = [
            int(sid)
            for sid, c in self._data["cards"].items()
            if c.get("due", 0.0) <= now and self._is_valid(int(sid))
        ]
        ids.sort(key=lambda sid: self._data["cards"][str(sid)]["due"])
        return ids


class DatabaseProgressStore:
    """按用户和书籍隔离的 SQLite 进度存储，接口与 ProgressStore 一致。"""

    def __init__(
        self,
        db: "Database",
        user_id: int,
        book_id: str,
        valid_ids: Iterable[int] | None = None,
    ) -> None:
        self.db = db
        self.user_id = int(user_id)
        self.book_id = str(book_id)
        self.valid_ids = set(valid_ids) if valid_ids is not None else None

    def _is_valid(self, sentence_id: int) -> bool:
        return self.valid_ids is None or sentence_id in self.valid_ids

    def _cards(self) -> dict[int, dict]:
        cards = self.db.load_progress_cards(self.user_id, self.book_id)
        return {sid: card for sid, card in cards.items() if self._is_valid(sid)}

    def get(self, sentence_id: int) -> dict | None:
        return self.db.get_progress_card(self.user_id, self.book_id, sentence_id)

    def review(self, sentence_id: int, quality: int, now: float | None = None) -> dict:
        if not 0 <= quality <= 5:
            raise ValueError("quality 必须在 0 到 5 之间")
        now = time.time() if now is None else now
        with self.db.lock:
            card = self.db.get_progress_card(self.user_id, self.book_id, sentence_id)
            if card is None:
                card = {"reps": 0, "ease": 2.5, "interval": 0.0, "lapses": 0}
            card = schedule(card, quality, now)
            self.db.upsert_progress_card(self.user_id, self.book_id, sentence_id, card)
            return dict(card)

    def reviewed_ids(self) -> set[int]:
        return set(self._cards())

    def reset(self) -> None:
        self.db.clear_progress(self.user_id, self.book_id)

    def stats(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        cards = list(self._cards().values())
        mastered = sum(1 for c in cards if c.get("interval", 0.0) >= MASTERED_INTERVAL)
        return {
            "reviewed": len(cards),
            "mastered": mastered,
            "learning": len(cards) - mastered,
            "due": sum(1 for c in cards if c.get("due", 0.0) <= now),
        }

    def due_ids(self, now: float | None = None) -> list[int]:
        now = time.time() if now is None else now
        cards = self._cards()
        ids = [sid for sid, c in cards.items() if c.get("due", 0.0) <= now]
        ids.sort(key=lambda sid: cards[sid]["due"])
        return ids
