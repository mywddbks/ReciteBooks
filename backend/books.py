"""书籍目录的命令行管理工具。

默认书“习概”由应用首次启动时自动登记，指向 data/ 与 models/。
其它书先用 prepare/train/importance 生成到独立目录，再登记到这里：

    python -m backend.books list
    python -m backend.books add --name "书名" --data-dir "D:\\bookdata\\mybook\\data" ^
        --model-dir "D:\\bookdata\\mybook\\models"

登记后重启服务（或刷新页面），即可在设置页切换书籍。
"""
from __future__ import annotations

import argparse
import re
import sys
import uuid
from pathlib import Path
from typing import Sequence

from . import config
from .database import Database


BOOK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")


def _new_id(name: str) -> str:
    candidate = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-").lower()
    if candidate and BOOK_ID_RE.match(candidate):
        return candidate
    return "book-" + uuid.uuid4().hex[:8]


def _database() -> Database:
    db = Database(config.APP_DB_PATH)
    db.ensure_default_book(
        config.DEFAULT_BOOK_ID, config.DEFAULT_BOOK_NAME, config.DATA_DIR, config.MODEL_DIR
    )
    return db


def summarize(db: Database) -> list[str]:
    lines = []
    for book in db.list_books():
        lines.append(
            f"{book['id']}\t{book['name']}\t数据: {book['data_dir']}\t模型: {book['model_dir']}"
        )
    return lines


def add_book(
    db: Database,
    name: str,
    data_dir: Path | str,
    model_dir: Path | str,
    book_id: str | None = None,
) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("书名不能为空")
    data_path = Path(data_dir).expanduser().resolve()
    model_path = Path(model_dir).expanduser().resolve()
    if not (data_path / "sentences.json").exists():
        raise ValueError(f"数据目录里缺少 sentences.json：{data_path}")
    if not (model_path / "tokenizer.json").exists():
        raise ValueError(f"模型目录里缺少 tokenizer.json：{model_path}")
    if book_id is None:
        book_id = _new_id(name)
    book_id = book_id.strip()
    if not BOOK_ID_RE.match(book_id):
        raise ValueError("书籍 id 只能由 1-40 位字母、数字、下划线或连字符组成，且以字母或数字开头")
    return db.add_book(book_id, name, data_path, model_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="管理可切换的书籍目录")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出已登记的书")
    add = sub.add_parser("add", help="登记一本已经生成好数据的书")
    add.add_argument("--name", required=True, help="显示在设置页的书名，例如“习概”")
    add.add_argument("--data-dir", required=True, help="包含 sentences.json / importance.json / idf.json 的目录")
    add.add_argument("--model-dir", required=True, help="包含 tinygpt.pt / tokenizer.json 的目录")
    add.add_argument("--id", default=None, help="可选的稳定 id（默认由书名生成或随机生成）")
    args = parser.parse_args(argv)

    db = _database()
    try:
        if args.command == "list":
            for line in summarize(db):
                print(line)
            return 0
        if args.command == "add":
            try:
                book = add_book(db, args.name, args.data_dir, args.model_dir, args.id)
            except ValueError as exc:
                print(f"错误：{exc}", file=sys.stderr)
                return 2
            print(f"已登记：{book['id']}\t{book['name']}")
            return 0
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
