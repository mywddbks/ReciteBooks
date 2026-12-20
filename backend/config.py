"""项目路径与全局配置。

所有路径都可以用环境变量覆盖（测试时会把它们指向临时目录），
默认都落在工作区下：data/ 存放生成的数据，models/ 存放模型。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


BOOK_PATH = _env_path("BOOK_PATH", ROOT / "book_processed.txt")
DATA_DIR = _env_path("DATA_DIR", ROOT / "data")
MODEL_DIR = _env_path("MODEL_DIR", ROOT / "models")
FRONTEND_DIR = ROOT / "frontend"

# 由流水线生成的文件
SENTENCES_PATH = DATA_DIR / "sentences.json"
IMPORTANCE_PATH = DATA_DIR / "importance.json"
IDF_PATH = DATA_DIR / "idf.json"
PROGRESS_PATH = DATA_DIR / "progress.json"
USER_DICT_PATH = DATA_DIR / "user_dict.txt"

TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
CHECKPOINT_PATH = MODEL_DIR / "tinygpt.pt"
TRAIN_LOG_PATH = MODEL_DIR / "train_log.jsonl"
