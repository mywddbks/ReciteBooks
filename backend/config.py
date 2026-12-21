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

# 应用数据库（用户、登录会话、书籍目录和各用户进度）。
# 默认独立于 DATA_DIR，这样流水线给其它书生成数据时只需改 DATA_DIR/MODEL_DIR，
# 不会误连到另一个数据库；需要隔离时用 APP_DB_PATH 显式覆盖。
APP_DB_PATH = _env_path("APP_DB_PATH", ROOT / "data" / "app.db")

# 默认书籍：现有 data/ 与 models/ 里的书在应用里显示为“习概”
DEFAULT_BOOK_ID = "xigai"
DEFAULT_BOOK_NAME = "习概"

# 服务监听地址和端口（默认只监听本机 127.0.0.1:8080；HOST=0.0.0.0 可供局域网访问）
HOST = os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = int(os.environ.get("PORT", "8080"))

# 由流水线生成的文件。
# SENTENCES_PATH 是考题/背诵书；TRAIN_SENTENCES_PATH 是训练书。
# 只输入一本书时 prepare 会把同一份结果写进两个文件；train.py 优先读训练书，
# 旧数据没有 train_sentences.json 时回退到 sentences.json。
SENTENCES_PATH = DATA_DIR / "sentences.json"
TRAIN_SENTENCES_PATH = DATA_DIR / "train_sentences.json"
IMPORTANCE_PATH = DATA_DIR / "importance.json"
IDF_PATH = DATA_DIR / "idf.json"
PROGRESS_PATH = DATA_DIR / "progress.json"
USER_DICT_PATH = DATA_DIR / "user_dict.txt"

TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
CHECKPOINT_PATH = MODEL_DIR / "tinygpt.pt"
TRAIN_LOG_PATH = MODEL_DIR / "train_log.jsonl"

# 旧的单用户 JSON 进度文件，仅保留给 ProgressStore 兼容/测试使用；
# Web 应用的进度已经改为保存在 APP_DB_PATH 指向的 SQLite 数据库中。
PROGRESS_PATH = DATA_DIR / "progress.json"
