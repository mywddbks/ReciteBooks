"""数据文件的读取，以及句子之间的上下文关系。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from . import config
from .lm import LMScorer


def load_sentences(path: Path | str = config.SENTENCES_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_importance(path: Path | str = config.IMPORTANCE_PATH) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_idf(
    path: Path | str = config.IDF_PATH,
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    """返回 (idf, df, tf)；文件不存在时返回三个空字典。"""
    path = Path(path)
    if not path.exists():
        return {}, {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("idf", {}), data.get("df", {}), data.get("tf", {})


def load_scorer(
    checkpoint: Path | str = config.CHECKPOINT_PATH,
    tokenizer: Path | str = config.TOKENIZER_PATH,
    device: str | None = "auto",
) -> LMScorer | None:
    """模型或词表缺失时返回 None，调用方应退回不依赖语言模型的方案。"""
    checkpoint, tokenizer = Path(checkpoint), Path(tokenizer)
    if not checkpoint.exists() or not tokenizer.exists():
        return None
    return LMScorer.from_files(checkpoint, tokenizer, device=device)


def build_contexts(sentences: Sequence[dict], n: int = 3) -> dict[int, str]:
    """每句的上文：同一章里它前面最近的 n 个可训练句子（标题、题目等不算）。"""
    contexts: dict[int, str] = {}
    recent: list[dict] = []
    chapter = None
    for s in sentences:
        if s["chapter"] != chapter:
            chapter = s["chapter"]
            recent = []
        contexts[s["id"]] = "".join(x["text"] for x in recent[-n:]) if s.get("trainable") else ""
        if s.get("trainable"):
            recent.append(s)
    return contexts


def build_neighbors(sentences: Sequence[dict]) -> tuple[dict[int, int | None], dict[int, int | None]]:
    """同一章内每句的前一句、后一句（只连可训练句子）。"""
    prev: dict[int, int | None] = {}
    nxt: dict[int, int | None] = {}
    last: int | None = None
    chapter = None
    for s in sentences:
        if s["chapter"] != chapter:
            chapter = s["chapter"]
            last = None
        if s.get("trainable"):
            prev[s["id"]] = last
            if last is not None:
                nxt[last] = s["id"]
            last = s["id"]
        else:
            prev[s["id"]] = None
    return prev, nxt
