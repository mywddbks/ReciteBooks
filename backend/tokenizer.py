"""面向中文书的轻量 tokenizer。

切分规则：
- 汉字逐字成一个 token；
- 连续的拉丁字母（允许内部的连字符和撇号）合成一个词，并转成小写；
- 连续的数字（允许小数点和千分位）合成一个 token；
- 其它非空白字符（标点、符号）逐个成 token；
- 空白不产生 token，但会保留字符偏移，方便把 token 映射回原文。

词表完全由这本书统计得到，所以模型只会“认识”书里的字词。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]

_TOKEN_RE = re.compile(
    r"(?P<cjk>[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3007\U00020000-\U0002ffff])"
    r"|(?P<latin>[A-Za-z]+(?:['’\-][A-Za-z]+)*)"
    r"|(?P<digit>\d+(?:[.,]\d+)*)"
    r"|(?P<other>[^\s])",
    re.UNICODE,
)


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """返回 (token, 起始偏移, 结束偏移) 列表，偏移是 Python 字符串下标。"""
    out: list[tuple[str, int, int]] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group()
        if m.lastgroup == "latin":
            tok = tok.lower()
        out.append((tok, m.start(), m.end()))
    return out


def tokenize(text: str) -> list[str]:
    return [tok for tok, _, _ in tokenize_with_spans(text)]


def _token_kind(tok: str) -> str:
    m = _TOKEN_RE.fullmatch(tok)
    return m.lastgroup if m else "other"


class Tokenizer:
    """token <-> id 的双向映射。"""

    def __init__(self, id_to_token: Sequence[str], min_freq: int = 1):
        missing = [s for s in SPECIALS if s not in id_to_token]
        if missing:
            raise ValueError(f"词表缺少特殊 token: {missing}")
        self.id_to_token = list(id_to_token)
        self.token_to_id = {tok: i for i, tok in enumerate(self.id_to_token)}
        self.min_freq = min_freq
        self.pad_id = self.token_to_id[PAD]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.unk_id = self.token_to_id[UNK]

    def __len__(self) -> int:
        return len(self.id_to_token)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1) -> "Tokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))
        kept = [tok for tok, freq in counter.items() if freq >= min_freq]
        kept.sort(key=lambda tok: (-counter[tok], tok))
        return cls(SPECIALS + kept, min_freq=min_freq)

    def encode(self, text: str) -> list[int]:
        return [self.token_to_id.get(tok, self.unk_id) for tok in tokenize(text)]

    def encode_with_spans(self, text: str) -> list[tuple[int, int, int]]:
        """返回 (id, 起始偏移, 结束偏移) 列表。"""
        return [
            (self.token_to_id.get(tok, self.unk_id), start, end)
            for tok, start, end in tokenize_with_spans(text)
        ]

    def decode(self, ids: Iterable[int]) -> str:
        out: list[str] = []
        prev_kind: str | None = None
        for i in ids:
            tok = self.id_to_token[i] if 0 <= i < len(self.id_to_token) else UNK
            if tok in SPECIALS:
                prev_kind = None
                continue
            kind = _token_kind(tok)
            if prev_kind in ("latin", "digit") and kind in ("latin", "digit"):
                out.append(" ")
            out.append(tok)
            prev_kind = kind
        return "".join(out)

    def to_dict(self) -> dict:
        return {"id_to_token": self.id_to_token, "min_freq": self.min_freq}

    @classmethod
    def from_dict(cls, data: dict) -> "Tokenizer":
        return cls(data["id_to_token"], min_freq=int(data.get("min_freq", 1)))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Tokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
