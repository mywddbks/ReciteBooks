"""挖空题目的生成与判题。

生成一道题的流程：
1. 用 jieba 把句子切成词，筛出实词（名词、动词、形容词、数字、术语等）作为候选；
2. 给每个候选词算“关键度”，选出最关键的几个挖空：
   关键度 = 词的信息量（IDF）× 在上下文中的意外程度（语言模型的 NLL）× 长度系数 × 常用度；
   - 信息量高：不是到处出现的套话；
   - 意外程度高：只看上文很难顺口猜出来，必须真的记住；
   - 长度系数：长词比单字更适合挖空；
   - 常用度：全书只出现一两次的生僻词降权。
3. 选择题模式再为每个空挑干扰项：同一词性、长度相近的词里，
   用语言模型挑出“填进去最通顺”的几个（最容易被误选的）。

判题：忽略空格、标点和全半角差异后做精确比较；
答错时再用语言模型比较“你的填法”和原文在上下文里的自然程度，作为参考提示。
"""
from __future__ import annotations

import difflib
import random
import re
import threading
import unicodedata
from collections import OrderedDict
from typing import Sequence

import numpy as np

from .lm import LMScorer
from .store import build_contexts, build_neighbors
from .tokenizer import tokenize_with_spans
from .words import (
    FUNCTION_FLAGS,
    STOPWORDS,
    coarse_class,
    init_segmenter,
    is_content_word,
    is_punct,
    word_spans,
)

# ratio: 挖空比例（相对候选实词数）；min/max: 空数上下限；hint: 是否提示首字
DIFFICULTY = {
    "easy": {"ratio": 0.20, "min": 1, "max": 2, "hint": True},
    "medium": {"ratio": 0.30, "min": 1, "max": 4, "hint": False},
    "hard": {"ratio": 0.50, "min": 2, "max": 8, "hint": False},
}
MAX_CHOICES = 4
DISTRACTOR_POOL = 80   # 每个空最多用语言模型比较多少个干扰项候选
RIGHT_CONTEXT = 6       # 比较干扰项时，空后面看多少个 token
LM_PLAUSIBLE_DELTA = 1.0  # 你的填法与原文的平均 NLL 差不超过它，就认为“也说得通”

STRIP_RE = re.compile(
    r"[\s，。、；：！？“”‘’（）《》〈〉—…「」『』,;:!?()\[\]\"'_\-]+"
)


def normalize_answer(text: str) -> str:
    """判题用的规范化：全角转半角、去掉空格和标点、拉丁字母转小写。"""
    return STRIP_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def similarity(a: str, b: str) -> float:
    na, nb = normalize_answer(a), normalize_answer(b)
    if not na and not nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def is_informative_word(word: str, flag: str) -> bool:
    """背题模式标色用：单字实词也算，停用词、虚词和标点不算。"""
    return bool(
        word.strip()
        and not is_punct(word)
        and word not in STOPWORDS
        and flag not in FUNCTION_FLAGS
    )


def public_item(item: dict) -> dict:
    """去掉答案后的题目，用于发给前端。"""
    blanks = [{k: v for k, v in b.items() if k != "answer"} for b in item["blanks"]]
    return {**item, "blanks": blanks}


class ClozeEngine:
    def __init__(
        self,
        sentences: Sequence[dict],
        idf: dict[str, float],
        df: dict[str, int],
        tf: dict[str, int] | None = None,
        scorer: LMScorer | None = None,
        user_dict=None,
        cache_size: int = 1024,
    ):
        init_segmenter(user_dict)
        self.by_id = {s["id"]: s for s in sentences}
        self.idf = dict(idf)
        self.df = dict(df)
        self.tf = dict(tf or {})
        self.scorer = scorer
        self.contexts = build_contexts(sentences)
        self.prev_id, self.next_id = build_neighbors(sentences)
        self.idf_lo = min(self.idf.values(), default=1.0)
        self.idf_hi = max(self.idf.values(), default=1.0)
        self.cache_size = cache_size
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._nll: dict[int, tuple[list[float], list[tuple[int, int, int]]]] = {}
        self._token_info: dict[int, list[dict]] = {}
        self._classes: dict[str, str] = {}
        self._pool: dict[str, list[str]] | None = None
        self._lock = threading.RLock()

    # ---------- 题目 ----------

    def has_candidates(self, sentence_id: int) -> bool:
        """这句话里有没有可以挖的实词（不依赖语言模型，检查很快）。"""
        sentence = self.by_id.get(sentence_id)
        if sentence is None or not sentence.get("trainable"):
            return False
        return any(
            len(w.word) >= 2 and is_content_word(w.word, w.flag)
            for w in word_spans(sentence["text"])
        )

    def get_item(self, key: str) -> dict:
        """按 key 取回题目（带答案）；不在缓存里就按参数重新生成，结果是确定的。"""
        with self._lock:
            return self._get_item(key)

    def _get_item(self, key: str) -> dict:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        parts = key.split("|")
        if len(parts) != 4:
            raise KeyError("题目 key 格式不对")
        if parts[0] == "quiz":
            try:
                sentence_id = int(parts[1])
                spans = [
                    tuple(int(v) for v in pair.split("-"))
                    for pair in parts[3].split("_")
                    if pair
                ]
                if any(len(pair) != 2 for pair in spans):
                    raise ValueError
            except ValueError as exc:
                raise KeyError("题目 key 格式不对") from exc
            return self._generate_custom(sentence_id, spans, parts[2])
        return self.generate(int(parts[0]), parts[1], parts[2], int(parts[3]))

    def generate(
        self, sentence_id: int, difficulty: str = "medium", mode: str = "input", n_blanks: int = 0
    ) -> dict:
        """生成一道挖空题（带答案）。同一组参数总是得到同一道题。"""
        with self._lock:
            return self._generate(sentence_id, difficulty, mode, n_blanks)

    def _generate(
        self, sentence_id: int, difficulty: str = "medium", mode: str = "input", n_blanks: int = 0
    ) -> dict:
        if difficulty not in DIFFICULTY:
            raise ValueError(f"未知难度: {difficulty}")
        if mode not in ("input", "choice"):
            raise ValueError(f"未知模式: {mode}")
        key = f"{sentence_id}|{difficulty}|{mode}|{int(n_blanks)}"
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]

        sentence = self.by_id.get(sentence_id)
        if sentence is None:
            raise KeyError(f"没有这个句子: {sentence_id}")
        if not sentence.get("trainable"):
            raise ValueError("这一条不是可背诵的句子（标题、思考题、出处或残片）")

        text = sentence["text"]
        spans = [
            w for w in word_spans(text) if len(w.word) >= 2 and is_content_word(w.word, w.flag)
        ]
        blanks = self._select_blanks(sentence_id, text, spans, difficulty, int(n_blanks))
        hint = DIFFICULTY[difficulty]["hint"]
        for blank in blanks:
            blank["options"] = self._options(sentence_id, text, blank) if mode == "choice" else None
            blank["hint"] = blank["answer"][0] if hint else ""

        before = self.prev_id.get(sentence_id)
        after = self.next_id.get(sentence_id)
        item = {
            "key": key,
            "sentence_id": sentence_id,
            "text": text,
            "kind": sentence["kind"],
            "chapter": sentence["chapter"],
            "chapter_title": sentence["chapter_title"],
            "section_title": sentence["section_title"],
            "subsection": sentence.get("subsection", ""),
            "difficulty": difficulty,
            "mode": mode,
            "blanks": blanks,
            "context_before": self.by_id[before]["text"] if before is not None else "",
            "context_after": self.by_id[after]["text"] if after is not None else "",
        }
        self._items[key] = item
        while len(self._items) > self.cache_size:
            self._items.popitem(last=False)
        return item

    def _sentence_nll(self, sentence_id: int, text: str):
        """句子的逐 token NLL 和带偏移的编码（没有语言模型时返回 (None, None)）。"""
        if self.scorer is None:
            return None, None
        if sentence_id not in self._nll:
            nll = self.scorer.text_nll([text], [self.contexts.get(sentence_id, "")])[0]
            encoded = self.scorer.tokenizer.encode_with_spans(text)
            self._nll[sentence_id] = (nll, encoded)
        return self._nll[sentence_id]

    def _score_words(self, sentence_id: int, text: str, spans: list) -> list[tuple[float, object]]:
        """给实词算关键度（与标准挖空相同的公式）。"""
        nll, encoded = self._sentence_nll(sentence_id, text)
        mean_nll = float(np.mean(nll)) if nll else 0.0
        scored: list[tuple[float, object]] = []
        for w in spans:
            idf_n = (self.idf.get(w.word, self.idf_hi) - self.idf_lo) / max(
                1e-9, self.idf_hi - self.idf_lo
            )
            surprisal = 0.5
            if nll is not None and encoded is not None:
                idx = [
                    i for i, (_, ts, te) in enumerate(encoded) if ts >= w.start and te <= w.end
                ]
                if idx:
                    word_nll = float(np.mean([nll[i] for i in idx]))
                    surprisal = min(word_nll / max(1e-6, mean_nll) / 2.0, 1.0)
            length_factor = 1.0 + 0.12 * (min(len(w.word), 6) - 2)
            freq_factor = min(1.0, np.log1p(self.tf.get(w.word, 1)) / np.log1p(10))
            keyness = (
                (0.35 + 0.65 * idf_n) * (0.4 + 0.6 * surprisal) * length_factor * freq_factor
            )
            scored.append((float(keyness), w))
        return scored

    def token_importance(self, sentence_id: int) -> list[dict]:
        """背题模式用：把句子按模型 token 切开，返回每个 token 的句内相对重要度。"""
        with self._lock:
            if sentence_id in self._token_info:
                return self._token_info[sentence_id]
            sentence = self.by_id.get(sentence_id)
            if sentence is None:
                raise KeyError(f"没有这个句子: {sentence_id}")
            if not sentence.get("trainable"):
                raise ValueError("这一条不是可背诵的句子（标题、思考题、出处或残片）")
            text = sentence["text"]
            if self.scorer is not None:
                encoded = self.scorer.tokenizer.encode_with_spans(text)
            else:
                encoded = tokenize_with_spans(text)
            words = [
                w
                for w in word_spans(text)
                if is_informative_word(w.word, w.flag)
            ]
            scored = self._score_words(sentence_id, text, words)
            max_score = max((score for score, _ in scored), default=0.0)
            tokens: list[dict] = []
            for index, (_, start, end) in enumerate(encoded):
                values = [
                    score
                    for score, word in scored
                    if word.start < end and word.end > start
                ]
                keyness = max(values, default=0.0)
                importance = min(1.0, keyness / max_score) if max_score > 0 else 0.0
                level = (
                    0
                    if importance <= 0
                    else 4
                    if importance >= 0.85
                    else 3
                    if importance >= 0.65
                    else 2
                    if importance >= 0.4
                    else 1
                )
                token = text[start:end]
                tokens.append(
                    {
                        "index": index,
                        "text": token,
                        "start": start,
                        "end": end,
                        "importance": round(importance, 3),
                        "keyness": round(keyness, 3),
                        "level": level,
                        "can_blank": bool(normalize_answer(token)),
                    }
                )
            self._token_info[sentence_id] = tokens
            return tokens

    def _select_blanks(
        self, sentence_id: int, text: str, spans: list, difficulty: str, n_blanks: int
    ) -> list[dict]:
        if not spans:
            return []
        cfg = DIFFICULTY[difficulty]
        if n_blanks > 0:
            n = min(n_blanks, len(spans))
        else:
            n = int(round(cfg["ratio"] * len(spans)))
            n = max(cfg["min"], min(cfg["max"], n))
            n = min(n, len(spans))

        scored = self._score_words(sentence_id, text, spans)

        scored.sort(key=lambda pair: -pair[0])
        chosen = sorted(scored[:n], key=lambda pair: pair[1].start)
        merged: list[dict] = []
        for keyness, w in chosen:
            if merged and merged[-1]["end"] == w.start:
                merged[-1]["end"] = w.end
                merged[-1]["answer"] += w.word
                merged[-1]["keyness"] = max(merged[-1]["keyness"], round(keyness, 4))
            else:
                merged.append(
                    {
                        "start": w.start,
                        "end": w.end,
                        "answer": w.word,
                        "keyness": round(keyness, 4),
                    }
                )
        for i, blank in enumerate(merged):
            blank["index"] = i
            blank["length"] = blank["end"] - blank["start"]
        return merged

    # ---------- 背题模式：任意 token 挖空（不读写复习进度） ----------

    def _normalize_custom_spans(
        self, text: str, spans: Sequence[dict | tuple[int, int]]
    ) -> list[tuple[int, int]]:
        boundaries = tokenize_with_spans(text)
        starts = {start for _, start, _ in boundaries}
        ends = {end for _, _, end in boundaries}
        cleaned: list[tuple[int, int]] = []
        if not spans:
            raise ValueError("至少选择一个要挖空的词")
        for item in spans:
            try:
                if isinstance(item, dict):
                    start, end = int(item["start"]), int(item["end"])
                else:
                    start, end = int(item[0]), int(item[1])
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise ValueError("挖空范围的格式不对") from exc
            if not (0 <= start < end <= len(text)):
                raise ValueError("挖空范围超出了句子长度")
            if start not in starts or end not in ends:
                raise ValueError("挖空范围必须与 token 边界对齐")
            if not normalize_answer(text[start:end]):
                raise ValueError("不能挖空纯标点或空白")
            cleaned.append((start, end))
        cleaned.sort()
        merged: list[tuple[int, int]] = []
        for start, end in cleaned:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _encode_custom_spans(spans: Sequence[tuple[int, int]]) -> str:
        return "_".join(f"{start}-{end}" for start, end in spans)

    def generate_custom(
        self,
        sentence_id: int,
        spans: Sequence[dict | tuple[int, int]],
        mode: str = "input",
    ) -> dict:
        """按用户选定的范围出题。题目 key 由句子和范围确定，可放回缓存里判题。"""
        with self._lock:
            return self._generate_custom(sentence_id, spans, mode)

    def _generate_custom(
        self,
        sentence_id: int,
        spans: Sequence[dict | tuple[int, int]],
        mode: str = "input",
    ) -> dict:
        if mode not in ("input", "choice"):
            raise ValueError(f"未知模式: {mode}")
        sentence = self.by_id.get(sentence_id)
        if sentence is None:
            raise KeyError(f"没有这个句子: {sentence_id}")
        if not sentence.get("trainable"):
            raise ValueError("这一条不是可背诵的句子（标题、思考题、出处或残片）")
        text = sentence["text"]
        normalized = self._normalize_custom_spans(text, spans)
        key = (
            f"quiz|{sentence_id}|{mode}|"
            + self._encode_custom_spans(normalized)
        )
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]

        words = [
            w for w in word_spans(text) if is_informative_word(w.word, w.flag)
        ]
        scored = self._score_words(sentence_id, text, words)
        blanks: list[dict] = []
        for index, (start, end) in enumerate(normalized):
            values = [
                score
                for score, word in scored
                if word.start < end and word.end > start
            ]
            blanks.append(
                {
                    "index": index,
                    "start": start,
                    "end": end,
                    "answer": text[start:end],
                    "keyness": round(max(values, default=0.0), 4),
                    "length": end - start,
                    "hint": "",
                    "options": None,
                }
            )
        if mode == "choice":
            for blank in blanks:
                blank["options"] = self._options(sentence_id, text, blank)
        before = self.prev_id.get(sentence_id)
        after = self.next_id.get(sentence_id)
        item = {
            "key": key,
            "sentence_id": sentence_id,
            "text": text,
            "kind": sentence["kind"],
            "chapter": sentence["chapter"],
            "chapter_title": sentence["chapter_title"],
            "section_title": sentence["section_title"],
            "subsection": sentence.get("subsection", ""),
            "difficulty": "custom",
            "mode": mode,
            "custom": True,
            "blanks": blanks,
            "context_before": self.by_id[before]["text"] if before is not None else "",
            "context_after": self.by_id[after]["text"] if after is not None else "",
        }
        self._items[key] = item
        while len(self._items) > self.cache_size:
            self._items.popitem(last=False)
        return item

    # ---------- 干扰项 ----------

    def _class_of(self, word: str) -> str:
        if word not in self._classes:
            import jieba.posseg as pseg

            pieces = list(pseg.cut(word))
            self._classes[word] = coarse_class(pieces[0].flag if pieces else "x")
        return self._classes[word]

    def _build_pool(self) -> None:
        pool: dict[str, list[str]] = {}
        for word, count in self.df.items():
            if count < 2 or len(word) < 2 or is_punct(word):
                continue
            pool.setdefault(self._class_of(word), []).append(word)
        for words in pool.values():
            words.sort(key=lambda w: (-self.df[w], w))
        self._pool = pool

    def _distractor_pool(self, cls: str, length: int, min_df: int) -> list[str]:
        if self._pool is None:
            self._build_pool()
        assert self._pool is not None
        same = [
            w
            for w in self._pool.get(cls, [])
            if self.df[w] >= min_df and abs(len(w) - length) <= 1
        ]
        if not same:
            same = [
                w
                for c, words in self._pool.items()
                if c != cls
                for w in words
                if self.df[w] >= min_df and abs(len(w) - length) <= 1
            ]
        return same[:DISTRACTOR_POOL]

    def _options(self, sentence_id: int, text: str, blank: dict) -> list[str]:
        answer = blank["answer"]
        cls = self._class_of(answer)
        min_df = 1 if cls == "num" else 3
        pool = [
            w for w in self._distractor_pool(cls, len(answer), min_df) if w != answer and w not in text
        ]
        if not pool:
            return [answer]
        rng = random.Random(sentence_id * 131 + blank["index"])
        if self.scorer is not None:
            pool = self._rank_by_lm(sentence_id, text, blank, pool)
            distractors = pool[: MAX_CHOICES - 1]
        else:
            distractors = rng.sample(pool, min(MAX_CHOICES - 1, len(pool)))
        options = [answer] + distractors
        rng.shuffle(options)
        return options

    def _rank_by_lm(self, sentence_id: int, text: str, blank: dict, pool: list[str]) -> list[str]:
        """用语言模型给候选词排序：填进去之后，空及其后几个 token 的平均 NLL 越低越像真的。"""
        assert self.scorer is not None
        encoded = self.scorer.tokenizer.encode_with_spans(text)
        first = sum(1 for _, _, end in encoded if end <= blank["start"])
        after = next(
            (i for i, (_, start, _) in enumerate(encoded) if start >= blank["end"]), len(encoded)
        )
        prefix = [tid for tid, _, _ in encoded[:first]]
        suffix = [tid for tid, _, _ in encoded[after:after + RIGHT_CONTEXT]]
        context = self.scorer.encode_context(self.contexts.get(sentence_id, ""))
        sequences = [prefix + self.scorer.tokenizer.encode(w) + suffix for w in pool]
        nlls = self.scorer.token_nll(sequences, [context] * len(pool), batch_size=64)
        scored = []
        for word, nll in zip(pool, nlls):
            tail = nll[len(prefix):]
            scored.append((float(np.mean(tail)) if tail else 0.0, word))
        scored.sort()
        return [word for _, word in scored]

    # ---------- 判题 ----------

    def _mean_nll(self, sentence_id: int, text: str) -> list[float] | None:
        if self.scorer is None:
            return None
        return self.scorer.text_nll([text], [self.contexts.get(sentence_id, "")])[0]

    def _region_mean(self, text: str, char_start: int, nll: list[float] | None) -> float | None:
        """从 char_start 所在 token 到句末的平均 NLL。"""
        if self.scorer is None or nll is None:
            return None
        encoded = self.scorer.tokenizer.encode_with_spans(text)
        first = sum(1 for _, _, end in encoded if end <= char_start)
        tail = nll[first:]
        return float(np.mean(tail)) if tail else None

    def check(self, key: str, answers: Sequence[str]) -> dict:
        """判题。answers 与题目里的空一一对应。"""
        with self._lock:
            return self._check(key, answers)

    def _check(self, key: str, answers: Sequence[str]) -> dict:
        item = self._get_item(key)
        text = item["text"]
        blanks = item["blanks"]
        padded = list(answers)[: len(blanks)] + [""] * (len(blanks) - len(answers))

        parts: list[str] = []
        pos = 0
        for blank, user in zip(blanks, padded):
            parts.append(text[pos:blank["start"]])
            parts.append(user)
            pos = blank["end"]
        parts.append(text[pos:])
        filled = "".join(parts)

        ref_nll = self._mean_nll(item["sentence_id"], text)
        user_nll = self._mean_nll(item["sentence_id"], filled)
        results = []
        for blank, user in zip(blanks, padded):
            expected = blank["answer"]
            correct = normalize_answer(user) == normalize_answer(expected)
            entry = {
                "index": blank["index"],
                "correct": correct,
                "expected": expected,
                "similarity": round(similarity(user, expected), 3),
                "lm_delta": None,
                "lm_plausible": None,
            }
            if self.scorer is not None:
                ref = self._region_mean(text, blank["start"], ref_nll)
                got = self._region_mean(filled, blank["start"], user_nll)
                if ref is not None and got is not None:
                    entry["lm_delta"] = round(got - ref, 3)
                    entry["lm_plausible"] = bool(got - ref <= LM_PLAUSIBLE_DELTA)
            results.append(entry)
        return {
            "key": key,
            "sentence_id": item["sentence_id"],
            "all_correct": all(r["correct"] for r in results),
            "results": results,
            "filled": filled,
            "text": text,
        }
