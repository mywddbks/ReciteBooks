"""中文分词、词性标注与停用词。

jieba 只负责“把句子切成词”，不参与语言模型（模型用的是逐字 tokenizer）。
这里的切分结果用于三处：TF-IDF/TextRank 重要性特征、挖空候选词、干扰项候选。
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import NamedTuple

import jieba
import jieba.posseg as pseg

_LOCK = threading.Lock()
_READY = False

# 纯标点或符号
PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
DIGIT_RE = re.compile(r"^\d+(?:[.,]\d+)*$")

# 虚词、代词、常见副词、连词、方位词等：既不进 TF-IDF，也不作为挖空候选
STOPWORDS = frozenset(
    """
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 自己 之 也 在 有 这 那 这个 那个 这些 那些
其 此 该 各 每 某 任何 所有 一切 其它 其他 之一 之后 之前 以上 以下 以来 为 以 于 对 对于 关于 至于 由于 因为
因此 所以 如果 只要 只有 除非 无论 不论 不管 即使 既然 虽然 但是 然而 而且 并且 以及 或者 还是 等等 等 吧 吗
呢 啊 呀 哦 嘛 么 不 不是 没 不要 不能 不会 不可 可以 能够 应该 必须 需要 一定 必然 可能 也许 或许 大概 已经
正在 将要 将 曾 曾经 从来 一直 总是 往往 通常 非常 很 更 最 太 十分 比较 相当 特别 尤其 极其 更加 越 又 再 还
只 才 却 并 竟 竟然 居然 果然 难道 何必 何况 况且 不但 不仅 不光 甚至 就是 哪怕 反正 总之 换言之 也就是说 例如
比如 譬如 即 如 同 像 似乎 好像 仿佛 几乎 差不多 大约 左右 上下 前后 里面 外面 上面 下面 前面 后面 中间 旁边
附近 到处 处处 这时 那时 此时 当时 现在 目前 当前 如今 今天 明天 昨天 今年 去年 明年 时候 方面 进一步 逐步
逐渐 渐渐 迅速 快速 慢慢 终于 最终 最后 首先 其次 然后 接着 随后 后来 此外 另外 同时 而 另一方面 一方面 而言
来讲 来说 来看 怎样 怎么 什么 哪里 哪个 哪些 谁 怎 如何 为何 为什么 多少 几 几个 一些 许多 很多 不少 若干
部分 大部分 一部分 全部 整个 各种 种种 一次 两次 再次 多次 不断 继续 起来 出来 下去 上来 过来 过去
""".split()
)

# 词性：明显是虚词的直接排除
FUNCTION_FLAGS = frozenset({"r", "p", "c", "u", "y", "e", "o", "x", "w", "d", "f"})


class WordSpan(NamedTuple):
    word: str
    flag: str
    start: int
    end: int


def init_segmenter(user_dict: Path | str | None = None) -> None:
    """初始化 jieba（线程安全，重复调用无害）。user_dict 每行一个词，可选。"""
    global _READY
    with _LOCK:
        if user_dict is not None and Path(user_dict).exists():
            jieba.load_userdict(str(user_dict))
        jieba.setLogLevel(logging.WARNING)
        _READY = True


def is_punct(word: str) -> bool:
    return bool(PUNCT_RE.match(word))


def is_number(word: str) -> bool:
    return bool(DIGIT_RE.match(word))


def is_content_word(word: str, flag: str | None = None) -> bool:
    """是否算“实词”：非标点、非停用词、词性不是虚词，且长度至少 2（数字除外）。"""
    if len(word) < 2 and not is_number(word):
        return False
    if is_punct(word) or word in STOPWORDS:
        return False
    if flag is not None and flag in FUNCTION_FLAGS:
        return False
    return True


def word_spans(text: str) -> list[WordSpan]:
    """分词并标注词性，返回带字符偏移的词列表（跳过空白）。"""
    spans: list[WordSpan] = []
    pos = 0
    for word, flag in pseg.cut(text):
        if not word.strip():
            continue
        start = text.find(word, pos)
        if start < 0:
            start = pos
        end = min(start + len(word), len(text))
        spans.append(WordSpan(word, flag, start, end))
        pos = end
    return spans


def content_words(text: str) -> list[str]:
    return [w.word for w in word_spans(text) if is_content_word(w.word, w.flag)]


def coarse_class(flag: str) -> str:
    """把词性归成大类，用于挑选同类干扰项。"""
    if flag.startswith("m"):
        return "num"
    if flag.startswith("n") or flag in ("vn", "s", "t", "j"):
        return "noun"
    if flag.startswith("v") or flag.startswith("a"):
        return "verb"
    return "other"
