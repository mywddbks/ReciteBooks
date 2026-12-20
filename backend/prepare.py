"""把书籍文本清洗并切分成句子。

这本书的原始结构（由子代理抽样确认，父代理不直接读正文）：
- 一行一段，段内多句；约 2% 的行在句中被硬断开（行尾是半个词、逗号或分号）；
- 章标题（第一章…）和小节标题（一、…）独立成行；
- 节标题（第X节…）、栏目名（学习要点/本章小结/课后思考/结语）与正文粘在同一行；
- 引语出处（——习近平…（日期））常与下一段或下一个标题粘在同一行；
- 个别引文（书名+出版社+页码）被插进句子中间；
- ①② 是脚注号；1. 只作条目编号；少数列表被压平成一行。

处理顺序：
去行内引文和脚注号 → 拆出行首的出处/栏目名/标题/条目 → 合并硬断行 →
去段内出处 → 分句（超长句再按分号/逗号切开）→ 标注与过滤。

句子类别 kind：
- body / summary（本章小结）/ keypoint（学习要点）：可训练、可挖空；
- heading / question（课后思考）/ source（引语出处）：保留作上下文，不训练、不挖空；
- list（压平列表）/ fragment（残片）/ damaged（引号或书名号不配对）：剔除。
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from . import config
from .tokenizer import Tokenizer

CJK_NUM = "一二三四五六七八九十百千〇零两"
TRAINABLE_KINDS = {"body", "summary", "keypoint"}

LABEL_RE = re.compile(r"^(学习要点|本章小结|课后思考|导论|结语)")
CHAPTER_RE = re.compile(rf"^第[{CJK_NUM}\d]+章")
SECTION_RE = re.compile(rf"^第[{CJK_NUM}\d]+节")
SUBSECTION_RE = re.compile(rf"^[{CJK_NUM}]+、")
ITEM_RE = re.compile(r"^(?P<num>\d{1,2})\.(?!\d)")
INLINE_ITEM_RE = re.compile(r"(?<=[^\d.])\d{1,2}\.(?!\d)")
FOOTNOTE_RE = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫]")
INLINE_CITATION_RE = re.compile(
    r"《[^《》]{1,60}》[，,]?[^。！？《》]{0,30}?"
    r"(?:\d{4}年(?:版)?[，,]?第[0-9一二三四五六七八九十百]+页|\d{4}年第\d+期)。"
)
# 这本书里的“——”都是引语出处；出处前面可能是句号、逗号，也可能是压平列表的末尾，
# 所以不要求前置标点，只要求“——……”以（日期/会议名）收尾。
SOURCE_RE = re.compile(r"(——[^（）《》“”]{2,80}（[^（）]{1,40}）)")
SENTENCE_END_RE = re.compile(r"[。！？]+[”’）》」』]*")
TERMINAL_END_RE = re.compile(r"[。！？][”’）》」』]*$")
NON_TERMINAL_END_RE = re.compile(r"[，、；：—…“‘（《]$")
INNER_PUNCT_RE = re.compile(r"[，、；：,;:]")
NON_CONTENT_RE = re.compile(r"[\s\W_]+", re.UNICODE)

LABEL_NAMES = r"学习要点|本章小结|课后思考|结语"
STRUCT_NAMES = rf"第[{CJK_NUM}\d]+[章节]"
MARKER = rf"(?P<marker>{LABEL_NAMES}|{STRUCT_NAMES})"
# 行中粘连的章标题/节标题：前面是句末标点（可带一个页码）
GLUED_MARKER_RE = re.compile(rf"(?P<end>[。！？][”’）》]?)(?P<page>\d{{1,4}})?(?P<marker>{STRUCT_NAMES})")
# 行中粘连的栏目名：足够独特，不要求前面是句末标点；
# 如果前面是句末标点（可带一个页码），一并匹配，后面统一去掉页码
GLUED_LABEL_RE = re.compile(rf"(?:[。！？][”’）》]?(?:\d{{1,4}})?)?(?P<marker>学习要点|本章小结|课后思考)")
# “结语”常在正文里作普通词（如“导论、结语”），所以它仍要求前置句末标点
GLUED_END_RE = re.compile(rf"(?P<end>[。！？][”’）》]?)(?P<page>\d{{1,4}})?(?P<marker>结语)")
# 行首的页码 + 栏目名/章标题
LEADING_PAGE_RE = re.compile(rf"^\d{{1,4}}(?={MARKER})")
# 段落末尾的页码（紧跟在句末标点之后）
TRAILING_PAGE_RE = re.compile(r"([。！？][”’）》]?)\d{1,4}$")
# 由栏目名和页码组成的片段（用于判断“课后思考199本章小结”应留给 peel 依次剥）
HEAD_LABEL_SEQ_RE = re.compile(rf"^(?:(?:{LABEL_NAMES})\d{{0,4}})+$")
# 标题里如果粘着这些结构，标题到此为止
TITLE_CUT_RE = re.compile(rf"(?:{LABEL_NAMES})|第[{CJK_NUM}\d]+节")

SOFT_LIMIT = 120   # 超过这个长度就尝试按分号切开
HARD_LIMIT = 160   # 超过这个长度就尝试按逗号切开
MIN_PART = 30      # 切开后每部分至少这么长
FRAGMENT_LEN = 45  # 这么长却一个标点都没有的“句子”视为压平列表或残片
MAX_SENTENCE = 200  # 切分之后仍超过这个长度的句子不适合背诵，按残片处理

DEFAULT_LABELS = {
    "学习要点": "keypoints",
    "本章小结": "summary",
    "课后思考": "questions",
    "结语": "chapter",
    "导论": "body",
}
LABEL_BLOCKS = {"body", "keypoints", "questions", "summary", "chapter"}
SECTION_TITLE_MODES = {"override", "inline", "none"}
HEADING_STYLES = {"format", "title"}


@dataclass
class BookProfile:
    """一本书的排版规则。

    默认值就是本仓库自带的这本书（政治理论教材）的特殊排版规则。
    其它书籍可以写一个 JSON 配置文件，通过 `python -m backend.prepare --profile 文件` 指定。
    只写需要改的字段即可，其余沿用默认值。
    """

    name: str = "default"
    labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LABELS))
    chapter_re: str | None = CHAPTER_RE.pattern
    section_re: str | None = SECTION_RE.pattern
    subsection_re: str | None = SUBSECTION_RE.pattern
    item_re: str | None = ITEM_RE.pattern
    inline_item_re: str | None = INLINE_ITEM_RE.pattern
    source_re: str | None = SOURCE_RE.pattern
    section_title_mode: str = "override"  # override / inline / none
    heading_style: str = "format"  # format: 保留“第X章”并补空格；title: 直接用标题文字
    title_cut_re: str | None = TITLE_CUT_RE.pattern
    split_glued: bool = True
    blank_line_paragraphs: bool = False
    strip_footnotes: bool = True
    strip_inline_citations: bool = True
    initial_chapter_title: str = "导论"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BookProfile":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"未知的书籍配置字段: {', '.join(unknown)}")
        data = dict(data)
        if "labels" in data:
            if not isinstance(data["labels"], dict):
                raise ValueError("labels 必须是 {栏目名: 块类型} 的对象")
            labels = {str(k): str(v) for k, v in data["labels"].items()}
            bad = sorted(set(labels.values()) - LABEL_BLOCKS)
            if bad:
                raise ValueError(f"labels 的块类型只能是 {sorted(LABEL_BLOCKS)}，收到 {bad}")
            data["labels"] = labels
        profile = cls(**data)
        profile.validate()
        return profile

    @classmethod
    def from_json(cls, path: Path | str) -> "BookProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("书籍配置文件顶层必须是 JSON 对象")
        return cls.from_dict(data)

    def validate(self) -> None:
        for fname in ("name", "section_title_mode", "heading_style", "initial_chapter_title"):
            if not isinstance(getattr(self, fname), str):
                raise ValueError(f"{fname} 必须是字符串")
        for fname in ("split_glued", "blank_line_paragraphs", "strip_footnotes", "strip_inline_citations"):
            if not isinstance(getattr(self, fname), bool):
                raise ValueError(f"{fname} 必须是 true 或 false")
        if self.section_title_mode not in SECTION_TITLE_MODES:
            raise ValueError(f"section_title_mode 只能是 {sorted(SECTION_TITLE_MODES)}")
        if self.heading_style not in HEADING_STYLES:
            raise ValueError(f"heading_style 只能是 {sorted(HEADING_STYLES)}")
        for fname in ("chapter_re", "section_re", "subsection_re", "item_re", "inline_item_re",
                      "source_re", "title_cut_re"):
            value = getattr(self, fname)
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError(f"{fname} 必须是字符串或 null")
            try:
                pattern = re.compile(value)
            except re.error as exc:
                raise ValueError(f"{fname} 不是合法的正则表达式: {exc}") from exc
            if fname == "source_re" and pattern.groups != 1:
                raise ValueError("source_re 必须恰好有一个捕获组（用于取出出处文本）")
    @cached_property
    def label_re(self) -> re.Pattern[str]:
        if not self.labels:
            return re.compile(r"(?!)")
        names = sorted(self.labels, key=len, reverse=True)
        return re.compile("^(?P<label>" + "|".join(re.escape(n) for n in names) + r")[：:]?")

    @cached_property
    def chapter_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.chapter_re) if self.chapter_re else None

    @cached_property
    def section_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.section_re) if self.section_re else None

    @cached_property
    def subsection_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.subsection_re) if self.subsection_re else None

    @cached_property
    def item_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.item_re) if self.item_re else None

    @cached_property
    def inline_item_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.inline_item_re) if self.inline_item_re else None

    @cached_property
    def source_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.source_re) if self.source_re else None

    @cached_property
    def title_cut_rx(self) -> re.Pattern[str] | None:
        return re.compile(self.title_cut_re) if self.title_cut_re else None


DEFAULT_PROFILE = BookProfile()


def get_profile(profile: BookProfile | str | Path | dict[str, Any] | None) -> BookProfile:
    if profile is None:
        return DEFAULT_PROFILE
    if isinstance(profile, BookProfile):
        return profile
    if isinstance(profile, dict):
        return BookProfile.from_dict(profile)
    if str(profile) == "default":
        return DEFAULT_PROFILE
    return BookProfile.from_json(profile)


def read_book(path: Path | str) -> str:
    """按 utf-8-sig → utf-8 → gb18030 的顺序解码。"""
    data = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", data, 0, 1, "无法用 utf-8 或 gb18030 解码")


def content_len(text: str) -> int:
    """去掉标点和空白后的字符数。"""
    return len(NON_CONTENT_RE.sub("", text))


def clean_line(line: str, profile: BookProfile | None = None) -> str:
    """去脚注号和插在句中的引文。"""
    profile = get_profile(profile)
    text = line.strip()
    if profile.strip_inline_citations:
        text = INLINE_CITATION_RE.sub("", text)
    if profile.strip_footnotes:
        text = FOOTNOTE_RE.sub("", text)
    return text


def split_glued(line: str, profile: BookProfile | None = None) -> list[str]:
    """把行中间粘着的栏目名、章标题、节标题拆成新的段，并去掉夹在中间的页码。

    章/节标题前面通常是句末标点（偶尔加一个页码），例如
    “……？3.……？199本章小结……”；栏目名足够独特，前面没有标点也会拆，
    例如“……残片学习要点1.……”中把残片和“学习要点”分开。
    返回按顺序排列的非空片段。
    """
    profile = get_profile(profile)
    if not profile.split_glued:
        line = line.strip()
        return [line] if line else []
    line = LEADING_PAGE_RE.sub("", line)
    starts: list[int] = []
    for rx in (GLUED_MARKER_RE, GLUED_LABEL_RE, GLUED_END_RE):
        starts.extend(m.start("marker") for m in rx.finditer(line))
    parts: list[str] = []
    pos = 0
    for start in sorted(set(starts)):
        if start < pos:
            continue
        before = line[pos:start]
        if before and HEAD_LABEL_SEQ_RE.fullmatch(before.strip()):
            # “课后思考199本章小结”：不在这里拆，留给 peel 依次剥栏目名和页码
            continue
        parts.append(before)
        pos = start
    parts.append(line[pos:])
    out = []
    for part in parts:
        part = TRAILING_PAGE_RE.sub(r"\1", part).strip()
        if part:
            out.append(part)
    return out


def format_heading(text: str) -> str:
    """章/节标题在编号和题目之间补一个空格，便于显示。"""
    return re.sub(
        rf"^(第[{CJK_NUM}\d]+(?:章|节|回|卷|部|篇|讲|课))\s*", r"\1 ", text.strip()
    )


def _peel_sources(
    heads: list[tuple[str, str]], rest: str, profile: BookProfile
) -> str:
    if profile.source_rx is None:
        return rest
    while True:
        m = profile.source_rx.match(rest)
        if not m:
            return rest
        heads.append(("source", m.group(1)))
        rest = rest[m.end():]


def peel(
    line: str,
    raw_line: str,
    line_no: int,
    overrides: dict[int, dict],
    block: str = "body",
    profile: BookProfile | None = None,
) -> tuple[list[tuple[str, str]], str]:
    """拆出行首的结构成分，返回 (结构成分列表, 剩余正文)。

    结构成分是 (类型, 文本)：source / label / chapter / section / subsection / item。
    line 是清洗后的行，raw_line 是只去掉首尾空白的原始行（标注的前缀按原始行记录）。
    """
    profile = get_profile(profile)
    heads: list[tuple[str, str]] = []
    rest = _peel_sources(heads, line, profile)

    # 栏目名可能连续出现，中间夹着页码，例如“课后思考199本章小结……”
    while True:
        m = profile.label_re.match(rest)
        if not m:
            break
        heads.append(("label", m.group("label")))
        rest = _peel_sources(heads, rest[m.end():], profile)
        rest = LEADING_PAGE_RE.sub("", rest).lstrip()

    if block in ("keypoints", "questions"):
        # 栏目里的编号条目可能多条粘在一行：1.……？2.……？3.……
        while True:
            m = profile.item_rx.match(rest) if profile.item_rx is not None else None
            if not m:
                break
            rest = rest[m.end():]
            nxt = profile.inline_item_rx.search(rest) if profile.inline_item_rx is not None else None
            if nxt is None:
                heads.append(("item", rest.strip()))
                rest = ""
                break
            heads.append(("item", rest[:nxt.start()].strip()))
            rest = rest[nxt.start():]
        if heads and heads[-1][0] == "item" and not rest:
            return heads, ""

    if profile.chapter_rx is not None:
        m = profile.chapter_rx.match(rest)
        if m:
            after = rest[m.end():]
            cut = profile.title_cut_rx.search(after) if profile.title_cut_rx is not None else None
            title = after[:cut.start()] if cut else after
            if profile.heading_style == "format":
                heading = format_heading(m.group(0) + title)
            else:
                heading = title.strip() or m.group(0).strip()
            heads.append(("chapter", heading))
            return heads, after[len(title):]

    if profile.section_rx is not None:
        m = profile.section_rx.match(rest)
        if m:
            marker = m.group(0)
            after = rest[m.end():]
            title = ""
            if profile.section_title_mode == "inline":
                cut = profile.title_cut_rx.search(after) if profile.title_cut_rx is not None else None
                title = after[:cut.start()] if cut else after
                after = after[len(title):]
            elif profile.section_title_mode == "override":
                override = overrides.get(line_no)
                # 节号可能不在行首（前面粘着引语出处），所以在原始行里找标注的前缀
                if override and raw_line.find(override["prefix"]) >= 0:
                    title = after[:override["title_len"]]
                    after = after[override["title_len"]:]
                # 没有标注时只拆出节号，标题文字留在正文里，避免把句子切坏
            if profile.heading_style == "format":
                heading = format_heading(marker + title)
            else:
                heading = title.strip() or marker.strip()
            heads.append(("section", heading))
            return heads, after

    if profile.subsection_rx is not None:
        m = profile.subsection_rx.match(rest)
        if m:
            after = rest[m.end():]
            cut = profile.title_cut_rx.search(after) if profile.title_cut_rx is not None else None
            title = after[:cut.start()] if cut else after
            if profile.heading_style == "format":
                heading = (m.group(0) + title).strip()
            else:
                heading = title.strip() or m.group(0).strip()
            heads.append(("subsection", heading))
            return heads, after[len(title):]

    if profile.item_rx is not None:
        m = profile.item_rx.match(rest)
        if m:
            heads.append(("item", rest[m.end():].strip()))
            return heads, ""

    return heads, rest


def merge_tiny(pieces: Sequence[str], min_content: int = 2) -> list[str]:
    """把只含标点的碎片并入相邻句子。"""
    out: list[str] = []
    for piece in pieces:
        if out and content_len(piece) < min_content:
            out[-1] += piece
        else:
            out.append(piece)
    if len(out) > 1 and content_len(out[0]) < min_content:
        out[1] = out[0] + out[1]
        out.pop(0)
    return out


def split_sentences(text: str) -> list[str]:
    """按句末标点切句，句末的引号和括号归前一句。"""
    pieces: list[str] = []
    start = 0
    for m in SENTENCE_END_RE.finditer(text):
        pieces.append(text[start:m.end()])
        start = m.end()
    if start < len(text):
        pieces.append(text[start:])
    return merge_tiny(pieces)


def _split_at(text: str, sep: str, limit: int, min_part: int) -> list[str]:
    """在离中点最近的分隔符处把长句切成两半，递归到每段都不超过 limit。"""
    if len(text) <= limit or sep not in text:
        return [text]
    positions = [i for i, ch in enumerate(text) if ch == sep]
    middle = len(text) / 2
    cut = min(positions, key=lambda i: abs(i + 1 - middle)) + 1
    if cut < min_part or len(text) - cut < min_part:
        return [text]
    return _split_at(text[:cut], sep, limit, min_part) + _split_at(text[cut:], sep, limit, min_part)


def split_long(text: str) -> list[str]:
    """超长句先按分号切，仍超长再按逗号切；每段至少 MIN_PART 字。"""
    if len(text) <= SOFT_LIMIT:
        return [text]
    parts = _split_at(text, "；", SOFT_LIMIT, MIN_PART)
    out: list[str] = []
    for part in parts:
        if len(part) > HARD_LIMIT:
            out.extend(_split_at(part, "，", SOFT_LIMIT, MIN_PART))
        else:
            out.append(part)
    return out


def _quote_delta(text: str) -> tuple[int, int, int]:
    return (
        text.count("“") - text.count("”"),
        text.count("《") - text.count("》"),
        text.count("（") - text.count("）"),
    )


def ends_incomplete(text: str) -> bool:
    """以逗号、分号、冒号等结尾：说明这段话在段落末尾没写完。"""
    return bool(NON_TERMINAL_END_RE.search(text))


def is_punctuation_free(text: str) -> bool:
    """很长却没有任何标点：多半是被压平的列表或残片。"""
    return content_len(text) >= FRAGMENT_LEN and not INNER_PUNCT_RE.search(text) and "“" not in text


def paragraph_items(
    text: str,
    block: str,
    trailing_fragment: bool = False,
    profile: BookProfile | None = None,
) -> list[tuple[str, str]]:
    """把一段正文拆成 (kind, 文本) 列表；引号/书名号不配对的句子标为 damaged。"""
    profile = get_profile(profile)
    if profile.inline_item_rx is not None and profile.inline_item_rx.search(text):
        return [("list", text.strip())]

    default_kind = "summary" if block == "summary" else "body"
    segments = (
        profile.source_rx.split(text) if profile.source_rx is not None else [text]
    )  # [正文, 出处, 正文, 出处, ...]
    out: list[tuple[str, str]] = []
    state = [0, 0, 0]
    text_segments = 0
    for i, seg in enumerate(segments):
        if i % 2 == 1:
            out.append(("source", seg.strip()))
            state = [0, 0, 0]
            continue
        seg = seg.strip()
        if not seg:
            continue
        text_segments += 1
        first = True
        for raw in split_sentences(seg):
            raw = raw.strip()
            if not raw:
                continue
            if (
                profile.source_rx is not None
                and first
                and raw.startswith("——")
                and len(raw) <= 120
                and "“" not in raw
            ):
                # 不符合“——…（日期）”格式的出处行
                out.append(("source", raw))
                continue
            first = False
            if ends_incomplete(raw):
                # 段落末尾没写完的残句，不再往下切
                out.append(("fragment", raw))
                state = [max(0, v) for v in (a + b for a, b in zip(state, _quote_delta(raw)))]
                continue
            for piece in split_long(raw):
                piece = piece.strip()
                if not piece:
                    continue
                kind = default_kind
                if is_punctuation_free(piece) or len(piece) > MAX_SENTENCE:
                    kind = "fragment"
                state = [a + b for a, b in zip(state, _quote_delta(piece))]
                if any(v < 0 for v in state):
                    kind = "damaged"
                    state = [max(v, 0) for v in state]
                out.append((kind, piece))
    if text_segments and any(v > 0 for v in state) and not text.strip().startswith("“"):
        # 段落结束时引号/书名号/括号仍未闭合：把最后一句标为 damaged
        for j in range(len(out) - 1, -1, -1):
            if out[j][0] not in ("source", "list"):
                out[j] = ("damaged", out[j][1])
                break
    if trailing_fragment and not TERMINAL_END_RE.search(text.strip()):
        # 这一段是被下一个标题/栏目名打断的：末尾未完结的部分标成残片
        for j in range(len(out) - 1, -1, -1):
            if out[j][0] not in ("source", "list"):
                if not TERMINAL_END_RE.search(out[j][1]):
                    out[j] = ("fragment", out[j][1])
                break
    return out


def load_overrides(path: Path | str | None) -> dict[int, dict]:
    """读取节标题长度标注：{行号: {"prefix": ..., "title_len": ...}}。"""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(s["line"]): s for s in data.get("sections", [])}


def load_line_transfers(path: Path | str | None) -> list[dict]:
    """读取原始书换行错位的人工标注：把某行开头的若干字符移到上一行末尾。"""
    if path is None or not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        {
            "line": int(t["line"]),
            "to_line": int(t["to_line"]),
            "chars": int(t.get("chars", 1)),
        }
        for t in data.get("transfers", [])
    ]


def apply_line_transfers(raw_lines: list[str], transfers: Sequence[dict]) -> None:
    """在清洗前修正原文的换行错位（行号从 1 开始）。"""
    for t in transfers:
        src = t["line"] - 1
        dst = t["to_line"] - 1
        n = t.get("chars", 1)
        if 0 <= src < len(raw_lines) and 0 <= dst < len(raw_lines) and n > 0:
            moved = raw_lines[src][:n]
            raw_lines[src] = raw_lines[src][n:]
            raw_lines[dst] += moved


def parse_book(
    text: str,
    overrides: dict[int, dict] | None = None,
    line_transfers: Sequence[dict] | None = None,
    profile: BookProfile | str | Path | dict[str, Any] | None = None,
) -> dict:
    """解析全文，返回 {"stats", "chapters", "sentences"}。"""
    profile = get_profile(profile)
    overrides = overrides or {}
    raw_lines = [line.strip() for line in text.splitlines()]
    apply_line_transfers(raw_lines, line_transfers or [])
    lines = [clean_line(line, profile) for line in raw_lines]

    items: list[dict] = []
    chapters: list[dict] = [{"id": 0, "title": profile.initial_chapter_title}]
    chapter_id, chapter_title = 0, profile.initial_chapter_title
    section_no, section_title = 0, ""
    subsection_title = ""
    block = "body"
    para_id = 0
    pending = ""
    pending_line = 0
    counters: Counter[str] = Counter()

    def add_item(kind: str, text: str, line_no: int, para: int | None, position: str) -> dict:
        item = {
            "id": len(items),
            "text": text,
            "kind": kind,
            "trainable": kind in TRAINABLE_KINDS,
            "line": line_no,
            "para_id": para,
            "position": position,
            "chapter": chapter_id,
            "chapter_title": chapter_title,
            "section": section_no,
            "section_title": section_title,
            "subsection": subsection_title,
            "block": block,
        }
        items.append(item)
        return item

    def add_paragraph(text: str, line_no: int, trailing_fragment: bool = False) -> None:
        nonlocal para_id
        para_id += 1
        parts = paragraph_items(text, block, trailing_fragment, profile)
        sentences = [p for p in parts if p[0] != "source"]
        for i, (kind, piece) in enumerate(parts):
            if kind == "source":
                add_item(kind, piece, line_no, None, "middle")
                continue
            if kind == "list":
                position = "middle"
            elif len(sentences) == 1:
                position = "first"
            elif i == 0:
                position = "first"
            elif i == len(parts) - 1:
                position = "last"
            else:
                position = "middle"
            add_item(kind, piece, line_no, para_id, position)

    def flush(trailing_fragment: bool = False) -> None:
        nonlocal pending
        if pending:
            add_paragraph(pending, pending_line, trailing_fragment)
            pending = ""

    segments: list[tuple[int, str, str]] = []
    for line_no, (line, raw_line) in enumerate(zip(lines, raw_lines), start=1):
        if profile.blank_line_paragraphs and not line:
            # 保留空行标记，收到空行时结束当前段落
            segments.append((line_no, "", raw_line))
            continue
        for part in split_glued(line, profile):
            segments.append((line_no, part, raw_line))

    for line_no, line, raw_line in segments:
        if not line:
            if profile.blank_line_paragraphs:
                flush()
            continue
        heads, rest = peel(line, raw_line, line_no, overrides, block, profile)
        if pending and heads:
            flush(trailing_fragment=True)
        if not heads and rest and block in ("keypoints", "questions"):
            prev = items[-1] if items else None
            if (
                prev is not None
                and prev["kind"] in ("keypoint", "question")
                and not TERMINAL_END_RE.search(prev["text"])
                and len(rest) <= 40
                and not rest.startswith("——")
            ):
                # 上一条没写完，这一行是它的续行
                prev["text"] += rest
                continue
        for kind, seg in heads:
            if kind == "source":
                add_item("source", seg, line_no, None, "middle")
            elif kind == "label":
                add_item("heading", seg, line_no, None, "middle")
                block_name = profile.labels.get(seg, "body")
                if block_name == "chapter":
                    chapter_id += 1
                    chapter_title = seg
                    chapters.append({"id": chapter_id, "title": chapter_title})
                    section_no, section_title, subsection_title = 0, "", ""
                    block = "body"
                else:
                    block = block_name
            elif kind == "chapter":
                chapter_id += 1
                chapter_title = seg
                chapters.append({"id": chapter_id, "title": chapter_title})
                section_no, section_title, subsection_title = 0, "", ""
                block = "body"
                add_item("heading", seg, line_no, None, "middle")
            elif kind == "section":
                section_no += 1
                section_title = seg
                subsection_title = ""
                block = "body"
                if not seg.split(" ", 1)[-1]:
                    counters["section_without_title"] += 1
                add_item("heading", seg, line_no, None, "middle")
            elif kind == "subsection":
                subsection_title = seg
                block = "body"
                add_item("heading", seg, line_no, None, "middle")
            elif kind == "item":
                item_kind = {"keypoints": "keypoint", "questions": "question"}.get(block, "body")
                if item_kind == "body":
                    add_paragraph(seg, line_no)
                else:
                    add_item(item_kind, seg, line_no, None, "middle")
        if not rest:
            continue
        if pending:
            pending += rest
            counters["joined_lines"] += 1
        else:
            pending, pending_line = rest, line_no
        if TERMINAL_END_RE.search(pending):
            flush()
    flush()

    for ch in chapters:
        ch["n_sentences"] = sum(
            1 for it in items if it["chapter"] == ch["id"] and it["trainable"]
        )

    kinds = Counter(it["kind"] for it in items)
    lengths = sorted(len(it["text"]) for it in items if it["trainable"])

    def pct(p: float) -> int:
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0

    stats = {
        "profile": profile.name,
        "lines": len(lines),
        "joined_lines": counters["joined_lines"],
        "section_without_title": counters["section_without_title"],
        "paragraphs": para_id,
        "items": len(items),
        "kinds": dict(kinds),
        "trainable": sum(1 for it in items if it["trainable"]),
        "trainable_chars": sum(lengths),
        "sentence_len": {"min": lengths[0] if lengths else 0, "p50": pct(0.5), "p95": pct(0.95), "max": lengths[-1] if lengths else 0},
    }
    return {"stats": stats, "chapters": chapters, "sentences": items}


def build_parser_stats(result: dict) -> str:
    s = result["stats"]
    return (
        f"lines={s['lines']} joined={s['joined_lines']} paragraphs={s['paragraphs']} "
        f"items={s['items']} trainable={s['trainable']} chars={s['trainable_chars']} "
        f"len={s['sentence_len']} kinds={s['kinds']} sections_without_title={s['section_without_title']}"
    )


def prepare(
    book_path: Path | str,
    overrides_path: Path | str | None = None,
    line_fixes_path: Path | str | None = None,
    profile: BookProfile | str | Path | dict[str, Any] | None = None,
    *,
    train_book_path: Path | str | None = None,
    train_overrides_path: Path | str | None = None,
    train_line_fixes_path: Path | str | None = None,
    train_profile: BookProfile | str | Path | dict[str, Any] | None = None,
) -> dict:
    """读取训练书和考题书 → 解析 → 写句子数据与词表。

    ``book_path`` 是考题（背诵）书；``train_book_path`` 省略时，同一个文件
    同时作为训练集和考题。只输入一本书时，两个句子文件内容相同，词表也由
    它统计；输入两本书时，``sentences.json`` 保存考题书，``train_sentences.json``
    保存训练书，``tokenizer.json`` 只根据训练书统计，模型也只在训练书上训练。

    返回考题书的解析结果，顶层附带 ``train_book``、``exam_book``、
    ``train_profile`` 和 ``train_stats`` 供调用方和页面展示使用。
    """
    profile = get_profile(profile)
    exam_path = Path(book_path)
    text = read_book(exam_path)
    overrides = load_overrides(overrides_path) if profile.section_title_mode == "override" else {}
    exam_result = parse_book(
        text,
        overrides,
        load_line_transfers(line_fixes_path),
        profile=profile,
    )
    exam_result["book"] = exam_path.name
    exam_result["profile"] = profile.name

    reuse_exam = train_book_path is None
    if not reuse_exam:
        train_path = Path(train_book_path)
        reuse_exam = (
            train_profile is None
            and train_overrides_path is None
            and train_line_fixes_path is None
            and train_path.expanduser().resolve() == exam_path.expanduser().resolve()
        )
    if reuse_exam:
        train_path = exam_path
        train_result = exam_result
    else:
        train_path = Path(train_book_path)
        train_profile_obj = get_profile(train_profile) if train_profile is not None else profile
        train_overrides = (
            load_overrides(train_overrides_path)
            if train_profile_obj.section_title_mode == "override"
            else {}
        )
        train_result = parse_book(
            read_book(train_path),
            train_overrides,
            load_line_transfers(train_line_fixes_path),
            profile=train_profile_obj,
        )
        train_result["book"] = train_path.name
        train_result["profile"] = train_profile_obj.name

    # 词表和模型都必须只来自训练书；考题书只影响题目、重要性和学习顺序。
    tokenizer = Tokenizer.build(
        [it["text"] for it in train_result["sentences"] if it["trainable"]], min_freq=1
    )
    tokenizer.save(config.TOKENIZER_PATH)

    for result in (exam_result, train_result):
        result["stats"]["vocab"] = tokenizer.vocab_size
        result["stats"]["tokens"] = sum(
            len(tokenizer.encode(it["text"])) for it in result["sentences"] if it["trainable"]
        )
        result["exam_book"] = exam_path.name
        result["train_book"] = train_path.name

    config.SENTENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.TRAIN_SENTENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    exam_result["train_profile"] = train_result["profile"]
    exam_result["train_stats"] = dict(train_result["stats"])
    config.SENTENCES_PATH.write_text(json.dumps(exam_result, ensure_ascii=False), encoding="utf-8")
    config.TRAIN_SENTENCES_PATH.write_text(
        json.dumps(train_result, ensure_ascii=False), encoding="utf-8"
    )
    return exam_result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="清洗训练书和考题书并切分成句子")
    parser.add_argument(
        "--book",
        "--exam-book",
        dest="book",
        default=str(config.BOOK_PATH),
        help="考题/背诵书；只传这一本书时它同时作为训练集和考题",
    )
    parser.add_argument(
        "--train-book",
        default=None,
        help="训练用书；省略时与 --book 为同一本书",
    )
    parser.add_argument(
        "--overrides",
        default=None,
        help="节标题长度标注文件；默认书使用 data/section_overrides.json，不存在时按保守策略处理",
    )
    parser.add_argument(
        "--line-fixes",
        default=None,
        help="原始书换行错位修正标注文件；默认书使用 data/line_fixes.json，不存在时不修正",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="考题书的排版配置 JSON（见 profiles/plain.json）；不指定则使用内置的默认书规则",
    )
    parser.add_argument(
        "--train-profile",
        default=None,
        help="训练书的排版配置；省略时沿用考题书的配置（同一本书时完全复用解析结果）",
    )
    parser.add_argument(
        "--train-overrides",
        default=None,
        help="训练书的节标题长度标注文件；显式给出 --train-profile 时不会自动套用默认标注",
    )
    parser.add_argument(
        "--train-line-fixes",
        default=None,
        help="训练书的换行错位修正文件；显式给出 --train-profile 时不会自动套用默认标注",
    )
    args = parser.parse_args(argv)
    profile = get_profile(args.profile)
    profile_is_default = args.profile is None or str(args.profile) == "default"
    if args.overrides is not None:
        overrides = args.overrides
    elif profile_is_default and profile.section_title_mode == "override":
        overrides = str(config.DATA_DIR / "section_overrides.json")
    else:
        overrides = None
    if args.line_fixes is not None:
        line_fixes = args.line_fixes
    elif profile_is_default:
        line_fixes = str(config.DATA_DIR / "line_fixes.json")
    else:
        line_fixes = None

    if args.train_book is None:
        result = prepare(args.book, overrides, line_fixes, profile=profile)
    else:
        same_path = (
            Path(args.train_book).expanduser().resolve()
            == Path(args.book).expanduser().resolve()
        )
        if (
            same_path
            and args.train_profile is None
            and args.train_overrides is None
            and args.train_line_fixes is None
        ):
            # 显式传了同一本书且没有训练专用标注：与上一行“只传一本书”等价。
            result = prepare(args.book, overrides, line_fixes, profile=profile)
        else:
            train_profile = (
                get_profile(args.train_profile) if args.train_profile is not None else profile
            )
            # data/ 下的自动标注只属于默认书；不能套到另一本书的相同行号上。
            train_profile_is_default = (
                (args.train_profile is None and profile_is_default)
                or (
                    args.train_profile is not None
                    and str(args.train_profile) == "default"
                )
            )
            use_train_defaults = (
                train_profile_is_default
                and Path(args.train_book).expanduser().resolve()
                == Path(config.BOOK_PATH).expanduser().resolve()
            )
            if args.train_overrides is not None:
                train_overrides = args.train_overrides
            elif use_train_defaults and train_profile.section_title_mode == "override":
                train_overrides = str(config.DATA_DIR / "section_overrides.json")
            else:
                train_overrides = None
            if args.train_line_fixes is not None:
                train_line_fixes = args.train_line_fixes
            elif use_train_defaults:
                train_line_fixes = str(config.DATA_DIR / "line_fixes.json")
            else:
                train_line_fixes = None
            result = prepare(
                args.book,
                overrides,
                line_fixes,
                profile=profile,
                train_book_path=args.train_book,
                train_overrides_path=train_overrides,
                train_line_fixes_path=train_line_fixes,
                train_profile=args.train_profile,
            )
    print(f"profile={profile.name}")
    print(build_parser_stats(result))
    print(f"vocab={result['stats']['vocab']} tokens={result['stats']['tokens']}")
    print(f"train_book={result['train_book']} exam_book={result['exam_book']}")
    if result["train_book"] != result["book"]:
        print(f"train_profile={result['train_profile']}")
        print("train " + build_parser_stats({"stats": result["train_stats"]}))
        print(
            f"train_vocab={result['train_stats']['vocab']} "
            f"train_tokens={result['train_stats']['tokens']}"
        )
    print(
        f"wrote {config.SENTENCES_PATH}, {config.TRAIN_SENTENCES_PATH} "
        f"and {config.TOKENIZER_PATH}"
    )


if __name__ == "__main__":
    main()
