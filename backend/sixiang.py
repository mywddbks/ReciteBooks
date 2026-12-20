"""《思想道德与法治》原始 OCR 文本的只读派生预处理。

原书的页眉、脚注和栏内硬折行会干扰通用分段器；本模块只在内存中生成
一份干净的派生文本，交给 ``backend.prepare.parse_book`` 与 ``profiles/sixiang.json``。
原始 ``sxddyfz.txt`` 不会被修改。
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


RAW_LINE_COUNT = 2671
BODY_START = 146
BODY_END = 2635

CHAPTER_LINES = {146, 253, 557, 815, 1171, 1500, 2080}
SECTION_LINES = {
    255, 324, 418, 560, 634, 716, 818, 928, 1049,
    1174, 1323, 1444, 1503, 1656, 1801, 2083, 2152, 2334, 2446,
}
LABEL_LINES = {
    238: "思考讨论", 245: "文献阅读",
    536: "思考讨论", 542: "文献阅读",
    795: "思考讨论", 801: "文献阅读",
    1156: "思考讨论", 1159: "文献阅读",
    1479: "思考讨论", 1488: "文献阅读",
    2065: "思考讨论", 2070: "文献阅读",
    2617: "思考讨论", 2628: "文献阅读",
}
NUMERIC_NOISE_LINES = {756: "65", 878: "77", 2176: "7118"}
# 这些行的 OCR 已损坏到无法可靠还原，整块隔离，避免残文进入训练集。
UNRECOVERABLE_LINES = (
    (1407, 1412),  # 正文整段乱码
    (1751, 1759),  # “三大纪律八项注意”历史文献残页
    (2164, 2180),  # 法治建设大事记整张时间表串栏
    (2192, 2205),  # “十一个坚持”导图 OCR 串行
)
# 同一页被连续采集两次；保留更完整的后一份，删除前一份及其错位标题。
DUPLICATE_LINES = ((1795, 1817),)
# 二次质检定位到的残余 OCR 页眉、伪标题：整行不可靠，下一行仍保有完整正文。
RESIDUAL_NOISE_LINES = frozenset({584, 632, 1111, 1794, 1942, 2276})
# 两处真小节标题粘在正文尾部；分开后分别保留正文与标题。
GLUED_HEADINGS = {
    1017: "四、坚持立足中国又面向世界",
    1791: "三、借鉴人类文明优秀道德成果",
}
# 保留的第二份重复页中一个已由前一份交叉确认的 OCR 错字。
TEXT_REPAIRS = {
    1821: ("群芳竟艳", "群芳竞艳"),
    1945: ("↓马克思", "马克思"),  # 导图箭头混入“马克思这种崇高的职业理想”
}

_STRUCT_RE = re.compile(r"第[一二三四五六七八九十百千零〇两\d]+[章节]")
# 与 profiles/sixiang.json 的 subsection_re 一致；损坏的伪标题已整块隔离。
_SUBSECTION_RE = re.compile(r"^[一二三四五六七八九十百]+、")
_ITEM_RE = re.compile(r"^\d{1,2}\.(?!\d)")
_DOT_NOISE_RE = re.compile(r"^[.．·\s]+$")
_PAGE_NUMBER_NOISE_RE = re.compile(r"^\.\.\d+$")
_FOOTNOTE_START_RE = re.compile(r"^[①-⑮]")


@dataclass
class PreprocessStats:
    raw_lines: int
    body_lines: int
    headers_removed: int
    footnotes_removed: int
    dot_noise_removed: int
    standalone_labels_removed: int
    standalone_signatures_removed: int
    numeric_noise_removed: int
    unrecoverable_ocr_lines_removed: int
    duplicate_ocr_lines_removed: int
    glued_headings_split: int
    ocr_typos_fixed: int
    residual_noise_lines_removed: int
    page_number_noise_removed: int
    lines_after_clean: int
    continuation_lines_merged: int
    blank_lines_removed_in_columns: int
    output_lines: int


@dataclass
class PreprocessResult:
    text: str
    stats: PreprocessStats


def _validate_edition(raw_lines: list[str]) -> None:
    """版本不符时立即失败，避免把为这一版核过的行号套到另一份文本。"""
    if len(raw_lines) != RAW_LINE_COUNT:
        raise ValueError(
            f"《思想道德与法治》原始文本应有 {RAW_LINE_COUNT} 行，实际 {len(raw_lines)} 行；"
            "请确认是已审计的 OCR 版本"
        )
    for line_no in CHAPTER_LINES:
        prefix = "绪论" if line_no == 146 else "第"
        if not raw_lines[line_no - 1].startswith(prefix):
            raise ValueError(f"原书第 {line_no} 行不是已核对的章标题：{raw_lines[line_no - 1][:30]!r}")
    for line_no in SECTION_LINES:
        if not raw_lines[line_no - 1].startswith("第") or "节" not in raw_lines[line_no - 1][:5]:
            raise ValueError(f"原书第 {line_no} 行不是已核对的节标题：{raw_lines[line_no - 1][:30]!r}")
    for line_no, expected in LABEL_LINES.items():
        actual = raw_lines[line_no - 1].strip().lstrip(".．·").strip()
        if actual != expected:
            raise ValueError(f"原书第 {line_no} 行应为栏目标签 {expected!r}，实际 {actual!r}")
    for line_no, expected in NUMERIC_NOISE_LINES.items():
        if raw_lines[line_no - 1].strip() != expected:
            raise ValueError(f"原书第 {line_no} 行应为孤立数字 {expected!r}，实际 {raw_lines[line_no - 1]!r}")
    for line_no, heading in GLUED_HEADINGS.items():
        if not raw_lines[line_no - 1].rstrip().endswith(heading):
            raise ValueError(f"原书第 {line_no} 行末尾应为被粘连的小节标题 {heading!r}")
    for line_no, (old, new) in TEXT_REPAIRS.items():
        if raw_lines[line_no - 1].count(old) != 1:
            raise ValueError(f"原书第 {line_no} 行应恰有一处待校订 OCR 片段 {old!r}")
def flatten_columns(lines: list[str]) -> tuple[list[str], int, int]:
    """压平思考讨论／文献阅读中的硬折行；返回文本行、合并行数、删除空行数。

    ``lines`` 是清理后的行，不含原书行号。真实章、节、小节目录之外的编号
    条目保留行首 ``1.``；非空续行直接贴回上一个条目，不引入空格。
    """
    output: list[str] = []
    in_columns = False
    current: int | None = None
    merged = 0
    blank_removed = 0
    for line in lines:
        if line in LABEL_LINES.values():
            output.append(line)
            in_columns = True
            current = None
            continue
        if _STRUCT_RE.match(line) or _SUBSECTION_RE.match(line):
            output.append(line)
            in_columns = False
            current = None
            continue
        if not in_columns:
            output.append(line)
            continue
        if not line:
            blank_removed += 1
            continue
        if _ITEM_RE.match(line):
            output.append(line)
            current = len(output) - 1
        elif current is None:
            raise ValueError(f"栏目区域内出现了不属于任何编号条目的文本：{line[:50]!r}")
        else:
            output[current] += line
            merged += 1
    return output, merged, blank_removed


def preprocess_sixiang(text: str) -> PreprocessResult:
    """截取正文并清除页眉、脚注、独立噪声，再压平两个栏目。"""
    original = [line.strip() for line in text.splitlines()]
    _validate_edition(original)

    cleaned: list[str] = []
    headers = footnotes = dots = labels = signatures = numbers = 0
    garbage = duplicates = glued = repairs = residual = pages = 0
    for line_no in range(BODY_START, BODY_END + 1):
        line = original[line_no - 1]
        if any(start <= line_no <= end for start, end in UNRECOVERABLE_LINES):
            garbage += 1
            continue
        if any(start <= line_no <= end for start, end in DUPLICATE_LINES):
            duplicates += 1
            continue
        if line_no in RESIDUAL_NOISE_LINES:
            residual += 1
            continue
        if line_no in GLUED_HEADINGS:
            heading = GLUED_HEADINGS[line_no]
            cleaned.append(line.removesuffix(heading).rstrip())
            cleaned.append(heading)
            glued += 1
            continue
        if line_no in TEXT_REPAIRS:
            old, new = TEXT_REPAIRS[line_no]
            line = line.replace(old, new, 1)
            repairs += 1
        if line_no in LABEL_LINES:
            cleaned.append(LABEL_LINES[line_no])
            continue
        if line_no in CHAPTER_LINES or line_no in SECTION_LINES:
            cleaned.append(line)
            continue
        if _STRUCT_RE.search(line) or "文献阅读" in line or "绪论担当" in line:
            headers += 1
            continue
        if _FOOTNOTE_START_RE.match(line):
            footnotes += 1
            continue
        if _DOT_NOISE_RE.fullmatch(line):
            # 空字符串不满足 fullmatch（+ 至少一个字符），因此不会删除段间空行。
            dots += 1
            continue
        if _PAGE_NUMBER_NOISE_RE.fullmatch(line):
            # 例如 "..164"；仅删点号加整串数字的独立噪声行，不碰正文数字。
            pages += 1
            continue
        if line in {"图说", "明辨"}:
            labels += 1
            continue
        if line == "习近平":
            signatures += 1
            continue
        if line_no in NUMERIC_NOISE_LINES and line == NUMERIC_NOISE_LINES[line_no]:
            numbers += 1
            continue
        cleaned.append(line)

    flattened, merged, blank_removed = flatten_columns(cleaned)
    stats = PreprocessStats(
        raw_lines=len(original),
        body_lines=BODY_END - BODY_START + 1,
        headers_removed=headers,
        footnotes_removed=footnotes,
        dot_noise_removed=dots,
        standalone_labels_removed=labels,
        standalone_signatures_removed=signatures,
        numeric_noise_removed=numbers,
        unrecoverable_ocr_lines_removed=garbage,
        duplicate_ocr_lines_removed=duplicates,
        glued_headings_split=glued,
        ocr_typos_fixed=repairs,
        residual_noise_lines_removed=residual,
        page_number_noise_removed=pages,
        lines_after_clean=len(cleaned),
        continuation_lines_merged=merged,
        blank_lines_removed_in_columns=blank_removed,
        output_lines=len(flattened),
    )
    return PreprocessResult(text="\n".join(flattened) + "\n", stats=stats)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成《思想道德与法治》的干净派生文本（不改原书）")
    parser.add_argument("--book", default="sxddyfz.txt", help="已核对的原始 OCR 文本")
    parser.add_argument("--out", default=None, help="派生文本输出路径；省略时只做校验并打印统计")
    args = parser.parse_args(argv)
    raw = Path(args.book).read_text(encoding="utf-8-sig")
    result = preprocess_sixiang(raw)
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.text, encoding="utf-8")
    print(json.dumps(asdict(result.stats), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
