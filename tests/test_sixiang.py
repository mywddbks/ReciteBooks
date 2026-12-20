from pathlib import Path

import pytest

from backend.prepare import BookProfile, parse_book, read_book
from backend.sixiang import flatten_columns, preprocess_sixiang


ROOT = Path(__file__).resolve().parent.parent
RAW_BOOK = ROOT / "sxddyfz.txt"
PROFILE = ROOT / "profiles" / "sixiang.json"


def test_flatten_columns_joins_hard_wraps_and_keeps_numbering():
    lines = [
        "思考讨论",
        "",
        "1.第一题上半",
        "句。",
        "2.第二题。",
        "",
        "文献阅读",
        "1.文献条目",
        "的续行。",
        "第二章 下一章",
        "第一章的正文不压平。",
    ]
    output, merged, blank_removed = flatten_columns(lines)
    assert output == [
        "思考讨论",
        "1.第一题上半句。",
        "2.第二题。",
        "文献阅读",
        "1.文献条目的续行。",
        "第二章 下一章",
        "第一章的正文不压平。",
    ]
    assert (merged, blank_removed) == (2, 2)


def test_flatten_columns_rejects_text_before_first_item():
    with pytest.raises(ValueError, match="不属于任何编号条目"):
        flatten_columns(["思考讨论", "孤立的题干尾巴"])


def test_sixiang_rejects_unreviewed_edition():
    with pytest.raises(ValueError, match="原始文本应有"):
        preprocess_sixiang("只有一行")


@pytest.mark.skipif(not RAW_BOOK.exists(), reason="真实 OCR 源文本不在仓库中")
def test_sixiang_preprocess_and_parse_real_book():
    result = preprocess_sixiang(read_book(RAW_BOOK))
    assert result.stats.headers_removed == 184
    assert result.stats.footnotes_removed == 38
    assert result.stats.dot_noise_removed == 161
    assert result.stats.unrecoverable_ocr_lines_removed == 46
    assert result.stats.duplicate_ocr_lines_removed == 23
    assert result.stats.glued_headings_split == 2
    assert result.stats.ocr_typos_fixed == 2
    assert result.stats.residual_noise_lines_removed == 6
    assert result.stats.page_number_noise_removed == 8
    assert result.stats.output_lines == 1944

    parsed = parse_book(result.text, profile=PROFILE)
    stats = parsed["stats"]
    assert stats["profile"] == "sixiang"
    assert stats["lines"] == 1944
    assert stats["section_without_title"] == 0
    assert stats["items"] == 3337
    assert stats["kinds"] == {
        "heading": 100,
        "body": 3125,
        "source": 50,
        "fragment": 10,
        "question": 33,
        "damaged": 19,
    }

    chapters = [c["title"] for c in parsed["chapters"]]
    assert len(chapters) == 8
    assert chapters[0] == "正文"
    assert chapters[1].startswith("绪论")
    assert [c[:3] for c in chapters[2:]] == ["第一章", "第二章", "第三章", "第四章", "第五章", "第六章"]

    items = parsed["sentences"]
    trainable = [it for it in items if it["trainable"]]
    assert {it["kind"] for it in trainable} == {"body"}
    assert len(trainable) == stats["trainable"] == 3125
    assert stats["trainable_chars"] == 151156

    # 栏目整体不可训练，思考题／文献的硬折行不能漏成正文。
    assert {it["kind"] for it in items if it["block"] == "questions"} == {"heading", "question"}
    assert not any(it["block"] == "questions" and it["trainable"] for it in items)
    assert not any("不少困难和挫折" in it["text"] for it in trainable)
    assert not any(it["kind"] == "body" and "文献阅读" in it["text"] for it in items)

    profile = BookProfile.from_json(PROFILE)
    subsection_titles = [line for line in result.text.splitlines() if profile.subsection_rx.match(line)]
    # 两处粘连标题还原后共 61 个小节；没有收进伪标题或损坏残文。
    assert len(subsection_titles) == 61
    assert "四、坚持立足中国又面向世界" in subsection_titles
    assert "三、借鉴人类文明优秀道德成果" in subsection_titles
    for marker in (
        "入也中请", "宋么位过", "U634E90", "本坚三大记律", "记律八项注息",
        "7118", "十九届四中全", "十九届五中全", "十八属四中全",
        "◆", "↓", "第三竞磁", "第二意迫求", "第二弃追求", "210筑六章",
        "第五登", "第五章道守", "..164", "..40", "..56", "..90",
        "..156", "..176", "..232",
    ):
        assert not any(marker in it["text"] for it in trainable)
    # 重复页不能留下两份相同知识点；保留的后一份补全了长段。
    assert sum("群芳竞" in it["text"] for it in trainable) == 1
    assert any("群芳竞艳" in it["text"] and "让世界文明百花园" in it["text"] for it in trainable)
    assert any(it["text"].endswith("增强历史自觉和历史自信。") for it in trainable)
    assert any(it["text"].endswith("无愧于人民、无愧于先辈的业绩。") for it in trainable)
    assert not any(ch in it["text"] for it in items for ch in "①②③④⑤")

    # 二次质检后的清洗不能把坏页眉旁的有效正文一起删掉。
    for restored in (
        "信念具有多样性。",
        "树立敢于突破陈规、大胆探索未知、勇于创新创造的思想观念",
        "必须有一个总揽全局、牵引各方的总抓手",
        "人类文化和文明发展进步的过程表明",
        "马克思这种崇高的职业理想，值得大学生择业和创业时去学习和追求。",
        "追求精神境界，向往理想人格。",
        "法律至上。",
    ):
        assert any(restored in it["text"] for it in trainable)
