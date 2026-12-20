import json

from backend.prepare import (
    clean_line,
    ends_incomplete,
    load_line_transfers,
    load_overrides,
    parse_book,
    peel,
    split_long,
    split_sentences,
)


def test_clean_line_removes_citation_and_footnote():
    line = "把政治建设纳入党的建设总体布《习近平关于全面从严治党论述摘编》，中央文献出版社2016年版，第13页。局并摆在首位①"
    assert clean_line(line) == "把政治建设纳入党的建设总体布局并摆在首位"
    assert clean_line("参见《求是》2021年第24期。") == "参见"


def test_peel_structures():
    heads, rest = peel("学习要点1.第一条要点", "学习要点1.第一条要点", 1, {})
    assert heads == [("label", "学习要点"), ("item", "第一条要点")]
    assert rest == ""

    heads, rest = peel(
        "——习近平在中央人才工作会议上的讲话（2021年9月27日）二、标题二",
        "——习近平在中央人才工作会议上的讲话（2021年9月27日）二、标题二",
        2,
        {},
    )
    assert heads == [("source", "——习近平在中央人才工作会议上的讲话（2021年9月27日）"), ("subsection", "二、标题二")]
    assert rest == ""

    heads, rest = peel("第一章新时代坚持和发展中国特色社会主义", "第一章新时代坚持和发展中国特色社会主义", 3, {})
    assert heads == [("chapter", "第一章 新时代坚持和发展中国特色社会主义")]

    overrides = {5: {"prefix": "第一节方向", "title_len": 13}}
    line = "第一节方向决定道路，道路决定命运道路问题是关系党的事业兴衰成败第一位的问题。"
    heads, rest = peel(line, line, 5, overrides)
    assert heads == [("section", "第一节 方向决定道路，道路决定命运")]
    assert rest == "道路问题是关系党的事业兴衰成败第一位的问题。"

    # 没有标注时只拆出“第X节”，其余留在正文里
    heads, rest = peel(line, line, 5, {})
    assert heads == [("section", "第一节 ")]
    assert rest == "方向决定道路，道路决定命运道路问题是关系党的事业兴衰成败第一位的问题。"


def test_split_sentences():
    text = "他说：“这样做是对的。”然后离开了。我们继续前进"
    assert split_sentences(text) == ["他说：“这样做是对的。”", "然后离开了。", "我们继续前进"]
    assert split_sentences("真的吗？！是的。") == ["真的吗？！", "是的。"]


def test_split_long():
    text = "；".join(["甲" * 61 for _ in range(4)])
    parts = split_long(text)
    assert len(parts) == 4
    assert "".join(parts) == text
    assert all(len(p) <= 120 for p in parts)
    assert split_long("短句子。") == ["短句子。"]
    # 分隔符太靠近两端时不切
    assert split_long("甲" * 60 + "；乙。") == ["甲" * 60 + "；乙。"]


def test_ends_incomplete():
    assert ends_incomplete("主要有以下几个方面：")
    assert ends_incomplete("一是坚持党的领导，")
    assert not ends_incomplete("坚持党的领导。")


def test_parse_book(sample_book, tmp_path):
    overrides = {5: {"prefix": "第一节方向", "title_len": 13}}
    result = parse_book(sample_book, overrides)
    items = result["sentences"]
    by_kind = {}
    for it in items:
        by_kind.setdefault(it["kind"], []).append(it)

    assert [it["text"] for it in by_kind["body"]] == [
        "时代是思想之母，实践是理论之源。",
        "当代中国正经历着深刻变化。",
        "道路问题是关系党的事业兴衰成败第一位的问题。",
        "党和人民走过了一段极不平凡的历程。",
    ]
    assert [it["text"] for it in by_kind["keypoint"]] == [
        "中国特色社会主义是历史和人民的选择",
        "新时代伟大变革及其里程碑意义",
    ]
    assert [it["text"] for it in by_kind["summary"]] == ["本章围绕一个主题展开，得出一个重要结论。"]
    assert [it["text"] for it in by_kind["question"]] == [
        "如何认识中国最大的国情？",
        "为什么要坚持党的领导？",
    ]
    assert [it["text"] for it in by_kind["source"]] == [
        "——习近平在中央人才工作会议上的讲话（2021年9月27日）"
    ]
    assert [it["text"] for it in by_kind["list"]] == [
        "我国国家制度和国家治理体系的显著优势1.坚持党的集中统一领导"
    ]
    assert [it["text"] for it in by_kind["heading"]] == [
        "导论",
        "一、标题一",
        "第一章 新时代坚持和发展中国特色社会主义",
        "第一节 方向决定道路，道路决定命运",
        "二、标题二",
        "学习要点",
        "本章小结",
        "课后思考",
        "结语",
    ]
    assert {it["kind"] for it in items if it["trainable"]} == {"body", "keypoint", "summary"}
    assert [c["title"] for c in result["chapters"]] == ["导论", "第一章 新时代坚持和发展中国特色社会主义", "结语"]
    assert result["stats"]["section_without_title"] == 0


def test_parse_book_joins_broken_lines_and_flags_damage():
    text = (
        "全景式地展示了习近平新时代中国特色社会主义思想的理论与实践成\n"
        "果，意义十分重大。\n"
        "要“以识才的慧眼、聚才的良创新高地》，《求是》2021年第24期。"
    )
    result = parse_book(text)
    items = result["sentences"]
    assert items[0]["kind"] == "body"
    assert items[0]["text"] == "全景式地展示了习近平新时代中国特色社会主义思想的理论与实践成果，意义十分重大。"
    assert items[0]["position"] == "first"
    assert result["stats"]["joined_lines"] == 1
    damaged = [it for it in items if it["kind"] == "damaged"]
    assert len(damaged) == 1
    assert not damaged[0]["trainable"]


def test_load_overrides(tmp_path):
    assert load_overrides(tmp_path / "missing.json") == {}
    path = tmp_path / "ov.json"
    path.write_text(json.dumps({"sections": [{"line": 5, "prefix": "第一节方向", "title_len": 13}]}), encoding="utf-8")
    assert load_overrides(path) == {5: {"line": 5, "prefix": "第一节方向", "title_len": 13}}


def test_line_transfer_fixes_broken_headline(tmp_path):
    assert load_line_transfers(tmp_path / "missing.json") == []
    path = tmp_path / "fixes.json"
    path.write_text(
        json.dumps({"transfers": [{"line": 2, "to_line": 1, "chars": 1}]}),
        encoding="utf-8",
    )
    transfers = load_line_transfers(path)
    assert transfers == [{"line": 2, "to_line": 1, "chars": 1}]

    result = parse_book("二、依法治\n军新的征程上。\n", line_transfers=transfers)
    headings = [it["text"] for it in result["sentences"] if it["kind"] == "heading"]
    bodies = [it["text"] for it in result["sentences"] if it["kind"] == "body"]
    assert headings == ["二、依法治军"]
    assert bodies == ["新的征程上。"]
