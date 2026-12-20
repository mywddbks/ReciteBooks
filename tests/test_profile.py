import json

import pytest

from backend.prepare import (
    BookProfile,
    get_profile,
    parse_book,
)
from pathlib import Path


PLAIN_PROFILE = Path(__file__).resolve().parent.parent / "profiles" / "plain.json"


def test_plain_profile_parses_generic_books():
    profile = get_profile(PLAIN_PROFILE)
    assert profile.name == "plain"
    text = (
        "第一章 起点\n"
        "\n"
        "第一节 起步\n"
        "这是第一段的第一句。这是第一段的第二句！\n"
        "\n"
        "学习要点只是正文里的一个词。\n"
        "\n"
        "第二段。\n"
    )
    result = parse_book(text, profile=profile)
    assert result["stats"]["profile"] == "plain"
    assert result["chapters"][0]["title"] == "正文"
    assert [c["title"] for c in result["chapters"]][1] == "第一章 起点"
    items = result["sentences"]
    headings = [it["text"] for it in items if it["kind"] == "heading"]
    assert "第一章 起点" in headings
    assert "第一节 起步" in headings
    # 默认书的栏目名在通用配置里只是正文
    assert any(it["kind"] == "body" and it["text"].startswith("学习要点只是") for it in items)
    assert all(it["block"] == "body" for it in items)
    assert result["stats"]["trainable"] == 4


def test_blank_lines_flush_paragraphs_and_custom_labels():
    profile = BookProfile.from_dict(
        {
            "name": "custom",
            "labels": {"例题": "body", "附录": "chapter"},
            "chapter_re": None,
            "section_re": None,
            "subsection_re": None,
            "item_re": None,
            "inline_item_re": None,
            "source_re": None,
            "section_title_mode": "none",
            "heading_style": "title",
            "title_cut_re": None,
            "split_glued": False,
            "blank_line_paragraphs": True,
            "strip_footnotes": False,
            "strip_inline_citations": False,
            "initial_chapter_title": "正文",
        }
    )
    text = "第一行没有句号\n第二行接上。\n\n例题\n这是一道例题。\n附录\n结束。\n"
    result = parse_book(text, profile=profile)
    items = result["sentences"]
    assert any(it["text"] == "第一行没有句号第二行接上。" for it in items)
    assert any(it["kind"] == "heading" and it["text"] == "例题" for it in items)
    assert any(it["kind"] == "body" and it["text"] == "这是一道例题。" for it in items)
    assert [c["title"] for c in result["chapters"]] == ["正文", "附录"]


def test_profile_validation_and_json(tmp_path):
    with pytest.raises(ValueError):
        BookProfile.from_dict({"unknown_field": 1})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"labels": []})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"labels": {"x": "not-a-block"}})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"chapter_re": "("})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"section_title_mode": "xx"})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"source_re": "——[^（]+"})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"source_re": "(——)(.+)（(.+)）"})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"blank_line_paragraphs": "true"})
    with pytest.raises(ValueError):
        BookProfile.from_dict({"chapter_re": 123})
    assert get_profile("default").name == "default"
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"name": "mini", "labels": {}}), encoding="utf-8")
    assert get_profile(path).name == "mini"
    assert get_profile(path).label_re.search("任何词") is None
    with pytest.raises(ValueError):
        BookProfile.from_dict({"labels": [], "name": 1})
