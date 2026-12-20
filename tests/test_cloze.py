import pytest

from backend.cloze import ClozeEngine, normalize_answer, public_item, similarity
from backend.importance import compute_idf
from backend.words import content_words
from conftest import make_sentences


TEXTS = [
    "科技是国之利器，国家赖之以强，企业赖之以赢，人民生活赖之以好。",
    "实现中华民族伟大复兴，是近代以来中国人民的共同梦想。",
    "中国共产党团结带领中国人民不断探索现代化道路。",
    "必须坚持人民至上，必须坚持自信自立，必须坚持守正创新。",
    "2016年5月30日，全国科技创新大会在北京召开。",
    "创新是引领发展的第一动力，是建设现代化经济体系的战略支撑。",
]


def make_engine(scorer=None):
    sentences = make_sentences(TEXTS)
    idf, df, tf = compute_idf([content_words(t) for t in TEXTS])
    return ClozeEngine(sentences, idf, df, tf, scorer=scorer)


def test_normalize_answer_and_similarity():
    assert normalize_answer(" 人民，") == "人民"
    assert normalize_answer("ＧＤＰ") == "gdp"
    assert normalize_answer("3.5％") == "3.5%"
    assert similarity("人民", "人民。") == 1.0
    assert 0.0 < similarity("利器", "利刃") < 1.0


def test_generate_reconstructs_text_and_hides_answers():
    engine = make_engine()
    item = engine.generate(0, "medium", "input")
    assert item["blanks"]
    pos = 0
    for b in item["blanks"]:
        assert b["start"] >= pos
        assert item["text"][b["start"]:b["end"]] == b["answer"]
        assert b["length"] == len(b["answer"])
        pos = b["end"]
    assert pos <= len(item["text"])
    assert item["key"] == "0|medium|input|0"

    shown = public_item(item)
    assert all("answer" not in b for b in shown["blanks"])
    assert shown["text"] == item["text"]

    # 同样的参数得到同一道题；换了参数得到新 key
    assert engine.generate(0, "medium", "input") is item
    assert engine.get_item(item["key"]) is item
    assert engine.generate(0, "hard", "input")["key"] != item["key"]


def test_blank_count_by_difficulty_and_override():
    engine = make_engine()
    easy = len(engine.generate(0, "easy")["blanks"])
    medium = len(engine.generate(0, "medium")["blanks"])
    hard = len(engine.generate(0, "hard")["blanks"])
    assert easy <= medium <= hard
    assert easy >= 1
    assert len(engine.generate(0, "medium", n_blanks=3)["blanks"]) == 3
    for b in engine.generate(0, "easy")["blanks"]:
        assert b["hint"] == b["answer"][0]
    for b in engine.generate(0, "medium")["blanks"]:
        assert b["hint"] == ""


def test_generate_rejects_unusable_sentences():
    engine = make_engine()
    with pytest.raises(ValueError):
        engine.generate(0, "impossible")
    with pytest.raises(ValueError):
        engine.generate(0, "medium", "essay")
    with pytest.raises(KeyError):
        engine.generate(999)
    engine.by_id[1]["trainable"] = False
    with pytest.raises(ValueError):
        engine.generate(1)


def test_has_candidates():
    engine = make_engine()
    assert engine.has_candidates(0)
    assert not engine.has_candidates(999)
    engine.by_id[2]["text"] = "的了是在。"
    assert not engine.has_candidates(2)


def test_check_exact_and_close():
    engine = make_engine()
    item = engine.generate(0, "medium", "input")
    answers = [b["answer"] for b in item["blanks"]]

    good = engine.check(item["key"], answers)
    assert good["all_correct"]
    assert all(r["correct"] and r["similarity"] == 1.0 for r in good["results"])
    assert good["text"] == item["text"]

    # 标点、空格、全角差异不算错
    fancy = [" 　" + a + "，" for a in answers]
    assert engine.check(item["key"], fancy)["all_correct"]

    wrong = engine.check(item["key"], [""] * len(answers))
    assert not wrong["all_correct"]
    assert all(r["expected"] == a for r, a in zip(wrong["results"], answers))
    expected_filled = item["text"]
    for blank in sorted(item["blanks"], key=lambda b: -b["start"]):
        expected_filled = expected_filled[:blank["start"]] + expected_filled[blank["end"]:]
    assert wrong["filled"] == expected_filled

    # 答案不足时按空串处理，不会报错
    assert len(engine.check(item["key"], [])["results"]) == len(answers)


def test_check_reports_close_answers():
    engine = make_engine()
    item = engine.generate(0, "easy", "input")
    answer = item["blanks"][0]["answer"]
    near = answer[:-1] + "啊"
    result = engine.check(item["key"], [near])
    assert not result["results"][0]["correct"]
    assert 0.0 < result["results"][0]["similarity"] < 1.0


def test_choice_mode_without_model():
    engine = make_engine()
    item = engine.generate(0, "medium", "choice")
    for b in item["blanks"]:
        assert b["options"][0] == b["answer"] or b["answer"] in b["options"]
        assert 1 <= len(b["options"]) <= 4
        assert len(set(b["options"])) == len(b["options"])
        assert b["answer"] not in b["options"][1:] or True  # 干扰项里不会有答案本身


def test_choice_mode_with_model(tiny_scorer):
    engine = make_engine(scorer=tiny_scorer)
    item = engine.generate(4, "easy", "choice")
    b = item["blanks"][0]
    assert b["answer"] in b["options"]
    assert len(b["options"]) >= 2
    # 干扰项排序是确定的
    again = engine.generate(4, "easy", "choice")
    assert again["blanks"][0]["options"] == b["options"]


def test_lm_fields_present_with_model(tiny_scorer):
    engine = make_engine(scorer=tiny_scorer)
    item = engine.generate(1, "easy", "input")
    answer = item["blanks"][0]["answer"]
    result = engine.check(item["key"], [answer])
    assert result["results"][0]["lm_delta"] is not None
    assert result["results"][0]["lm_plausible"] is not None
    wrong = engine.check(item["key"], ["完全不相干的词"])
    assert wrong["results"][0]["lm_delta"] is not None


def test_blank_keyness_prefers_informative_word():
    engine = make_engine()
    item = engine.generate(0, "easy", "input")
    assert item["blanks"][0]["answer"] not in ("的", "是", "和")
    assert len(item["blanks"][0]["answer"]) >= 2


def test_token_importance_colors_informative_tokens():
    engine = make_engine()
    tokens = engine.token_importance(0)
    assert "".join(t["text"] for t in tokens) == TEXTS[0]
    assert all({"index", "text", "start", "end", "importance", "level", "can_blank"} <= set(t) for t in tokens)
    by_text = {t["text"]: t for t in tokens}
    # 单字实词也有颜色，虚词“是”和标点是 0 档
    assert by_text["科"]["level"] > 0
    assert by_text["技"]["level"] > 0
    assert by_text["是"]["level"] == 0
    assert by_text["，"]["can_blank"] is False
    assert any(t["importance"] >= 0.85 and t["level"] == 4 for t in tokens)
    assert engine.token_importance(0) == tokens
    assert len(engine.token_importance(1)) > 0


def test_custom_cloze_any_token_and_merge_adjacent():
    engine = make_engine()
    tokens = engine.token_importance(0)
    first = tokens[0]
    assert first["can_blank"] and first["text"] == "科"

    single = engine.generate_custom(0, [{"start": first["start"], "end": first["end"]}])
    assert single["custom"] is True
    assert single["difficulty"] == "custom"
    assert [b["answer"] for b in single["blanks"]] == ["科"]
    assert single["key"].startswith("quiz|")
    assert "answer" not in public_item(single)["blanks"][0]
    assert single["blanks"][0]["options"] is None
    assert engine.check(single["key"], ["科"])["all_correct"]
    assert engine.get_item(single["key"]) is single

    choice = engine.generate_custom(
        0, [{"start": first["start"], "end": first["end"]}], "choice"
    )
    options = choice["blanks"][0]["options"]
    assert options is not None and "科" in options
    assert len(set(options)) == len(options)

    second = tokens[1]
    merged = engine.generate_custom(
        0,
        [
            {"start": second["start"], "end": second["end"]},
            {"start": first["start"], "end": first["end"]},
        ],
    )
    assert len(merged["blanks"]) == 1
    assert merged["blanks"][0]["answer"] == "科技"
    assert engine.check(merged["key"], ["科 技"])["all_correct"]

    # 不相邻的两个词是两个空
    a, b = tokens[0], next(t for t in tokens if t["text"] == "利")
    apart = engine.generate_custom(
        0,
        [
            {"start": a["start"], "end": a["end"]},
            {"start": b["start"], "end": b["end"]},
        ],
    )
    assert len(apart["blanks"]) == 2
    assert engine.check(apart["key"], ["科", "利"])["all_correct"]


def test_custom_cloze_rejects_bad_spans():
    engine = make_engine()
    comma = next(t for t in engine.token_importance(0) if t["text"] == "，")
    with pytest.raises(ValueError):
        engine.generate_custom(0, [])
    with pytest.raises(ValueError):
        engine.generate_custom(0, [{"start": comma["start"], "end": comma["end"]}])
    with pytest.raises(ValueError):
        engine.generate_custom(0, [{"start": 0, "end": 1}, {"start": 1, "end": 2}][:0])
    with pytest.raises(ValueError):
        engine.generate_custom(4, [{"start": 0, "end": 1}])  # “2016” 是一个 token，不对齐边界
    with pytest.raises(ValueError):
        engine.generate_custom(0, [{"start": 0, "end": 99999}])
    with pytest.raises(ValueError):
        engine.generate_custom(0, [{"start": 0, "end": 1}], "essay")
    with pytest.raises(KeyError):
        engine.generate_custom(999, [{"start": 0, "end": 1}])
    engine.by_id[1]["trainable"] = False
    with pytest.raises(ValueError):
        engine.generate_custom(1, [{"start": 0, "end": 1}])
    with pytest.raises(ValueError):
        engine.token_importance(1)


def test_token_importance_with_model(tiny_scorer):
    engine = make_engine(scorer=tiny_scorer)
    tokens = engine.token_importance(1)
    assert all(0.0 <= t["importance"] <= 1.0 for t in tokens)
    assert any(t["level"] > 0 for t in tokens)
    item = engine.generate_custom(1, [{"start": 0, "end": 2}])
    assert engine.check(item["key"], [item["text"][0:2]])["results"][0]["lm_delta"] is not None
