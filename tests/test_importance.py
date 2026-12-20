import numpy as np
from scipy import sparse

from backend.importance import (
    build_tfidf,
    compute_idf,
    greedy_study_order,
    percentile_rank,
    score_sentences,
    term_density,
    textrank,
    topk_similarity,
)
from conftest import make_sentences


def test_compute_idf():
    idf, df, tf = compute_idf([["甲", "乙"], ["甲", "丙"], ["甲"]])
    assert df == {"甲": 3, "乙": 1, "丙": 1}
    assert tf == {"甲": 3, "乙": 1, "丙": 1}
    assert idf["甲"] < idf["乙"] == idf["丙"]
    assert abs(idf["乙"] - (np.log(4 / 2) + 1)) < 1e-9


def test_percentile_rank():
    values = np.array([10.0, 20.0, 20.0, 30.0])
    ranks = percentile_rank(values)
    assert ranks[0] == 0.0 and ranks[3] == 1.0
    assert ranks[1] == ranks[2] == 0.5
    assert percentile_rank(np.array([5.0])).tolist() == [0.5]


def test_textrank_prefers_dense_cluster():
    tokens = [["甲一", "甲二", "甲三"]] * 6 + [["乙一", "乙二", "乙三"]] * 2 + [["丙一", "丙二"]]
    idf, _, _ = compute_idf(tokens)
    sim = topk_similarity(build_tfidf(tokens, idf), k=10)
    rank = textrank(sim)
    assert rank[:6].mean() > rank[6:8].mean() > rank[8]
    assert rank.min() == 0.0 and rank.max() == 1.0


def test_term_density_prefers_rare_terms():
    idf, _, _ = compute_idf([["常见", "常见", "常见", "常见"], ["罕见"], ["常见"]])
    density = term_density([["罕见"], ["常见", "常见"]], idf)
    assert density[0] > density[1]


def test_greedy_study_order_penalizes_duplicates():
    sim = sparse.csr_matrix(
        np.array([[0.0, 0.95, 0.0], [0.95, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    )
    order = greedy_study_order(np.array([1.0, 0.9, 0.8]), sim, lam=0.7)
    assert order.tolist() == [0, 2, 1]


def test_score_sentences_end_to_end():
    topic = [
        "坚持和发展中国特色社会主义是实现中华民族伟大复兴的必由之路。",
        "中国特色社会主义进入新时代，意味着中华民族迎来了从站起来、富起来到强起来的伟大飞跃。",
        "实现中华民族伟大复兴的中国梦，必须坚持和发展中国特色社会主义。",
        "中华民族伟大复兴的中国梦，是每一个中华儿女的共同期盼。",
    ]
    others = [
        "科技创新是提高社会生产力和综合国力的战略支撑。",
        "必须把科技创新摆在国家发展全局的核心位置。",
    ]
    dup = "科技创新是提高社会生产力和综合国力的战略支撑。"
    sentences = make_sentences(topic + others + [dup])
    result = score_sentences(sentences, scorer=None)

    items = result["items"]
    assert len(items) == len(sentences)
    assert sorted(it["study_rank"] for it in items) == list(range(len(sentences)))
    assert all(0.0 <= it["score"] <= 1.0 for it in items)
    assert result["features"] == ["centrality", "term_weight", "position"]

    by_id = {it["id"]: it for it in items}
    # 主题句的中心度应高于离群句
    assert by_id[0]["centrality"] > by_id[4]["centrality"]
    # 完全重复的句子在学习顺序里排在其原件之后
    assert by_id[6]["study_rank"] > by_id[4]["study_rank"]
    assert by_id[6]["max_sim"] > 0.9
    assert by_id[6]["most_similar"] == 4


def test_score_sentences_kind_bonus_and_length():
    base = "全面从严治党是新时代党的自我革命的伟大实践。"
    sentences = make_sentences([base, base, base, base, "短句。"])
    sentences[1]["kind"] = "summary"
    sentences[2]["kind"] = "keypoint"
    result = score_sentences(sentences, scorer=None)
    by_id = {it["id"]: it for it in result["items"]}
    assert by_id[1]["score"] > by_id[0]["score"]
    assert by_id[2]["score"] > by_id[0]["score"]
    assert by_id[4]["score"] < by_id[0]["score"]


def test_score_sentences_with_lm(tiny_scorer):
    sentences = make_sentences(
        [
            "科技是国之利器，国家赖之以强。",
            "实现中华民族伟大复兴，是近代以来中国人民的共同梦想。",
            "2016年5月30日，全国科技创新大会在北京召开。",
        ]
    )
    result = score_sentences(sentences, scorer=tiny_scorer)
    assert "novelty" in result["features"]
    for it in result["items"]:
        assert it["novelty"] is not None
        assert it["mean_nll"] > 0
        assert it["self_info"] > 0


def test_score_sentences_only_trainable():
    sentences = make_sentences(["甲甲甲。", "乙乙乙。", "丙丙丙。", "丁丁丁。"])
    sentences[1]["trainable"] = False
    result = score_sentences(sentences, scorer=None)
    assert [it["id"] for it in result["items"]] == [0, 2, 3]
    assert sorted(it["study_rank"] for it in result["items"]) == [0, 1, 2]
