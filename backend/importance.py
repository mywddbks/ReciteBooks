"""句子重要性评分。

目标：给每句话一个“值得背的程度”，并排出一个覆盖全书、少重复的学习顺序。

思路是把四个互补的信号合成一个分数：

1. 中心度 centrality（TextRank）：这句话和书中其它句子的用词重合度有多高。
   反复被提到的概念所在的句子处在全书的语义中心。
2. 关键词密度 term_weight：句子里有多少不常见的实词（按 IDF 计）。
   信息密集的句子比套话更值得记。
3. 新颖度 novelty（语言模型）：在给定上文时，这句话有多“意外”（每个字的平均 NLL）。
   能从上文顺口溜出来的句子信息量低；包含具体事实、数字、引语的句子信息量高。
4. 位置先验 position：段落首句通常是主题句，末句通常是结论。

分数先对每个特征做百分位归一化（抗离群值），再按权重加权求和，
乘以长度系数（过短的句子降权），最后加上结构加分（本章小结、学习要点）。

学习顺序用 MMR 贪心：每次选“分数 × (1 - λ × 与已选句的最大相似度)”最高的句子，
让排在前面的句子尽量不重复。
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from typing import Sequence

import numpy as np
from scipy import sparse

from . import config
from .lm import LMScorer
from .store import build_contexts
from .words import content_words, init_segmenter

DEFAULT_WEIGHTS = {"centrality": 0.35, "term_weight": 0.25, "novelty": 0.30, "position": 0.10}
KIND_BONUS = {"body": 0.0, "summary": 0.12, "keypoint": 0.08}
POSITION_SCORE = {"first": 1.0, "last": 0.6, "middle": 0.3}
MMR_LAMBDA = 0.7


def compute_idf(
    token_lists: Sequence[Sequence[str]],
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    """句子级的平滑 IDF：idf = ln((N + 1) / (df + 1)) + 1。返回 (idf, df, tf)。"""
    n = len(token_lists)
    df: Counter[str] = Counter()
    tf: Counter[str] = Counter()
    for tokens in token_lists:
        df.update(set(tokens))
        tf.update(tokens)
    idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
    return idf, dict(df), dict(tf)


def build_tfidf(token_lists: Sequence[Sequence[str]], idf: dict[str, float]) -> sparse.csr_matrix:
    """L2 归一化的 TF-IDF 稀疏矩阵，行对应句子。"""
    vocab = {w: i for i, w in enumerate(sorted(idf))}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r, tokens in enumerate(token_lists):
        for w, c in Counter(tokens).items():
            rows.append(r)
            cols.append(vocab[w])
            vals.append((1.0 + math.log(c)) * idf[w])
    matrix = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(len(token_lists), len(vocab)), dtype=np.float32
    )
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sparse.diags(1.0 / norms) @ matrix).tocsr()


def topk_similarity(matrix: sparse.csr_matrix, k: int = 30, chunk: int = 512) -> sparse.csr_matrix:
    """句子之间的余弦相似度，只保留每行最大的 k 个邻居（对称化）。"""
    n = matrix.shape[0]
    if n == 0:
        return sparse.csr_matrix((0, 0), dtype=np.float32)
    k = min(k, max(1, n - 1))
    transposed = matrix.T.tocsr()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for start in range(0, n, chunk):
        block = (matrix[start:start + chunk] @ transposed).toarray()
        for i in range(block.shape[0]):
            block[i, start + i] = 0.0
        idx = np.argpartition(block, -k, axis=1)[:, -k:]
        val = np.take_along_axis(block, idx, axis=1)
        keep = val > 0
        row_ids = np.repeat(np.arange(start, start + block.shape[0]), k)[keep.ravel()]
        rows.append(row_ids)
        cols.append(idx[keep])
        vals.append(val[keep])
    sim = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float32,
    )
    return sim.maximum(sim.T).tocsr()


def textrank(sim: sparse.csr_matrix, damping: float = 0.85, iters: int = 60, tol: float = 1e-7) -> np.ndarray:
    """在相似度图上跑 PageRank，返回 [0, 1] 归一化的中心度。"""
    n = sim.shape[0]
    if n == 0:
        return np.zeros(0)
    row_sum = np.asarray(sim.sum(axis=1)).ravel()
    inv = np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    transition = (sparse.diags(inv) @ sim).tocsr()
    dangling = row_sum == 0
    rank = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - damping) / n + damping * (transition.T @ rank + rank[dangling].sum() / n)
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    lo, hi = float(rank.min()), float(rank.max())
    return (rank - lo) / (hi - lo) if hi > lo else np.full(n, 0.5)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """映射成 [0, 1] 的百分位（并列取平均秩），对离群值稳健。"""
    n = len(values)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.full(1, 0.5)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks / (n - 1)


def term_density(token_lists: Sequence[Sequence[str]], idf: dict[str, float]) -> np.ndarray:
    """句内不同实词的 IDF 之和，除以 sqrt(词数 + 1)，兼顾信息量与长度。"""
    out = np.zeros(len(token_lists))
    for i, tokens in enumerate(token_lists):
        total = sum(idf.get(w, 0.0) for w in set(tokens))
        out[i] = total / math.sqrt(len(tokens) + 1.0)
    return out


def lm_nll_features(
    sentences: Sequence[dict], scorer: LMScorer, batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (带上文的平均 NLL, 不带上文的平均 NLL)，逐句对齐。"""
    texts = [s["text"] for s in sentences]
    contexts = [build_contexts(sentences).get(s["id"], "") for s in sentences]

    def mean_nll(nlls: Sequence[Sequence[float]]) -> np.ndarray:
        return np.array([float(np.mean(v)) if len(v) else 0.0 for v in nlls])

    with_ctx = mean_nll(scorer.text_nll(texts, contexts, batch_size=batch_size))
    without_ctx = mean_nll(scorer.text_nll(texts, None, batch_size=batch_size))
    return with_ctx, without_ctx


def greedy_study_order(base: np.ndarray, sim: sparse.csr_matrix, lam: float = MMR_LAMBDA) -> np.ndarray:
    """MMR 贪心排序，返回句子下标序列（第 0 个最该先背）。"""
    n = len(base)
    order = np.empty(n, dtype=np.int64)
    if n == 0:
        return order
    sim_csc = sim.tocsc()
    max_sim = np.zeros(n, dtype=np.float32)
    chosen = np.zeros(n, dtype=bool)
    for step in range(n):
        adjusted = base * (1.0 - lam * max_sim)
        adjusted[chosen] = -np.inf
        j = int(np.argmax(adjusted))
        order[step] = j
        chosen[j] = True
        lo, hi = sim_csc.indptr[j], sim_csc.indptr[j + 1]
        idx = sim_csc.indices[lo:hi]
        max_sim[idx] = np.maximum(max_sim[idx], sim_csc.data[lo:hi])
    return order


def combine(
    features: dict[str, np.ndarray], weights: dict[str, float], sentences: Sequence[dict]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """按权重合成总分，返回 (总分, 各特征的百分位值)。"""
    n = len(sentences)
    active = {k: w for k, w in weights.items() if k in features and w > 0}
    total_w = sum(active.values()) or 1.0
    normalized = {k: percentile_rank(v) for k, v in features.items()}
    score = np.zeros(n)
    for k, w in active.items():
        score += w * normalized[k]
    score /= total_w

    chars = np.array([len(s["text"]) for s in sentences], dtype=np.float64)
    score *= np.where(chars < 10, 0.6, 1.0)
    score *= np.where(chars > 160, 0.85, 1.0)
    bonus = np.array([KIND_BONUS.get(s.get("kind", "body"), 0.0) for s in sentences])
    score = np.clip(score + bonus, 0.0, 1.0)
    return score, normalized


def score_sentences(
    sentences: Sequence[dict],
    weights: dict[str, float] | None = None,
    scorer: LMScorer | None = None,
    batch_size: int = 64,
) -> dict:
    """计算可训练句子的重要性，返回可直接序列化的结果字典。

    标题、引语出处、思考题、残片等不可训练条目只作为解析上下文，
    不参与"值得背的程度"排名，也不进入 MMR 学习顺序。
    """
    weights = dict(weights or DEFAULT_WEIGHTS)
    sentences = [s for s in sentences if s.get("trainable", False)]
    n = len(sentences)
    init_segmenter(config.USER_DICT_PATH)
    token_lists = [content_words(s["text"]) for s in sentences]
    idf, df, tf = compute_idf(token_lists)

    tfidf = build_tfidf(token_lists, idf)
    sim = topk_similarity(tfidf)
    features: dict[str, np.ndarray] = {
        "centrality": textrank(sim),
        "term_weight": term_density(token_lists, idf),
        "position": np.array([POSITION_SCORE.get(s.get("position", "middle"), 0.3) for s in sentences]),
    }
    mean_nll = None
    self_info = None
    if scorer is not None:
        mean_nll, self_info = lm_nll_features(sentences, scorer, batch_size=batch_size)
        features["novelty"] = mean_nll

    score, normalized = combine(features, weights, sentences)
    order = greedy_study_order(score, sim)
    study_rank = np.empty(n, dtype=np.int64)
    study_rank[order] = np.arange(n)

    # 每句话最相似的其它句子（用于识别重复）
    most_similar = np.full(n, -1, dtype=np.int64)
    max_sim = np.zeros(n, dtype=np.float32)
    for i in range(n):
        lo, hi = sim.indptr[i], sim.indptr[i + 1]
        if hi > lo:
            j = int(np.argmax(sim.data[lo:hi]))
            most_similar[i] = int(sim.indices[lo + j])
            max_sim[i] = float(sim.data[lo + j])

    items = []
    for i, s in enumerate(sentences):
        item = {
            "id": s["id"],
            "score": round(float(score[i]), 4),
            "study_rank": int(study_rank[i]),
            "centrality": round(float(normalized["centrality"][i]), 4),
            "term_weight": round(float(normalized["term_weight"][i]), 4),
            "position": round(float(features["position"][i]), 2),
            "novelty": round(float(normalized["novelty"][i]), 4) if "novelty" in normalized else None,
            "mean_nll": round(float(mean_nll[i]), 4) if mean_nll is not None else None,
            "self_info": round(float(self_info[i]), 4) if self_info is not None else None,
            "max_sim": round(float(max_sim[i]), 4),
            "most_similar": int(most_similar[i]),
        }
        items.append(item)

    used = [k for k in weights if k in features and weights[k] > 0]
    return {
        "weights": {k: weights[k] for k in used},
        "features": used,
        "lambda": MMR_LAMBDA,
        "items": items,
        "idf": idf,
        "df": df,
        "tf": tf,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="计算句子重要性并写出 importance.json / idf.json")
    parser.add_argument("--no-lm", action="store_true", help="不使用语言模型特征")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device",
        default="auto",
        help="语言模型评分设备：auto（有 GPU 就用 GPU）、cpu、cuda、cuda:0 或 mps",
    )
    args = parser.parse_args(argv)

    sentences = json.loads(config.SENTENCES_PATH.read_text(encoding="utf-8"))["sentences"]
    scorer = None
    if not args.no_lm:
        if config.CHECKPOINT_PATH.exists() and config.TOKENIZER_PATH.exists():
            scorer = LMScorer.from_files(
                config.CHECKPOINT_PATH, config.TOKENIZER_PATH, device=args.device
            )
            print(f"language model loaded on {scorer.device_label}")
        else:
            print("no checkpoint found, falling back to non-LM features")

    result = score_sentences(sentences, scorer=scorer, batch_size=args.batch_size)
    idf = result.pop("idf")
    df = result.pop("df")
    tf = result.pop("tf")
    config.IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.IMPORTANCE_PATH.write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )
    config.IDF_PATH.write_text(
        json.dumps({"idf": idf, "df": df, "tf": tf}, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"scored {len(result['items'])} sentences with features {result['features']}; "
        f"wrote {config.IMPORTANCE_PATH.name}, {config.IDF_PATH.name}"
    )


if __name__ == "__main__":
    main()
