import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.tokenizer import Tokenizer  # noqa: E402
from backend.lm import LMScorer  # noqa: E402
from backend.model import GPTConfig, TinyGPT  # noqa: E402


SAMPLE_BOOK = """导论
一、标题一
时代是思想之母，实践是理论之源。当代中国正经历着深刻变化。①
第一章新时代坚持和发展中国特色社会主义
第一节方向决定道路，道路决定命运道路问题是关系党的事业兴衰成败第一位的问题。
——习近平在中央人才工作会议上的讲话（2021年9月27日）二、标题二
我国国家制度和国家治理体系的显著优势1.坚持党的集中统一领导
学习要点
1.中国特色社会主义是历史和人民的选择
2.新时代伟大变革及其里程碑意义
本章小结本章围绕一个主题展开，得出一个重要结论。
课后思考1.如何认识中国最大的国情？
2.为什么要坚持党的领导？
结语党和人民走过了一段极不平凡的历程。
"""


@pytest.fixture(scope="session")
def sample_book() -> str:
    return SAMPLE_BOOK


def make_sentences(texts, kind="body", chapter=0):
    """构造 score_sentences 需要的句子列表。"""
    out = []
    for i, text in enumerate(texts):
        out.append(
            {
                "id": i,
                "text": text,
                "kind": kind,
                "trainable": True,
                "chapter": chapter,
                "para_id": i,
                "position": "middle",
                "chapter_title": "测试章",
                "section_title": "",
                "subsection": "",
                "line": i + 1,
            }
        )
    return out


@pytest.fixture(scope="session")
def tiny_scorer():
    """一个随机初始化的小模型，只用来验证打分接口的行为。"""
    import torch

    torch.manual_seed(0)
    texts = [
        "科技是国之利器，国家赖之以强，企业赖之以赢。",
        "实现中华民族伟大复兴，是近代以来中国人民的共同梦想。",
        "中国共产党团结带领中国人民不断探索现代化道路。",
        "2016年5月30日，全国科技创新大会在北京召开。",
    ]
    tokenizer = Tokenizer.build(texts)
    model = TinyGPT(
        GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
    )
    return LMScorer(model, tokenizer)
