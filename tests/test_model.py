import torch

from backend.lm import LMScorer
from backend.model import GPTConfig, TinyGPT
from backend.tokenizer import Tokenizer


def make_scorer(block_size=32, seed=0):
    torch.manual_seed(seed)
    texts = ["坚持和发展中国特色社会主义", "科技是国之利器", "人民生活赖之以好", "2016年5月30日"]
    tok = Tokenizer.build(texts)
    model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_layer=2, n_head=2, n_embd=32, dropout=0.0))
    return LMScorer(model, tok)


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    model = TinyGPT(cfg)
    x = torch.randint(0, 20, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, 20)
    assert loss is not None and loss.item() > 0
    assert model.num_parameters() > 0


def test_padded_batch_matches_single():
    """批次内左侧补齐后的打分，必须和逐条打分一致。"""
    scorer = make_scorer()
    texts = ["科技是国之利器", "人民生活赖之以好", "2016年5月30日", "坚持和发展中国特色社会主义"]
    contexts = ["", "科技是国之利器", "人民生活赖之以好", "科技是国之利器"]
    batched = scorer.text_nll(texts, contexts, batch_size=8)
    for t, c, got in zip(texts, contexts, batched):
        single = scorer.text_nll([t], [c], batch_size=1)[0]
        assert len(got) == len(scorer.tokenizer.encode(t))
        assert all(abs(a - b) < 1e-4 for a, b in zip(got, single))


def test_long_sequence_is_fully_scored():
    scorer = make_scorer(block_size=16)
    text = "科技是国之利器人民生活赖之以好坚持和发展中国特色社会主义"
    nll = scorer.text_nll([text], ["人民生活赖之以好"], batch_size=4)[0]
    assert len(nll) == len(scorer.tokenizer.encode(text))
    assert all(v >= 0 for v in nll)


def test_model_learns_repetitive_text():
    torch.manual_seed(0)
    tok = Tokenizer.build(["甲乙丙丁"])
    model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_layer=2, n_head=2, n_embd=32, dropout=0.0))
    ids = torch.tensor([tok.encode("甲乙丙丁甲乙丙丁甲")], dtype=torch.long)
    x, y = ids[:, :-1], ids[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = last = None
    for step in range(60):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 0:
            first = loss.item()
        last = loss.item()
    assert last < first * 0.3
