import torch

from backend.tokenizer import Tokenizer
from backend.train import TrainConfig, train_model


def test_train_falls_back_to_sentence_split_without_chapters(tmp_path):
    texts = [
        f"这是第{i}句测试文本，包含足够多不同的汉字用来切分训练块和验证块。"
        for i in range(40)
    ]
    sentences = [
        {
            "id": i,
            "text": text,
            "kind": "body",
            "trainable": True,
            "chapter": 0,
        }
        for i, text in enumerate(texts)
    ]
    tokenizer = Tokenizer.build(texts)
    checkpoint = tmp_path / "tiny.pt"
    cfg = TrainConfig(
        n_layer=1,
        n_head=2,
        n_embd=16,
        block_size=8,
        batch_size=2,
        epochs=1,
        warmup_iters=2,
        threads=1,
        max_minutes=1.0,
        device="cpu",
    )
    summary = train_model(
        sentences,
        tokenizer,
        cfg,
        checkpoint_path=checkpoint,
        log_path=None,
        log=lambda _line: None,
    )
    assert summary["val_split"] == "sentence"
    assert summary["val_chapters"] == []
    assert checkpoint.exists()
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert loaded["meta"]["val_split"] == "sentence"
