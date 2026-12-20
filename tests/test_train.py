import json

import torch

from backend import config
from backend import train as train_module
from backend.tokenizer import Tokenizer
from backend.train import TrainConfig, train_model, training_sentences_path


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


def test_training_sentences_path_prefers_train_book_file(tmp_path, monkeypatch):
    exam_path = tmp_path / "sentences.json"
    train_path = tmp_path / "train_sentences.json"
    monkeypatch.setattr(config, "SENTENCES_PATH", exam_path)
    monkeypatch.setattr(config, "TRAIN_SENTENCES_PATH", train_path)

    assert training_sentences_path() == exam_path
    train_path.write_text("{}", encoding="utf-8")
    assert training_sentences_path() == train_path


def test_train_main_reads_training_sentences_file(tmp_path, monkeypatch):
    exam_path = tmp_path / "sentences.json"
    train_path = tmp_path / "train_sentences.json"
    tokenizer_path = tmp_path / "tokenizer.json"
    texts = ["训练书专用句子。"] * 4
    tokenizer = Tokenizer.build(texts)
    tokenizer.save(tokenizer_path)
    train_doc = {
        "book": "train.txt",
        "exam_book": "exam.txt",
        "train_book": "train.txt",
        "sentences": [
            {"id": 1, "text": "训练书专用句子。", "kind": "body", "trainable": True, "chapter": 0}
        ],
    }
    exam_doc = {
        "book": "exam.txt",
        "sentences": [
            {"id": 90, "text": "考题书专用句子。", "kind": "body", "trainable": True, "chapter": 0}
        ],
    }
    train_path.write_text(json.dumps(train_doc, ensure_ascii=False), encoding="utf-8")
    exam_path.write_text(json.dumps(exam_doc, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "SENTENCES_PATH", exam_path)
    monkeypatch.setattr(config, "TRAIN_SENTENCES_PATH", train_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    captured = {}

    def fake_train(sentences, tokenizer_arg, cfg, **kwargs):
        captured["sentences"] = sentences
        captured["device"] = cfg.device
        return {"best_val_loss": 0.0}

    monkeypatch.setattr(train_module, "train_model", fake_train)
    train_module.main(["--epochs", "1", "--device", "cpu"])

    assert [s["text"] for s in captured["sentences"]] == ["训练书专用句子。"]
    assert captured["device"] == "cpu"
