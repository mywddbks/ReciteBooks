"""在这本书上从零训练小型 GPT。

语料格式：<bos> 句子 <eos> <bos> 句子 <eos> ...
只使用“可背诵”的句子（正文、本章小结、学习要点），标题、课后思考题、引语出处等不进语料。

验证集按“章”划分：随机抽几整章作为验证集，避免同一章的内容同时出现在训练集和验证集里。
以验证集损失为准做早停，保存验证损失最低的权重。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from . import config
from .model import GPTConfig, TinyGPT
from .tokenizer import Tokenizer


@dataclass
class TrainConfig:
    n_layer: int = 4
    n_head: int = 6
    n_embd: int = 192
    block_size: int = 128
    dropout: float = 0.15
    batch_size: int = 16
    epochs: int = 40
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 60
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    val_fraction: float = 0.18
    patience: int = 6
    max_minutes: float = 30.0
    threads: int = 0  # 0 表示使用 PyTorch 默认线程数


def pick_val_chapters(chapters: Sequence[int], fraction: float, seed: int) -> set[int]:
    """从章编号里确定性地抽一部分作为验证集（章编号为 -1 的前言不进验证集）。"""
    ids = sorted({c for c in chapters if c >= 0})
    if not ids or fraction <= 0:
        return set()
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, round(len(ids) * fraction))
    return set(ids[:n_val])


def build_streams(
    sentences: Sequence[dict], tokenizer: Tokenizer, val_chapters: set[int]
) -> tuple[np.ndarray, np.ndarray]:
    """把句子列表转成训练/验证两条 token 流。"""
    train: list[int] = []
    val: list[int] = []
    for s in sentences:
        if not s.get("trainable", False):
            continue
        ids = tokenizer.encode(s["text"])
        if not ids:
            continue
        chunk = [tokenizer.bos_id] + ids + [tokenizer.eos_id]
        (val if s.get("chapter", -1) in val_chapters else train).extend(chunk)
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def make_blocks(stream: np.ndarray, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """把 token 流切成 (输入, 目标) 块：目标比输入右移一位。"""
    if len(stream) < block_size + 1:
        raise ValueError("语料太短，切不出一个完整的训练块")
    n = (len(stream) - 1) // block_size
    starts = np.arange(n)[:, None] * block_size
    offsets = np.arange(block_size)[None, :]
    x = stream[starts + offsets]
    y = stream[starts + offsets + 1]
    return torch.from_numpy(x), torch.from_numpy(y)


def make_optimizer(model: TinyGPT, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=1e-3, betas=(0.9, 0.95))


def lr_at(it: int, total: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / max(1, cfg.warmup_iters)
    if total <= cfg.warmup_iters:
        return cfg.lr
    progress = (it - cfg.warmup_iters) / max(1, total - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: TinyGPT, x: torch.Tensor, y: torch.Tensor, batch_size: int) -> float:
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        _, loss = model(xb, yb)
        total += loss.item() * len(xb)
        count += len(xb)
    return total / max(1, count)


def save_checkpoint(path: Path, model: TinyGPT, train_cfg: TrainConfig, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model_state": model.state_dict(),
            "train_config": asdict(train_cfg),
            "meta": meta,
        },
        tmp,
    )
    os.replace(tmp, path)


def train_model(
    sentences: Sequence[dict],
    tokenizer: Tokenizer,
    cfg: TrainConfig,
    checkpoint_path: Path = config.CHECKPOINT_PATH,
    log_path: Path | None = config.TRAIN_LOG_PATH,
    log: Callable[[str], None] = print,
) -> dict:
    """执行训练，返回摘要字典。只打印损失等数字，不打印任何正文。"""
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    val_chapters = pick_val_chapters(
        [s.get("chapter", -1) for s in sentences], cfg.val_fraction, cfg.seed
    )
    train_stream, val_stream = build_streams(sentences, tokenizer, val_chapters)
    x_train, y_train = make_blocks(train_stream, cfg.block_size)
    x_val, y_val = make_blocks(val_stream, cfg.block_size)

    gpt_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    )
    model = TinyGPT(gpt_cfg)
    optimizer = make_optimizer(model, cfg.weight_decay)

    steps_per_epoch = max(1, len(x_train) // cfg.batch_size)
    total_iters = steps_per_epoch * cfg.epochs
    log(
        f"model params={model.num_parameters():,} vocab={tokenizer.vocab_size} "
        f"train_tokens={len(train_stream):,} val_tokens={len(val_stream):,} "
        f"val_chapters={sorted(val_chapters)} steps/epoch={steps_per_epoch}"
    )

    records: list[dict] = []
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

    best_val = float("inf")
    best_epoch = 0
    since_improve = 0
    started = time.time()
    it = 0
    stopped_reason = "epochs"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_train))
        running = 0.0
        t0 = time.time()
        for step in range(steps_per_epoch):
            idx = perm[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            _, loss = model(x_train[idx], y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            lr = lr_at(it, total_iters, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            running += loss.item()
            it += 1
        # 训练损失取本 epoch 各步的平均值，省掉一次全量前向
        train_loss = running / steps_per_epoch
        val_loss = evaluate(model, x_val, y_val, cfg.batch_size)
        elapsed = time.time() - started
        improved = val_loss < best_val - 1e-4
        if improved:
            best_val, best_epoch, since_improve = val_loss, epoch, 0
            save_checkpoint(
                checkpoint_path,
                model,
                cfg,
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "val_chapters": sorted(val_chapters),
                    "val_tokens": int(len(val_stream)),
                    "train_tokens": int(len(train_stream)),
                    "params": model.num_parameters(),
                    "seconds": round(elapsed, 1),
                },
            )
        else:
            since_improve += 1
        record = {
            "epoch": epoch,
            "step_loss": running / steps_per_epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ppl": math.exp(min(val_loss, 20)),
            "lr": lr,
            "seconds": round(elapsed, 1),
            "epoch_seconds": round(time.time() - t0, 1),
            "best_val": best_val,
            "best_epoch": best_epoch,
        }
        records.append(record)
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        mark = "*" if improved else " "
        log(
            f"epoch {epoch:3d}{mark} train {train_loss:.4f}  val {val_loss:.4f}  "
            f"ppl {record['val_ppl']:.1f}  lr {lr:.2e}  {record['epoch_seconds']:.1f}s  "
            f"total {elapsed / 60:.1f}min  best {best_val:.4f}@{best_epoch}"
        )
        if since_improve >= cfg.patience:
            stopped_reason = "early_stop"
            break
        if elapsed / 60 >= cfg.max_minutes:
            stopped_reason = "time_budget"
            break

    summary = {
        "best_val_loss": best_val,
        "best_val_ppl": math.exp(min(best_val, 20)) if best_val < float("inf") else None,
        "best_epoch": best_epoch,
        "epochs_run": len(records),
        "stopped_reason": stopped_reason,
        "minutes": round((time.time() - started) / 60, 2),
        "val_chapters": sorted(val_chapters),
        "params": model.num_parameters(),
        "checkpoint": str(checkpoint_path),
    }
    log("training finished: " + json.dumps(summary, ensure_ascii=False))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="在书籍语料上训练小型 GPT")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--n-layer", type=int, default=TrainConfig.n_layer)
    parser.add_argument("--n-head", type=int, default=TrainConfig.n_head)
    parser.add_argument("--n-embd", type=int, default=TrainConfig.n_embd)
    parser.add_argument("--block-size", type=int, default=TrainConfig.block_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--val-fraction", type=float, default=TrainConfig.val_fraction)
    parser.add_argument("--max-minutes", type=float, default=TrainConfig.max_minutes)
    parser.add_argument("--threads", type=int, default=TrainConfig.threads)
    args = parser.parse_args(argv)

    sentences = json.loads(config.SENTENCES_PATH.read_text(encoding="utf-8"))["sentences"]
    tokenizer = Tokenizer.load(config.TOKENIZER_PATH)
    cfg = TrainConfig(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        val_fraction=args.val_fraction,
        max_minutes=args.max_minutes,
        threads=args.threads,
    )
    train_model(sentences, tokenizer, cfg)


if __name__ == "__main__":
    main()
