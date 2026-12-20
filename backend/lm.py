"""用训练好的语言模型给句子打分。

核心方法是 token_nll：给定若干 token 序列以及各自的上文，返回序列中每个 token
在上文条件下的负对数似然（NLL）。它是一切评分的基础：

- 句子的信息量 / 意外程度（重要性特征）；
- 候选词在上下文里的“关键程度”（决定挖哪些空）；
- 干扰项与用户答案的通顺程度（判题与多选题）。

训练时语料的格式是 <bos> 句子 <eos> <bos> 句子 <eos> ...，
所以评分时固定在“上文 + <eos>”之后插入 <bos>，与训练分布一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from .device import device_label, resolve_device
from .model import GPTConfig, TinyGPT
from .tokenizer import Tokenizer


class LMScorer:
    def __init__(
        self,
        model: TinyGPT,
        tokenizer: Tokenizer,
        device: torch.device | str | None = None,
    ):
        if device is None:
            # 不指定时沿用模型当前所在设备（测试里传入的是 CPU 小模型）。
            self.device = next(model.parameters()).device
        else:
            self.device = resolve_device(str(device))
            model = model.to(self.device)
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.block_size = model.cfg.block_size
        self.pad_id = tokenizer.pad_id
        self.bos_id = tokenizer.bos_id
        self.eos_id = tokenizer.eos_id

    @classmethod
    def from_files(
        cls,
        checkpoint: Path | str,
        tokenizer_path: Path | str,
        device: str | None = "auto",
    ) -> "LMScorer":
        tokenizer = Tokenizer.load(tokenizer_path)
        # 先读到 CPU，再按目标设备搬运；checkpoint 里的权重本身始终是 CPU tensor。
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = TinyGPT(GPTConfig.from_dict(ckpt["config"]))
        model.load_state_dict(ckpt["model_state"])
        return cls(model, tokenizer, device=device)

    @property
    def device_label(self) -> str:
        return device_label(self.device)

    @torch.no_grad()
    def token_nll(
        self,
        sequences: Sequence[Sequence[int]],
        contexts: Sequence[Sequence[int]] | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """返回每个序列各 token 的 NLL（与序列等长）。

        contexts[i] 是序列 i 的上文 token（以 <eos> 结尾），可为空。
        超过上下文长度的序列会分块评分，每块都带上它前面的 token 作为上文。
        """
        n = len(sequences)
        if contexts is None:
            contexts = [[] for _ in range(n)]
        if len(contexts) != n:
            raise ValueError("sequences 与 contexts 长度不一致")

        half = max(1, self.block_size // 2)
        # (序列下标, 分块下标, 模型输入, 目标 token)
        jobs: list[tuple[int, int, list[int], list[int]]] = []
        for i, (seq, ctx) in enumerate(zip(sequences, contexts)):
            full = list(ctx) + [self.bos_id] + list(seq)
            seq_start = len(full) - len(seq)
            pos, chunk_idx = 0, 0
            while pos < len(seq):
                chunk = list(seq[pos:pos + half])
                begin = seq_start + pos
                room = self.block_size - len(chunk)
                left = full[max(0, begin - room):begin]
                jobs.append((i, chunk_idx, left + chunk[:-1], chunk))
                pos += len(chunk)
                chunk_idx += 1

        parts: list[list[list[float]]] = [[] for _ in range(n)]
        jobs.sort(key=lambda job: len(job[2]))  # 长度相近的放一批，减少补齐
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            width = max(len(job[2]) for job in batch)
            x = torch.full((len(batch), width), self.pad_id, dtype=torch.long, device=self.device)
            mask = torch.zeros((len(batch), width), dtype=torch.bool, device=self.device)
            for r, (_, _, inp, _) in enumerate(batch):
                x[r, width - len(inp):] = torch.tensor(inp, dtype=torch.long, device=self.device)
                mask[r, width - len(inp):] = True
            logits, _ = self.model(x, pad_mask=mask)
            log_z = torch.logsumexp(logits.float(), dim=-1)
            for r, (i, chunk_idx, _, chunk) in enumerate(batch):
                first = width - len(chunk)
                target = torch.tensor(chunk, dtype=torch.long, device=self.device)
                picked = logits[r, first:first + len(chunk)].gather(1, target[:, None]).squeeze(1)
                nll = (log_z[r, first:first + len(chunk)] - picked).tolist()
                parts[i].append((chunk_idx, nll))

        results: list[list[float]] = []
        for chunks in parts:
            chunks.sort(key=lambda item: item[0])
            results.append([v for _, nll in chunks for v in nll])
        return results

    def encode_context(self, text: str) -> list[int]:
        """把一段上文转成评分用的 token：正文 token 加结尾的 <eos>。"""
        return self.tokenizer.encode(text) + [self.eos_id]

    def text_nll(
        self,
        texts: Sequence[str],
        contexts: Sequence[str] | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """对文本做 token_nll；contexts 是与 texts 等长的上文文本（可为空串）。"""
        sequences = [self.tokenizer.encode(t) for t in texts]
        ctx = None
        if contexts is not None:
            ctx = [self.encode_context(c) for c in contexts]
        return self.token_nll(sequences, ctx, batch_size=batch_size)
