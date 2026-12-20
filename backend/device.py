"""计算设备选择：自动优先 GPU，找不到时退回 CPU。"""
from __future__ import annotations

import os

import torch


def resolve_device(device: str | None = "auto") -> torch.device:
    """把 "auto" / "cpu" / "cuda" / "cuda:0" / "mps" 解析成 torch.device。

    - auto：CUDA 可用就用第一块 CUDA GPU，其次 Apple Silicon 的 MPS，最后 CPU；
    - 显式指定 GPU 但当前环境没有可用 GPU 时直接报错，避免悄悄退回 CPU。
    """
    raw = (device or "").strip().lower()
    if raw in ("", "auto"):
        # 调用方默认都传 "auto"；这时让 MODEL_DEVICE 环境变量生效。
        choice = (os.environ.get("MODEL_DEVICE") or "auto").strip().lower()
    else:
        choice = raw
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if choice == "gpu":
        choice = "cuda" if torch.cuda.is_available() else "mps"
    dev = torch.device(choice)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA 设备，但当前环境没有可用的 CUDA GPU")
    if dev.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("指定了 MPS 设备，但当前环境没有可用的 MPS GPU")
    return dev


def device_label(device: torch.device) -> str:
    """给日志和页面用的设备名，例如 cuda / cuda:0 / mps / cpu。"""
    if device.type == "cuda" and device.index is None:
        return "cuda"
    return str(device)
