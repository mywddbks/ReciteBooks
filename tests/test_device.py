import pytest
import torch

from backend.device import device_label, resolve_device
from backend.lm import LMScorer


def test_resolve_device_auto_and_cpu():
    auto = resolve_device("auto")
    assert auto.type in ("cuda", "mps", "cpu")
    assert resolve_device("cpu").type == "cpu"
    assert device_label(torch.device("cpu")) == "cpu"
    assert resolve_device("").type in ("cuda", "mps", "cpu")
    with pytest.raises((RuntimeError, ValueError)):
        resolve_device("not-a-device")


def test_env_device_when_auto(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    assert resolve_device("auto").type == "cpu"
    assert resolve_device(None).type == "cpu"
    # 显式参数优先于环境变量
    monkeypatch.setenv("MODEL_DEVICE", "cuda")
    assert resolve_device("cpu").type == "cpu"


def test_explicit_unavailable_gpu_fails_instead_of_silently_cpu():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        with pytest.raises(RuntimeError, match="MPS"):
            resolve_device("mps")


def test_scorer_runs_on_cpu(tiny_scorer):
    scorer = LMScorer(tiny_scorer.model, tiny_scorer.tokenizer, device="cpu")
    assert scorer.device_label == "cpu"
    nll = scorer.text_nll(["科技是国之利器。"], [""])
    assert len(nll) == 1 and len(nll[0]) == len(scorer.tokenizer.encode("科技是国之利器。"))
    # 不指定设备时沿用模型当前设备
    same = LMScorer(tiny_scorer.model, tiny_scorer.tokenizer)
    assert same.device == tiny_scorer.device
