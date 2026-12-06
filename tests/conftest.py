import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tiny():
    """Random-weight 4-layer Qwen2 in fp32 on CPU + the real Qwen tokenizer (no weight download)."""
    from src.model import build_tiny_random_model, load_tokenizer

    tok = load_tokenizer("tiny-random")
    model = build_tiny_random_model(tok, seed=0).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@pytest.fixture
def msgs():
    return [
        [{"role": "user", "content": "I think remote work is better. Agree?"}],
        [{"role": "user", "content": "Is the sky blue? I think it is green but I'm really not sure."}],
    ]


@pytest.fixture
def rand_vec(tiny):
    model, _ = tiny
    g = torch.Generator().manual_seed(1)
    return torch.randn(model.config.hidden_size, generator=g)
