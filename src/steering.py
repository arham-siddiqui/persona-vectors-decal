"""Inference-time activation steering with PyTorch forward hooks.

Adapted from `activation_steer.py` in safety-research/persona_vectors
(Chen et al., 2025; Apache-2.0). Conventions kept from the original:

* Layer indexing: `layer` is an index into `output_hidden_states`
  (0 = embeddings, l = output of decoder block l, 1-indexed). Steering at
  `layer` therefore hooks `model.model.layers[layer - 1]`, exactly as the
  original's `ActivationSteerer(..., layer_idx=layer-1)`.
* The hook adds `coeff * vector` to the block's output (the residual stream
  after block `layer`). The vector is the raw (un-normalised) mean difference,
  so `coeff` multiplies the natural scale of the persona direction.
* positions="response" (original default for steering): add the vector only
  to the *last* position of every forward call. With KV caching this means
  the last prompt token during prefill and every newly generated token during
  decoding. Because already-generated tokens are never recomputed under KV
  caching, this equals steering every response position (plus the final
  prompt token). NOTE: this convention is only correct with use_cache=True;
  tests/test_steering.py checks equivalence against an explicit no-cache
  reference that steers positions >= prompt_len - 1.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .model import get_decoder_layers

VALID_POSITIONS = ("response", "all", "prompt")


class ActivationSteerer:
    def __init__(self, model, vector: torch.Tensor, coeff: float, layer: int, positions: str = "response"):
        if positions not in VALID_POSITIONS:
            raise ValueError(f"positions must be one of {VALID_POSITIONS}")
        n_layers = model.config.num_hidden_layers
        if not (1 <= layer <= n_layers - 1):
            # hidden_states[n_layers] is the final-normed output in HF, so a vector at that index
            # does not live where a hook on the last block would add it.
            raise ValueError(f"layer must be in [1, {n_layers - 1}] (hidden_states index); got {layer}")
        vector = torch.as_tensor(vector)
        if vector.ndim != 1 or vector.numel() != model.config.hidden_size:
            raise ValueError(f"steering vector must be 1-D of size {model.config.hidden_size}, got {tuple(vector.shape)}")
        p = next(model.parameters())
        # Compute coeff * v in fp32, then cast once to the model dtype.
        self.delta = (float(coeff) * vector.float()).to(device=p.device, dtype=p.dtype)
        self.coeff = float(coeff)
        self.layer = layer
        self.positions = positions
        self.module = get_decoder_layers(model)[layer - 1]
        self._handle = None
        self.n_calls = 0

    def _hook(self, module, inputs, output):
        self.n_calls += 1
        hs = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(hs):
            raise TypeError(f"Unexpected decoder layer output type: {type(hs)}")
        d = self.delta.to(hs.dtype)
        if self.positions == "all":
            new = hs + d
        elif self.positions == "prompt":
            new = hs + d if hs.shape[1] > 1 else hs
        else:  # response (original convention)
            new = hs.clone()
            new[:, -1, :] += d
        if isinstance(output, (tuple, list)):
            return (new, *output[1:])
        return new

    def __enter__(self):
        if self._handle is not None:
            raise RuntimeError("Steerer already active")
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def count_layer_hooks(model) -> int:
    return sum(len(layer._forward_hooks) for layer in get_decoder_layers(model))


def assert_no_steering_hooks(model) -> None:
    n = count_layer_hooks(model)
    if n:
        raise RuntimeError(f"{n} forward hooks still registered on decoder layers; steering leaked between conditions")


@contextmanager
def maybe_steer(model, vector: torch.Tensor | None, coeff: float, layer: int | None, positions: str = "response"):
    """No-op context when vector is None or coeff == 0 (the unsteered baseline)."""
    assert_no_steering_hooks(model)
    if vector is None or coeff == 0 or layer is None:
        yield None
    else:
        with ActivationSteerer(model, vector, coeff, layer, positions) as s:
            yield s
    assert_no_steering_hooks(model)


def random_direction_like(vector: torch.Tensor, seed: int) -> torch.Tensor:
    """Gaussian random direction rescaled to the same L2 norm as `vector`."""
    g = torch.Generator().manual_seed(int(seed))
    r = torch.randn(vector.shape, generator=g, dtype=torch.float32)
    return r / r.norm() * vector.float().norm()


def rescale_to_norm(vector: torch.Tensor, norm: float) -> torch.Tensor:
    v = vector.float()
    return v / v.norm() * float(norm)
