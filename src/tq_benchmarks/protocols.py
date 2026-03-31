"""Protocol definitions for compressor and model interfaces.

These are structural (duck-typing) protocols — any object that has the right
methods works, no inheritance required. Your existing BaseCompressor and
BaseModel already satisfy these protocols.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


# ---------------------------------------------------------------------------
# Compressed tensor container (concrete, not a protocol)
# ---------------------------------------------------------------------------

@dataclass
class CompressedTensor:
    """Minimal compressed tensor container for benchmark accounting.

    This mirrors the CompressedTensor from msa_turboquant_local but is
    self-contained so the benchmark package has no dependency on it.
    """
    data: torch.Tensor
    scales: torch.Tensor | None = None
    zero_points: torch.Tensor | None = None
    original_shape: tuple[int, ...] = ()
    original_dtype: torch.dtype = torch.float16
    bits: int = 16
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def compressed_bytes(self) -> int:
        total = self.data.nelement() * self.data.element_size()
        if self.scales is not None:
            total += self.scales.nelement() * self.scales.element_size()
        if self.zero_points is not None:
            total += self.zero_points.nelement() * self.zero_points.element_size()
        return total

    @property
    def original_bytes(self) -> int:
        numel = 1
        for s in self.original_shape:
            numel *= s
        dtype_size = torch.tensor([], dtype=self.original_dtype).element_size()
        return numel * dtype_size

    @property
    def compression_ratio(self) -> float:
        cb = self.compressed_bytes
        return self.original_bytes / cb if cb > 0 else float("inf")


# ---------------------------------------------------------------------------
# Compressor protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Compressor(Protocol):
    """Protocol for KV cache compressors.

    Any object with compress/decompress/estimate_bits_per_value/name works.
    """

    def compress(self, tensor: torch.Tensor) -> Any:
        """Compress a tensor. Returns a CompressedTensor-like object."""
        ...

    def decompress(self, compressed: Any) -> torch.Tensor:
        """Decompress back to a tensor."""
        ...

    def estimate_bits_per_value(self) -> float:
        """Effective bits per value."""
        ...

    @property
    def name(self) -> str:
        """Human-readable name."""
        ...


# ---------------------------------------------------------------------------
# Model protocol
# ---------------------------------------------------------------------------

@dataclass
class TokenizedInput:
    """Standardized tokenizer output."""
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    num_tokens: list[int] = field(default_factory=list)


@dataclass
class ModelOutput:
    """Standardized model forward output."""
    hidden_states: tuple[torch.Tensor, ...] | None = None
    last_hidden_state: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    kv_cache: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    raw_kv_cache: Any = None
    routing_vectors: torch.Tensor | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


@runtime_checkable
class Model(Protocol):
    """Protocol for LLM model wrappers."""

    @property
    def hidden_size(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dtype(self) -> torch.dtype: ...

    def tokenize(self, text: str) -> Any: ...

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> Any: ...

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor: ...

    def decode(self, token_ids: torch.Tensor) -> list[str]: ...

    def get_routing_vectors(self, text: str, pooling: str = "mean") -> list[torch.Tensor]: ...
