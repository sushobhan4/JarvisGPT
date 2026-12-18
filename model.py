"""LatentGPT-1B (v2b) model architecture.

Implements a causal decoder-only Transformer (~1.198B default params) with:
- RMSNorm (FP32 compute for numerical stability)
- Rotary Positional Embeddings (RoPE)
- Latent Grouped-Query Attention (GQA with low-rank K/V bottleneck, zero-copy
  KV head expansion) alternating global and sliding-window causal attention
- Learned Attention-Pooling SequenceCompressor + rolling LocalDepthCrossAttention
  memory across the previous `depth_window` layers
- SwiGLU feed-forward blocks
- Tied token embedding / LM head weights
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LatentGPT1BConfig:
    vocab_size: int = 32_000
    max_seq_len: int = 512
    window_size: int = 256
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 8
    kv_latent_dim: int = 512
    ffn_hidden: int = 5504
    dropout: float = 0.0
    depth_window: int = 6
    compressed_dim: int = 256
    n_memory_tokens: int = 64
    depth_attn_heads: int = 4
    rope_base: int = 10_000
    use_grad_checkpoint: bool = True

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE shared across all self-attention layers."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: int = 10_000):
        super().__init__()
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half).float() / half))
        pos = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", pos, inv_freq)
        cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)[None, None]
        sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)[None, None]
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        cos = self.cos_cached[:, :, :seq_len].to(q.dtype)
        sin = self.sin_cached[:, :, :seq_len].to(q.dtype)
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q, k


class GroupedQueryAttention(nn.Module):
    """GQA with a low-rank latent bottleneck on the K/V path."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        kv_latent_dim: int,
        dropout: float,
        window_size: Optional[int],
        max_seq_len: int,
        rope_base: int = 10_000,
    ):
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_heads // n_kv_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.window_size = window_size

        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim

        self.q_proj = nn.Linear(d_model, q_dim, bias=False)
        self.k_down = nn.Linear(d_model, kv_latent_dim, bias=False)
        self.v_down = nn.Linear(d_model, kv_latent_dim, bias=False)
        self.k_up = nn.Linear(kv_latent_dim, kv_dim, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, kv_dim, bias=False)
        self.out_proj = nn.Linear(q_dim, d_model, bias=False)

        self.rope = RotaryEmbedding(head_dim, max_seq_len, base=rope_base)

        if window_size is not None:
            idx = torch.arange(max_seq_len)
            causal = idx[None, :] <= idx[:, None]
            local = idx[None, :] >= (idx[:, None] - window_size + 1)
            self.register_buffer("sliding_mask", (causal & local)[None, None], persistent=False)
        else:
            self.sliding_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_up(self.k_down(x))
            .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_up(self.v_down(x))
            .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        q, k = self.rope.apply(q, k)

        # Zero-copy KV head expansion via expand + reshape
        k = (
            k.unsqueeze(2)
            .expand(bsz, self.n_kv_heads, self.n_groups, seq_len, self.head_dim)
            .reshape(bsz, self.n_heads, seq_len, self.head_dim)
        )
        v = (
            v.unsqueeze(2)
            .expand(bsz, self.n_kv_heads, self.n_groups, seq_len, self.head_dim)
            .reshape(bsz, self.n_heads, seq_len, self.head_dim)
        )

        if self.sliding_mask is None:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            mask = self.sliding_mask[:, :, :seq_len, :seq_len]
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )

        return self.out_proj(out.transpose(1, 2).reshape(bsz, seq_len, self.n_heads * self.head_dim))


class SequenceCompressor(nn.Module):
    """Compress a hidden state `[B, T, D]` into `[B, M, Dc]` via learned attention pooling."""

    def __init__(self, d_model: int, compressed_dim: int, n_memory_tokens: int):
        super().__init__()
        self.n_memory_tokens = n_memory_tokens
        self.pool_queries = nn.Parameter(torch.randn(n_memory_tokens, d_model) * 0.02)
        self.pool_norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, compressed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, d_model = x.shape
        x_norm = self.pool_norm(x)
        q = self.pool_queries.unsqueeze(0).expand(bsz, -1, -1)
        scores = torch.bmm(q, x_norm.transpose(1, 2)) * (d_model ** -0.5)
        weights = torch.softmax(scores.float(), dim=-1).to(dtype=x.dtype)
        pooled = torch.bmm(weights, x)
        return self.proj(pooled)


class LocalDepthCrossAttention(nn.Module):
    """Cross-attention from current hidden state to prior `depth_window` summaries."""

    def __init__(
        self,
        d_model: int,
        compressed_dim: int,
        n_heads: int,
        dropout: float,
    ):
        super().__init__()
        if compressed_dim % n_heads != 0:
            raise ValueError(
                f"compressed_dim ({compressed_dim}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = compressed_dim // n_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, compressed_dim, bias=False)
        self.k_proj = nn.Linear(compressed_dim, compressed_dim, bias=False)
        self.v_proj = nn.Linear(compressed_dim, compressed_dim, bias=False)
        self.out_proj = nn.Linear(compressed_dim, d_model, bias=False)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = t.shape
        return t.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        window, _, mem_tokens, comp_dim = hist.shape

        mem = hist.permute(1, 0, 2, 3).reshape(bsz, window * mem_tokens, comp_dim)
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(mem))
        v = self._split_heads(self.v_proj(mem))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.n_heads * self.head_dim)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """Gated FFN with SiLU activation (SwiGLU)."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-norm block: latent GQA self-attn -> depth cross-attn -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        kv_latent_dim: int,
        ffn_hidden: int,
        dropout: float,
        window_size: Optional[int],
        compressed_dim: int,
        depth_attn_heads: int,
        max_seq_len: int,
        rope_base: int = 10_000,
    ):
        super().__init__()
        self.norm_sa = RMSNorm(d_model)
        self.norm_da = RMSNorm(d_model)
        self.norm_ffn = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

        self.self_attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_latent_dim=kv_latent_dim,
            dropout=dropout,
            window_size=window_size,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )
        self.depth_attn = LocalDepthCrossAttention(
            d_model=d_model,
            compressed_dim=compressed_dim,
            n_heads=depth_attn_heads,
            dropout=dropout,
        )
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.self_attn(self.norm_sa(x)))
        if hist.shape[0] > 0:
            x = x + self.drop(self.depth_attn(self.norm_da(x), hist))
        x = x + self.drop(self.ffn(self.norm_ffn(x)))
        return x


def _run_checkpointed(block: nn.Module, x: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
    if x.device.type == "xla":
        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint

        return xla_checkpoint(block, x, hist)
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    return torch_checkpoint(block, x, hist, use_reentrant=False)


class LatentGPT1B(nn.Module):
    """LatentGPT-1B (v2b): causal LM with rolling cross-layer depth memory."""

    def __init__(
        self,
        vocab_size: int = 32_000,
        max_seq_len: int = 512,
        d_model: int = 2048,
        n_layers: int = 24,
        n_heads: int = 16,
        n_kv_heads: int = 8,
        head_dim: Optional[int] = None,
        kv_latent_dim: int = 512,
        ffn_hidden: int = 5504,
        dropout: float = 0.0,
        window_size: int = 256,
        depth_window: int = 6,
        compressed_dim: int = 256,
        n_memory_tokens: int = 64,
        depth_attn_heads: int = 4,
        rope_base: int = 10_000,
        use_grad_checkpoint: bool = True,
    ):
        super().__init__()
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
                )
            head_dim = d_model // n_heads

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.depth_window = depth_window
        self.compressed_dim = compressed_dim
        self.n_memory_tokens = n_memory_tokens
        self.use_grad_checkpoint = use_grad_checkpoint

        self.token_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                kv_latent_dim=kv_latent_dim,
                ffn_hidden=ffn_hidden,
                dropout=dropout,
                window_size=None if i % 2 == 0 else window_size,
                compressed_dim=compressed_dim,
                depth_attn_heads=depth_attn_heads,
                max_seq_len=max_seq_len,
                rope_base=rope_base,
            )
            for i in range(n_layers)
        ])

        self.compressors = nn.ModuleList([
            SequenceCompressor(d_model, compressed_dim, n_memory_tokens)
            for _ in range(n_layers)
        ])

        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    @classmethod
    def from_config(cls, config: LatentGPT1BConfig) -> "LatentGPT1B":
        return cls(
            vocab_size=config.vocab_size,
            max_seq_len=config.max_seq_len,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            kv_latent_dim=config.kv_latent_dim,
            ffn_hidden=config.ffn_hidden,
            dropout=config.dropout,
            window_size=config.window_size,
            depth_window=config.depth_window,
            compressed_dim=config.compressed_dim,
            n_memory_tokens=config.n_memory_tokens,
            depth_attn_heads=config.depth_attn_heads,
            rope_base=config.rope_base,
            use_grad_checkpoint=config.use_grad_checkpoint,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, _ = input_ids.shape
        x = self.dropout(self.token_emb(input_ids))

        empty_hist = x.new_zeros(0, bsz, self.n_memory_tokens, self.compressed_dim)
        history: collections.deque[torch.Tensor] = collections.deque(maxlen=self.depth_window)

        for i, block in enumerate(self.blocks):
            hist_tensor = torch.stack(list(history), dim=0) if history else empty_hist

            if self.use_grad_checkpoint and self.training:
                x = _run_checkpointed(block, x, hist_tensor)
            else:
                x = block(x, hist_tensor)

            # Detach `x` BEFORE the compressor so backward graphs still stop at
            # layer boundaries while allowing SequenceCompressor weights to train.
            history.append(self.compressors[i](x.detach()))

        x = self.norm_f(x)
        return self.lm_head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
