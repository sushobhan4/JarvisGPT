"""LatentGPT (v2a) model architecture.

Implements a decoder-only Transformer with:
- RMSNorm (FP32 compute for numerical stability)
- Rotary Positional Embeddings (RoPE)
- Latent Multi-Head Attention (low-rank K/V bottleneck) with alternating
  global and sliding-window causal attention
- SwiGLU feed-forward blocks
- BlockAttnRes (learned depth-wise attention across prior layer states)
- Tied token embedding / LM head weights
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LatentGPTConfig:
    vocab_size: int = 32_000
    max_seq_len: int = 1024
    window_size: int = 256
    d_model: int = 1024
    n_layers: int = 8
    n_heads: int = 16
    latent_dim: int = 512
    ffn_hidden: int = 4096
    dropout: float = 0.1
    rope_base: int = 10_000
    use_grad_checkpoint: bool = False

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
        x_fp32 = x.float()
        rms = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(rms + self.eps)
        return (x_norm * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: int = 10_000):
        super().__init__()
        half_dim = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half_dim).float() / half_dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", positions, inv_freq)

        cos = torch.repeat_interleave(freqs.cos(), repeats=2, dim=-1)[None, None]
        sin = torch.repeat_interleave(freqs.sin(), repeats=2, dim=-1)[None, None]

        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        cos = self.cos_cached[:, :, :seq_len].to(dtype=q.dtype)
        sin = self.sin_cached[:, :, :seq_len].to(dtype=q.dtype)
        q = (q * cos) + (self.rotate_half(q) * sin)
        k = (k * cos) + (self.rotate_half(k) * sin)
        return q, k


class LatentMultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        latent_dim: int,
        dropout: float,
        window_size: Optional[int],
        max_seq_len: int,
        rope_base: int = 10_000,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.dropout = dropout
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_down = nn.Linear(d_model, latent_dim, bias=False)
        self.v_down = nn.Linear(d_model, latent_dim, bias=False)
        self.k_up = nn.Linear(latent_dim, self.inner_dim, bias=False)
        self.v_up = nn.Linear(latent_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        self.rope = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=rope_base,
        )

        if window_size is not None:
            idx = torch.arange(max_seq_len)
            causal = idx[None, :] <= idx[:, None]
            local = idx[None, :] >= (idx[:, None] - window_size + 1)
            mask = causal & local
            self.register_buffer("sliding_mask", mask[None, None], persistent=False)
        else:
            self.sliding_mask = None

    def to_heads(self, x: torch.Tensor, bsz: int, seq_len: int) -> torch.Tensor:
        return x.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.to_heads(self.q_proj(x), bsz, seq_len)
        k = self.to_heads(self.k_up(self.k_down(x)), bsz, seq_len)
        v = self.to_heads(self.v_up(self.v_down(x)), bsz, seq_len)

        q, k = self.rope.apply(q, k)

        if self.window_size is None:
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

        out = out.transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        x = self.dropout(x)
        return self.w_down(x)


class BlockAttnRes(nn.Module):
    def __init__(self, d_model: int, n_layers: int):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.queries = nn.Parameter(torch.randn(2 * n_layers, d_model) * 0.02)
        self.key_norm = RMSNorm(d_model)

        masks = torch.zeros(n_layers, n_layers + 1, dtype=torch.bool)
        for i in range(n_layers):
            masks[i, :i] = True
            masks[i, n_layers] = True
        self.register_buffer("validity_masks", masks, persistent=False)

    def forward(
        self,
        history: torch.Tensor,
        current: torch.Tensor,
        filled: int,
        query_idx: int,
    ) -> torch.Tensor:
        if filled == 0:
            return current

        sources = torch.cat([history, current.unsqueeze(0)], dim=0)
        keys = self.key_norm(sources)
        q = self.queries[query_idx]

        logits = (keys * q).sum(-1) / math.sqrt(self.d_model)
        valid = self.validity_masks[filled]
        logits = logits.masked_fill(~valid[:, None, None], float("-inf"))
        weights = torch.softmax(logits.float(), dim=0).to(dtype=sources.dtype)

        return (weights.unsqueeze(-1) * sources).sum(0)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        latent_dim: int,
        ffn_hidden: int,
        dropout: float,
        window_size: Optional[int],
        max_seq_len: int,
        rope_base: int = 10_000,
    ):
        super().__init__()
        self.norm_attn = RMSNorm(d_model)
        self.norm_ffn = RMSNorm(d_model)
        self.attn = LatentMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            latent_dim=latent_dim,
            dropout=dropout,
            window_size=window_size,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )
        self.ffn = SwiGLU(d_model=d_model, hidden_dim=ffn_hidden, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_in: torch.Tensor,
        ffn_in: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm_attn(attn_in)))
        x = x + self.dropout(self.ffn(self.norm_ffn(ffn_in)))
        return x


def _run_checkpointed(block: nn.Module, x: torch.Tensor, attn_in: torch.Tensor, ffn_in: torch.Tensor) -> torch.Tensor:
    if x.device.type == "xla":
        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint

        return xla_checkpoint(block, x, attn_in, ffn_in)
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    return torch_checkpoint(block, x, attn_in, ffn_in, use_reentrant=False)


class LatentGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32_000,
        max_seq_len: int = 1024,
        d_model: int = 1024,
        n_layers: int = 8,
        n_heads: int = 16,
        head_dim: Optional[int] = None,
        latent_dim: int = 512,
        ffn_hidden: int = 4096,
        dropout: float = 0.1,
        window_size: int = 256,
        rope_base: int = 10_000,
        use_grad_checkpoint: bool = False,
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
        self.d_model = d_model
        self.use_grad_checkpoint = use_grad_checkpoint

        self.token_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            local_window = None if i % 2 == 0 else window_size
            self.blocks.append(
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    latent_dim=latent_dim,
                    ffn_hidden=ffn_hidden,
                    dropout=dropout,
                    window_size=local_window,
                    max_seq_len=max_seq_len,
                    rope_base=rope_base,
                )
            )

        self.depth_res = BlockAttnRes(d_model=d_model, n_layers=n_layers)
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    @classmethod
    def from_config(cls, config: LatentGPTConfig) -> "LatentGPT":
        return cls(
            vocab_size=config.vocab_size,
            max_seq_len=config.max_seq_len,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            latent_dim=config.latent_dim,
            ffn_hidden=config.ffn_hidden,
            dropout=config.dropout,
            window_size=config.window_size,
            rope_base=config.rope_base,
            use_grad_checkpoint=config.use_grad_checkpoint,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.dropout(self.token_emb(input_ids))
        history = torch.zeros(
            self.n_layers,
            bsz,
            seq_len,
            self.d_model,
            device=x.device,
            dtype=x.dtype,
        )

        for i, block in enumerate(self.blocks):
            attn_in = self.depth_res(history, x, filled=i, query_idx=2 * i)
            ffn_in = self.depth_res(history, x, filled=i, query_idx=2 * i + 1)

            if self.use_grad_checkpoint and self.training:
                x = _run_checkpointed(block, x, attn_in, ffn_in)
            else:
                x = block(x, attn_in, ffn_in)
            history[i] = x

        x = self.norm_f(x)
        return self.lm_head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
