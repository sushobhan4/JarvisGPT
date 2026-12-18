"""Pure-math parameter and memory estimator for LatentGPT-1B (v2b)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class HyperParams:
    vocab_size: int = 32_000
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 8
    kv_latent_dim: int = 512
    ffn_hidden: int = 5504
    compressed_dim: int = 256
    n_memory_tokens: int = 64


def count_latentgpt1b_params(cfg: HyperParams) -> dict[str, int]:
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError(
            f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"
        )
    if cfg.n_heads % cfg.n_kv_heads != 0:
        raise ValueError(
            f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})"
        )

    head_dim = cfg.d_model // cfg.n_heads
    q_dim = cfg.n_heads * head_dim
    kv_dim = cfg.n_kv_heads * head_dim

    # Shared token embedding / lm_head weight (tied -> counted once)
    token_embedding = cfg.vocab_size * cfg.d_model

    # Latent GQA self-attention
    attn_per_block = (
        cfg.d_model * q_dim
        + 2 * cfg.d_model * cfg.kv_latent_dim
        + 2 * cfg.kv_latent_dim * kv_dim
        + q_dim * cfg.d_model
    )

    # LocalDepthCrossAttention
    depth_attn_per_block = (
        cfg.d_model * cfg.compressed_dim
        + 2 * cfg.compressed_dim * cfg.compressed_dim
        + cfg.compressed_dim * cfg.d_model
    )

    # SwiGLU FFN
    ffn_per_block = 3 * cfg.d_model * cfg.ffn_hidden

    # 3 RMSNorms per block
    norms_per_block = 3 * cfg.d_model

    # SequenceCompressor per layer
    compressor_per_block = (
        cfg.n_memory_tokens * cfg.d_model
        + cfg.d_model
        + cfg.d_model * cfg.compressed_dim
    )

    per_block = attn_per_block + depth_attn_per_block + ffn_per_block + norms_per_block
    per_layer_total = per_block + compressor_per_block
    final_norm = cfg.d_model

    total = token_embedding + cfg.n_layers * per_layer_total + final_norm

    return {
        "token_embedding": token_embedding,
        "attn_per_block": attn_per_block,
        "depth_per_block": depth_attn_per_block,
        "ffn_per_block": ffn_per_block,
        "comp_per_layer": compressor_per_block,
        "per_layer_total": per_layer_total,
        "all_layers": cfg.n_layers * per_layer_total,
        "final_norm": final_norm,
        "lm_head_extra": 0,
        "total_params": total,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate LatentGPT-1B (v2b) parameter count and weight memory."
    )
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--d-model", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=24)
    parser.add_argument("--n-heads", type=int, default=16)
    parser.add_argument("--n-kv-heads", type=int, default=8)
    parser.add_argument("--kv-latent-dim", type=int, default=512)
    parser.add_argument("--ffn-hidden", type=int, default=5504)
    parser.add_argument("--compressed-dim", type=int, default=256)
    parser.add_argument("--n-memory-tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = HyperParams(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        kv_latent_dim=args.kv_latent_dim,
        ffn_hidden=args.ffn_hidden,
        compressed_dim=args.compressed_dim,
        n_memory_tokens=args.n_memory_tokens,
    )
    breakdown = count_latentgpt1b_params(cfg)

    print("LatentGPT-1B (v2b) parameter breakdown")
    print("-" * 46)
    for key, value in breakdown.items():
        print(f"{key:16s}: {value:,}")

    total = breakdown["total_params"]
    print(f"\nTotal (billions): {total / 1e9:.3f}B")
    print("\nApprox weight memory:")
    print(f"  BF16 / FP16   : {total * 2 / (1024**3):.2f} GiB")
    print(f"  FP32          : {total * 4 / (1024**3):.2f} GiB")


if __name__ == "__main__":
    main()
