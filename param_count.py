"""Pure-math parameter and memory estimator for LatentGPT (v2a)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class HyperParams:
    vocab_size: int = 32_000
    d_model: int = 1024
    n_layers: int = 8
    n_heads: int = 16
    latent_dim: int = 512
    ffn_hidden: int = 4096


def count_latentgpt_params(cfg: HyperParams) -> dict[str, int]:
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError(
            f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"
        )
    head_dim = cfg.d_model // cfg.n_heads
    inner_dim = cfg.n_heads * head_dim

    # Shared token embedding / lm_head weight (tied weights -> counted once)
    token_embedding = cfg.vocab_size * cfg.d_model

    # Per TransformerBlock:
    # - RMSNorm(attn) + RMSNorm(ffn)
    # - q_proj, k_down, v_down, k_up, v_up, out_proj
    # - SwiGLU: w_gate, w_up, w_down
    attention_per_block = (
        cfg.d_model * inner_dim
        + 2 * cfg.d_model * cfg.latent_dim
        + 2 * cfg.latent_dim * inner_dim
        + inner_dim * cfg.d_model
    )
    ffn_per_block = 3 * cfg.d_model * cfg.ffn_hidden
    norms_per_block = 2 * cfg.d_model
    per_block = norms_per_block + attention_per_block + ffn_per_block

    # BlockAttnRes: queries (2 * n_layers * d_model) + key_norm (d_model)
    depth_res = 2 * cfg.n_layers * cfg.d_model + cfg.d_model

    # Final RMSNorm
    final_norm = cfg.d_model

    total = token_embedding + cfg.n_layers * per_block + depth_res + final_norm

    return {
        "token_embedding": token_embedding,
        "attn_per_block": attention_per_block,
        "ffn_per_block": ffn_per_block,
        "per_block": per_block,
        "all_blocks": cfg.n_layers * per_block,
        "depth_res": depth_res,
        "final_norm": final_norm,
        "lm_head_extra": 0,
        "total_params": total,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate LatentGPT (v2a) parameter count and weight memory."
    )
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--ffn-hidden", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = HyperParams(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        latent_dim=args.latent_dim,
        ffn_hidden=args.ffn_hidden,
    )
    breakdown = count_latentgpt_params(cfg)

    print("LatentGPT (v2a) parameter breakdown")
    print("-" * 44)
    for key, value in breakdown.items():
        print(f"{key:16s}: {value:,}")

    total = breakdown["total_params"]
    print(f"\nTotal (billions): {total / 1e9:.3f}B")
    print("\nApprox weight memory:")
    print(f"  BF16 / FP16   : {total * 2 / (1024**3):.2f} GiB")
    print(f"  FP32          : {total * 4 / (1024**3):.2f} GiB")


if __name__ == "__main__":
    main()
