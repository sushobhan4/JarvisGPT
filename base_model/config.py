"""Shared architectural, curriculum, and runtime configuration for JarvisGPT-1.5B (v3).

All secrets and environment-specific endpoints (HF_TOKEN, WANDB_API_KEY,
WANDB_ENTITY, WANDB_PROJECT, WANDB_RUN_ID, DISCORD_WEBHOOK, etc.) are read
strictly from environment variables — never hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, Any

import jax.numpy as jnp


# =============================================================================
# SPECIAL TOKENS & VOCABULARY
# =============================================================================

TOKENIZER_NAME = "NousResearch/Llama-2-7b-hf"
VOCAB_SIZE = 32_000
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2


# =============================================================================
# TWO-PHASE 100B PRETRAINING CURRICULUM (70:30 SPLIT)
# =============================================================================

TOKENS_PER_STEP = 131_072  # Constant effective tokens/step across topologies

# Phase 1: Foundational Base (0 -> 70B tokens, 70%)
PHASE_1_TOKENS = 70_000_000_000
PHASE_1_SEQ_LEN = 2048
PHASE_1_STEPS = PHASE_1_TOKENS // TOKENS_PER_STEP  # 534,057 steps
PHASE_1_LR_PEAK = 3.0e-4
PHASE_1_LR_MIN = 6.0e-5
PHASE_1_WARMUP = 2500
PHASE_1_EXACT_WORKING_TOKENS = 2048  # HLA dormant (full exact attention)

# Phase 2: Long-Context & HLA Awakening (70B -> 100B tokens, 30%)
PHASE_2_TOKENS = 30_000_000_000
PHASE_2_SEQ_LEN = 4096
PHASE_2_STEPS = PHASE_2_TOKENS // TOKENS_PER_STEP  # 228,881 steps
PHASE_2_LR_PEAK = 6.0e-5
PHASE_2_LR_MIN = 2.5e-5
PHASE_2_WARMUP = 500
PHASE_2_EXACT_WORKING_TOKENS = 1024  # Tokens >= 1024 attend via 4:1 HLA

TOTAL_TARGET_TOKENS = PHASE_1_TOKENS + PHASE_2_TOKENS  # 100,000,000,000 tokens
TOTAL_STEPS = PHASE_1_STEPS + PHASE_2_STEPS  # 762,938 steps

# Streaming Dataset Curriculum Mix
DATA_SOURCES: Dict[str, Dict[str, Any]] = {
    "fineweb_edu": {"weight": 0.61, "hf_name": "HuggingFaceFW/fineweb-edu", "split": "train"},
    "cosmopedia": {"weight": 0.25, "hf_name": "HuggingFaceTB/smollm-corpus", "name": "cosmopedia-v2", "split": "train"},
    "finemath": {"weight": 0.10, "hf_name": "HuggingFaceTB/finemath", "name": "finemath-3plus", "split": "train"},
    "wikipedia": {"weight": 0.04, "hf_name": "wikimedia/wikipedia", "name": "20231101.en", "split": "train"},
}

# Optimizer & Precision Defaults
GRAD_CLIP_NORM = 1.0
ADAFACTOR_WEIGHT_DECAY = 0.01
COMPUTE_DTYPE = jnp.bfloat16


# =============================================================================
# MODEL ARCHITECTURE CONFIG
# =============================================================================

@dataclass(frozen=True)
class ModelConfig:
    """Option A Hybrid Architecture (~1.497B total / ~817.3M active params)."""

    vocab_size: int = VOCAB_SIZE
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID

    d_model: int = 2048
    n_layers: int = 24
    n_blocks: int = 4
    layers_per_block: int = 6
    n_heads: int = 16
    n_kv_heads: int = 4  # 4:1 GQA
    head_dim: int = 128  # d_model // n_heads
    kv_latent_dim: int = 512  # 4:1 MLA latent KV bottleneck

    # Auxiliary-Loss-Free Mixture of Experts
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_shared_experts: int = 1
    expert_hidden: int = 768
    moe_balance_update_rate: float = 1e-3
    moe_balance_bias_clip: float = 2.0
    hash_routing_layers: int = 4  # Macro-block 0 sublayers 0..3
    hash_routing_bias: float = 0.5

    # Attention windows & memory compression
    seq_window_size: int = 1024  # SWA on sublayers 0..4; global on sublayer 5
    latent_compression_ratio: int = 4  # 4 tokens -> 1 compressed HLA latent
    historical_attn_heads: int = 4  # HLA head_dim = d_model // 4 = 512
    residual_attn_heads: int = 1  # Depth-only AttnRes (head_dim = 128)

    @property
    def hla_head_dim(self) -> int:
        return self.d_model // self.historical_attn_heads


PROD_CONFIG = ModelConfig()

# Downscaled 24-layer / 4-macro-block config for local CPU multi-core smoke tests
CPU_TEST_CONFIG = ModelConfig(
    d_model=512,
    n_layers=24,
    n_blocks=4,
    layers_per_block=6,
    n_heads=8,
    n_kv_heads=2,
    head_dim=64,
    kv_latent_dim=128,
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_experts=1,
    expert_hidden=256,
    seq_window_size=64,
    historical_attn_heads=2,
    residual_attn_heads=1,
)


def get_model_config(cpu_test: bool = False) -> ModelConfig:
    return CPU_TEST_CONFIG if cpu_test else PROD_CONFIG


def get_env_config(cpu_test: bool = False) -> Dict[str, Any]:
    """Reads optional tracking/checkpoint environment configuration safely."""
    default_ckpt_dir = (
        "/kaggle/working/checkpoints_JarvisGPT_1.5B"
        if os.path.exists("/kaggle")
        else "./checkpoints_JarvisGPT_1.5B"
    )
    return {
        "hf_token": os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "",
        "wandb_api_key": os.getenv("WANDB_API_KEY", "").strip(),
        "wandb_entity": os.getenv("WANDB_ENTITY", "").strip(),
        "wandb_project": os.getenv(
            "WANDB_PROJECT",
            "JarvisGPT_1.5B_CPU_Tests" if cpu_test else "JarvisGPT_1.5B",
        ).strip(),
        "wandb_run_id": os.getenv("WANDB_RUN_ID", "").strip(),
        "wandb_run_name": os.getenv("WANDB_RUN_NAME", "JarvisGPT_1.5B_pretrain").strip(),
        "wandb_artifact_name": os.getenv("WANDB_ARTIFACT_NAME", "JarvisGPT_1.5B_checkpoint").strip(),
        "wandb_xla_cache_artifact": os.getenv("WANDB_XLA_CACHE_ARTIFACT", "JarvisGPT_1.5B_xla_cache").strip(),
        "refresh_xla_cache": os.getenv("JARVIS_REFRESH_XLA_CACHE", "0") == "1",
        "checkpoint_dir": os.getenv("CHECKPOINT_DIR", default_ckpt_dir),
        "discord_webhook": os.getenv("DISCORD_WEBHOOK", "").strip(),
    }
