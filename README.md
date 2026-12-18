# JarvisGPT

**JarvisGPT-1.5B (v3)** is an open-source, from-scratch decoder-only hybrid Transformer LLM written in **pure JAX**, designed to pretrain a **1.497B-parameter (817.4M active)** model across **100B tokens** on multi-core TPUs (`v3-8` / `v5e-8`) with full support for CPU multi-core smoke tests.

> **Version History (preserved in git):**
> - **v2b (`LatentGPT1B`, 1.198B, PyTorch):** [`8edb958`](https://github.com/sushobhan4/JarvisGPT/commit/8edb958)
> - **v2a (`LatentGPT`, 167.02M, PyTorch):** [`e535429`](https://github.com/sushobhan4/JarvisGPT/commit/e535429)
> - **v1 (vanilla GPT, 17.70M, PyTorch):** [`f826510`](https://github.com/sushobhan4/JarvisGPT/commit/f826510)

---

## Architecture Overview (v3 — `JarvisGPT-1.5B`)

JarvisGPT-1.5B uses a **4 Macro-Block × 6 Sublayer (`24`-layer)** hybrid architecture combining:

- **Multi-Head Latent Attention (MLA) + 4:1 GQA:** Projects inputs through a low-rank K/V latent bottleneck (`2048 → 512 → 4 KV heads × 128`) with **QK-RMSNorm** and **per-document RoPE** (resets at EOS boundaries).
- **Hybrid Sliding-Window & Global Causal Attention:** Sublayers `0–4` of each macro-block use local sliding-window causal attention (`W = 1024`), while sublayer `5` runs full intra-document global causal attention — all strictly isolated via `same_doc_mask`.
- **Historical Latent Attention (HLA):** On sublayers `4` and `5` of every macro-block (`8` layers total), distant same-document tokens beyond `exact_working_tokens` are compressed **4:1** via learned importance scoring, tagged with chunk-center RoPE, and attended across `4` heads (`head_dim = 512`, learnable residual gate init `0.1`).
- **Block Attention Residuals (AttnRes):** On sublayer `5` of each macro-block, a depth-only `1`-head attention layer (`head_dim = 128`, QK-RMSNorm, residual gate init `0.1`) attends over the `5` prior sublayer residual streams inside the same macro-block to mitigate depth-wise dilution.
- **Auxiliary-Loss-Free Top-2+1 SwiGLU MoE:** Every sublayer replaces dense FFN with **`8` routed + `1` dedicated shared SwiGLU expert** (`expert_hidden = 768`). Load balancing uses a dynamic per-layer `routing_bias` updated by `1e-3 * (1/8 - freq)` (clipped to `[-2.0, 2.0]`) instead of an auxiliary loss penalty. Macro-block `0` sublayers `0–3` add deterministic position-hash bias (`+0.5`) via `(pos_ids * 5 + 1 + sub_idx) & 7` to break early-layer routing symmetry.
- **Scanned Macro-Block Execution:** Uses nested `jax.lax.scan` + `jax.checkpoint` over identical early sublayers and macro-blocks to minimize XLA compile time and HBM footprint.

```mermaid
flowchart TD
    In["Input Token IDs (B, T) -> Tied Embedding (32000 x 2048)"]
    In --> MB["4x Macro-Blocks (jax.lax.scan)"]

    subgraph MacroBlock ["Inside Each 6-Layer Macro-Block"]
        direction TB
        S03["Sublayers 0-3 (jax.lax.scan): MLA + SWA (W=1024) + MoE"]
        S4["Sublayer 4: MLA + SWA (W=1024) + 4:1 HLA + MoE"]
        S5["Sublayer 5: MLA + Global Causal + 4:1 HLA + Block AttnRes + MoE"]
        S03 --> S4 --> S5
    end

    MB --> Norm["Final RMSNorm -> Tied LM Head (32000)"]
    Norm --> Out["Logits / Intra-Document Cross-Entropy Loss"]
```

### Model Specification (`PROD_CONFIG`)

| Specification | Value |
| --- | --- |
| Total parameters | **1,496,867,852** (`~1.497B`) |
| Active parameters / token | **817,390,604** (`~817.4M`, `54.6%` active compute) |
| Native context length | `4096` (Phase 1: `2048` → Phase 2: `4096`) |
| Vocabulary / Tokenizer | `32,000` (`NousResearch/Llama-2-7b-hf`, tied weights, `BOS=1`, `EOS=2`) |
| Depth / Layout | `24` layers (`4` macro-blocks × `6` sublayers) |
| Hidden size (`d_model`) | `2048` |
| Attention heads (`Q` / `KV`) | `16` Q / `4` KV (`head_dim = 128`, `4:1` GQA) |
| KV latent dim (`kv_latent_dim`) | `512` (`4:1` MLA compression) |
| Sliding window (`seq_window_size`) | `1024` (sublayers `0–4`; global on sublayer `5`) |
| HLA compression / heads | `4:1` chunk compression, `4` heads (`head_dim = 512`), `8` layers |
| Block AttnRes | `1` depth head (`head_dim = 128`), `4` layers (sublayer `5`) |
| MoE configuration | `8` routed + `1` shared SwiGLU (`expert_hidden = 768`, Top-`2` routed) |
| Normalization | `RMSNorm` (FP32 variance/rsqrt) + QK-RMSNorm |
| Positional encoding | Per-document RoPE (`base = 10,000`, resets at EOS) |
| Compute dtype | `bfloat16` |
| Optimizer | Factored Adafactor (`clip_norm = 1.0`, `wd = 0.01` on 2D+ non-norm/gate weights) |

---

## Two-Phase 100B Pretraining Curriculum (70:30 Split)

Training maintains a constant effective batch size of **`131,072` tokens/step** across hardware topologies (e.g., on 8 TPU cores: `MB=1, GA=8` in Phase 1 and `MB=1, GA=4` in Phase 2; on 1 device: `MB=2, GA=32` / `MB=1, GA=32`):

| Phase | Token Range | Share | Steps | Seq Len (`T`) | Exact Working Memory | HLA Status | Cosine LR Schedule | Warmup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Phase 1** | `0 → 70B` | `70%` | `534,057` | `2048` | `2048` tokens | Dormant (full exact MLA) | `3.0e-4 → 6.0e-5` | `2,500` steps |
| **Phase 2** | `70B → 100B` | `30%` | `228,881` | `4096` | `1024` tokens | **Active** (up to `768` 4:1 latents) | `6.0e-5 → 2.5e-5` | `500` steps |
| **Total** | **`100B`** | `100%` | **`762,938`** | — | — | — | — | — |

### Streaming Data Mix

Documents are streamed with O(1) stateful cursor resume (`ds.state_dict()` / `load_state_dict()`) and permanently retired at EOF after one unique pass (`0` repeated tokens), packed back-to-back with EOS boundary target masking (`y[x == EOS] = -100`):

| Dataset | Hugging Face Source | Weight |
| --- | --- | --- |
| **FineWeb-Edu** | `HuggingFaceFW/fineweb-edu` (`train`) | `61%` |
| **Cosmopedia-v2** | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `25%` |
| **FineMath-3plus** | `HuggingFaceTB/finemath` (`finemath-3plus`) | `10%` |
| **Wikipedia** | `wikimedia/wikipedia` (`20231101.en`) | `4%` |

---

## Evolution: v1 → v2a → v2b → v3

| Feature | v1 ([`f826510`](https://github.com/sushobhan4/JarvisGPT/commit/f826510)) | v2a ([`e535429`](https://github.com/sushobhan4/JarvisGPT/commit/e535429)) | v2b ([`8edb958`](https://github.com/sushobhan4/JarvisGPT/commit/8edb958)) | **v3 (`JarvisGPT-1.5B`)** |
| --- | --- | --- | --- | --- |
| Framework | PyTorch | PyTorch | PyTorch | **Pure JAX (`jax.jit` + `shard_map`)** |
| Total / Active params | `17.70M` | `167.02M` | `1.198B` | **`1.497B` / `817.4M` (`54.6%`)** |
| Layers / Width | `6L, d=256` | `8L, d=1024` | `24L, d=2048` | **`24L (4×6), d=2048`** |
| Context length | `128` | `1024` | `512` | **`2048 → 4096`** |
| Attention | Standard MHA | Latent MHA + SWA | Latent GQA (`16Q/8KV`) + SWA | **MLA + 4:1 GQA + SWA + doc-isolated global** |
| Long-range memory | — | — | — | **4:1 RoPE-indexed HLA (`8` layers)** |
| Depth residual | Standard residual | `BlockAttnRes` | Rolling depth memory (`W=6`) | **Depth-only Block AttnRes (`4` layers)** |
| FFN / Experts | Dense GELU MLP | Dense SwiGLU | Dense SwiGLU (`5504`) | **Aux-Loss-Free Top-2+1 SwiGLU MoE (`8+1`)** |
| Data pipeline | In-memory JSON | Memmap `.bin` | Memmap `.bin` | **Multi-source HF stream w/ O(1) cursor resume** |
| Token budget | Epoch-based | `5.2B` target | `5.2B` target | **`100B` (70B P1 + 30B P2)** |

---

## Repository Structure

```text
.
├── README.md                     # Project overview, architecture, and usage
└── base_model/
    ├── config.py                 # ModelConfig (PROD / CPU_TEST), curriculum, and env-only config
    ├── model.py                  # Pure JAX architecture (MLA+GQA, SWA, HLA, AttnRes, MoE)
    ├── tokenizer.py              # Fast torch-free Rust LLaMA-2 BPE loader (AutoTokenizer fallback)
    ├── checkpoint.py             # Atomic .pkl save/load, JAX -> PyTorch export, optional W&B sync
    ├── pretraining/
    │   ├── data.py               # MultiSourceStreamer & async PackedBatchIterator
    │   ├── optimizer.py          # Factored Adafactor, 2-phase LR schedule, MoE routing bias update
    │   ├── xla_cache.py          # Optional persistent XLA compilation cache tarball sync via W&B
    │   └── train.py              # Split-compiled 2-phase TPU/CPU pretraining orchestrator
    ├── sft/
    │   └── README.md             # Supervised Fine-Tuning stage (planned)
    └── rlhf/
        └── README.md             # RLHF / preference alignment stage (planned)
```

---

## Quick Start

### 1. Dependencies

Core packages required for training:
- `jax` (for TPU: install `jax[tpu]` matching your TPU runtime)
- `numpy`
- `tokenizers` and `huggingface_hub` (fast torch-free tokenizer loading)
- `datasets` (multi-source streaming)
- `wandb` *(optional — logging, checkpoint artifacts, and XLA cache sync)*
- `torch` *(optional — only needed for `convert_jax_to_pytorch` export)*

### 2. Run a local 2-virtual-CPU smoke test

Uses `CPU_TEST_CONFIG` (`24` layers, `d_model=512`) and synthetic in-memory batches to verify the full JAX `shard_map`, `lax.scan`, HLA, AttnRes, MoE, and Factored Adafactor pipeline without TPU hardware or downloads:

```bash
python -m base_model.pretraining.train --cpu-test --max-steps 2 --no-wandb
```

### 3. Run TPU pretraining

```bash
python -m base_model.pretraining.train --max-hours 9.0 --save-every 2500 --log-every 10
```

#### CLI Options (`base_model/pretraining/train.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--cpu-test` | `False` | Virtualize 2 CPU devices with scaled-down `CPU_TEST_CONFIG` |
| `--max-steps` | `0` | Optional cap on optimizer steps (`0` = full 100B curriculum) |
| `--max-hours` | `9.0` | Session wall-clock cap (hard-clamped to `9.0h`) |
| `--exit-buffer-minutes` | auto (`4–12m`) | Reserve time before session cap for checkpoint upload |
| `--save-every` | `2500` | Checkpoint interval in optimizer steps |
| `--log-every` | `10` | Logging interval in optimizer steps |
| `--min-resume-step` | `0` | Ignore local checkpoints below this step |
| `--no-wandb` | `False` | Disable W&B logging, artifacts, and XLA cache sync |

### 4. Environment Variables (No Hardcoded Secrets)

All credentials and tracking settings are read strictly from the environment:

| Variable | Purpose |
| --- | --- |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Optional Hugging Face token for gated datasets/tokenizers |
| `WANDB_API_KEY` | Optional Weights & Biases API key |
| `WANDB_ENTITY` | Optional W&B entity/username |
| `WANDB_PROJECT` | W&B project name (default: `JarvisGPT_1.5B`) |
| `WANDB_RUN_ID` | Stable W&B run ID for cross-session resume |
| `WANDB_RUN_NAME` | Run display name (default: `JarvisGPT_1.5B_pretrain`) |
| `WANDB_ARTIFACT_NAME` | Checkpoint artifact name (default: `JarvisGPT_1.5B_checkpoint`) |
| `WANDB_XLA_CACHE_ARTIFACT` | XLA cache tarball artifact name (default: `JarvisGPT_1.5B_xla_cache`) |
| `CHECKPOINT_DIR` | Local checkpoint directory (default: `./checkpoints_JarvisGPT_1.5B`) |
| `JARVIS_JAX_CACHE_DIR` | Local JAX persistent compilation cache directory |
| `JARVIS_REFRESH_XLA_CACHE` | Set to `1` to clear and rebuild cached XLA executables |
| `JARVIS_MAX_HOURS` | Alternate env override for `--max-hours` |
| `JARVIS_MIN_RESUME_STEP` | Alternate env override for `--min-resume-step` |
| `JARVIS_DEVICE` | Set to `CPU` to force CPU test mode |
| `DISCORD_WEBHOOK` | Optional webhook URL for phase-transition and session-limit alerts |

---

## Checkpointing & PyTorch Export

- `base_model/checkpoint.py` saves atomic local `.pkl` checkpoints containing `params`, `opt_state`, `aux_state` (`routing_bias`), `step`, `phase`, `total_tokens`, `loss_ema`, `docs_consumed`, and `stream_state`.
- When W&B is enabled, checkpoints and XLA compilation caches are synced as versioned W&B Artifacts.
- `convert_jax_to_pytorch(jax_params, routing_bias, cfg)` converts a JAX checkpoint tree into a transposed PyTorch `state_dict` for serving or downstream fine-tuning.

---

## License & Status

Pretraining for **JarvisGPT-1.5B (v3)** is actively in progress; `sft/` and `rlhf/` are scaffolded for upcoming post-training stages. Pretrained base checkpoints require instruction tuning and alignment for assistant-style chat behavior.
