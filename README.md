# JarvisGPT

**JarvisGPT v2b (`LatentGPT1B`)** is an open-source, from-scratch **1.198B-parameter** decoder-only Transformer pretraining pipeline in PyTorch designed for **TPU (`torch_xla`, BF16)**, **CUDA**, and **CPU**.

> Previous versions are preserved in git history:
> - **v2a (`LatentGPT`, 167.02M):** commit [`e535429`](https://github.com/sushobhan4/JarvisGPT/commit/e535429)
> - **v1 (vanilla GPT, 17.70M):** commit [`f826510`](https://github.com/sushobhan4/JarvisGPT/commit/f826510)

---

## Architecture Highlights (v2b — `LatentGPT1B`, 1.198B)

- **Latent Grouped-Query Attention (GQA + low-rank K/V bottleneck):** `16` query heads / `8` KV heads (`2×` GQA ratio) with zero-copy `expand` + `reshape`, routing keys and values through a `512`-dim latent bottleneck.
- **Hybrid Local + Global Causal Attention:** Alternates global causal attention (even layers) with sliding-window causal attention (odd layers, `window_size=256`).
- **Rolling Cross-Layer Depth Memory:**
  - `SequenceCompressor` uses learned attention pooling (`64` query tokens) to compress each layer's hidden state into `[B, 64, 256]`.
  - `LocalDepthCrossAttention` (`4` heads) cross-attends to a rolling deque of the previous `6` layer summaries (`depth_window=6`).
  - Detaches hidden states *before* compression (`compressors[i](x.detach())`), keeping backward graphs bounded at layer boundaries while allowing `SequenceCompressor` parameters to train.
- **Rotary Positional Embeddings (RoPE)** shared across layers.
- **RMSNorm (FP32 compute)** and bias-free **SwiGLU** feed-forward layers (`ffn_hidden=5504`).
- **Weight Tying:** Shared `token_emb` and bias-free `lm_head` weights.

### Default Configuration (`LatentGPT1BConfig`)

| Parameter | Value |
| --- | --- |
| Total trainable parameters | **1,198,196,736** (`1.198B`) |
| Weight memory (BF16/FP16 / FP32) | `2.23 GiB` / `4.46 GiB` |
| Tokenizer / Vocab size | `NousResearch/Llama-2-7b-hf` (`32,000`) |
| Context length (`max_seq_len`) | `512` |
| Sliding window (`window_size`) | `256` (odd layers) |
| Hidden size (`d_model`) | `2048` |
| Layers (`n_layers`) | `24` |
| Attention heads (`n_heads` / `n_kv_heads`) | `16` Q / `8` KV (`head_dim=128`) |
| K/V latent dim (`kv_latent_dim`) | `512` |
| SwiGLU hidden dim (`ffn_hidden`) | `5504` |
| Depth memory (`W` / `M` / `Dc` / heads) | `6` / `64` / `256` / `4` |
| Dropout | `0.0` |
| Default optimizer | `Adafactor` (`wd=0.01`, `clip_threshold=1.0`, optional `--optimizer adamw`) |

---

## Evolution: v1 → v2a → v2b

| Component | v1 ([`f826510`](https://github.com/sushobhan4/JarvisGPT/commit/f826510)) | v2a ([`e535429`](https://github.com/sushobhan4/JarvisGPT/commit/e535429)) | v2b (`LatentGPT1B`) |
| --- | --- | --- | --- |
| Parameters | `17.70M` (`d=256, 6L, 8H`) | `167.02M` (`d=1024, 8L, 16H`) | **`1.198B`** (`d=2048, 24L, 16Q/8KV`) |
| Context length | `128` | `1024` | `512` |
| Tokenizer | `tiktoken` (`gpt2`, `50,304`) | `Llama-2` (`32,000`) | `Llama-2` (`32,000`) |
| Positional encoding | Learned absolute | RoPE | RoPE |
| Norm / FFN | `LayerNorm` / GELU MLP | `RMSNorm` / SwiGLU | `RMSNorm` / SwiGLU (`5504`) |
| Attention | Standard MHA | Latent MHA + hybrid window | **Latent GQA** (`16Q/8KV`) + hybrid window |
| Depth / Residual | Standard residual | `BlockAttnRes` | **Rolling Depth Memory** (`W=6, M=64, Dc=256`) |
| Optimizer | `AdamW` | `AdamW` | **`Adafactor`** (default) / `AdamW` |
| Batching | `bs=32` | `bs=32` (`32,768` tok/step) | `micro=1, accum=32` (`16,384` tok/step) |
| Logging | Local `loss.json` | W&B loss / LR / tok/s | + **perplexity** & pre-clip **`grad_norm`** |
| Backends | CUDA FP16 | TPU (`torch_xla` BF16), CUDA, CPU | TPU (`torch_xla` BF16), CUDA, CPU |

---

## Project Structure

```text
.
├── model.py          # LatentGPT1B architecture and config dataclass
├── dataset.py        # Memory-mapped BinaryTokenDataset (uint32)
├── train.py          # Pretraining CLI (Adafactor/AdamW, grad accum, TPU/CUDA/CPU)
├── inference.py      # Text generation CLI (temp, top-k, top-p, repetition penalty)
├── prepare_sft.py    # Downloads & formats UltraChat 200k into SFT JSON
├── param_count.py    # Pure-math parameter and memory estimator
└── requirements.txt  # Python dependencies
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For TPU training, install the `torch_xla` wheel matching your TPU runtime and PyTorch version.

### 2. Inspect parameter count

```bash
python param_count.py
```

Override flags to estimate other sizes:

```bash
python param_count.py --d-model 2048 --n-layers 24 --n-heads 16 --n-kv-heads 8 --kv-latent-dim 512 --ffn-hidden 5504
```

### 3. Pretrain (`train.py`)

`train.py` reads a flat `uint32` memory-mapped binary token file (`--data-path`):

```bash
python train.py \
  --data-path data/shuffled_training_data.bin \
  --checkpoint-dir checkpoints \
  --microbatch-size 1 \
  --grad-accum-steps 32 \
  --max-seq-len 512 \
  --optimizer adafactor \
  --lr 3e-4 \
  --target-tokens 5217273779 \
  --no-wandb
```

#### Optional Weights & Biases logging & cloud checkpoint sync

To resume seamlessly across sessions or machines, set:

```bash
export WANDB_API_KEY="your_api_key"
export WANDB_ENTITY="your_entity"
export WANDB_PROJECT="LatentGPT-1B-TPU"
export WANDB_RUN_ID="your_stable_run_id"
```

Then run `train.py` without `--no-wandb`. Checkpoints are saved locally and uploaded/restored as W&B Artifacts (`<run_id>_checkpoint:latest`), including on `KeyboardInterrupt` and training completion.

### 4. Generate text (`inference.py`)

```bash
python inference.py \
  --checkpoint checkpoints/latest_checkpoint.pt \
  --prompt "The sky is " \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 50 \
  --top-p 0.95 \
  --repetition-penalty 1.1
```

### 5. Prepare SFT data (`prepare_sft.py`)

```bash
python prepare_sft.py \
  --dataset HuggingFaceH4/ultrachat_200k \
  --split train_sft \
  --output-json data/ultrachat_200k_processed/ultrachat_200k_all_conversations.json
```

---

## Disclaimer

This repository is an active research and learning project. Pretrained checkpoints require sufficient compute/data and subsequent instruction tuning to produce coherent assistant behavior.
