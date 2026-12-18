# JarvisGPT

**JarvisGPT v2a (`LatentGPT`)** is an open-source, from-scratch decoder-only Transformer pretraining pipeline in PyTorch designed for **TPU (`torch_xla`, BF16)**, **CUDA**, and **CPU**.

> Looking for the earlier minimal **17.7M** vanilla GPT (**v1**)? It is preserved in git history at commit [`f826510`](https://github.com/sushobhan4/JarvisGPT/commit/f826510).

---

## Architecture Highlights (v2a — `LatentGPT`, 167.02M)

- **Latent Multi-Head Attention (MLA-style bottleneck):** Projects keys and values through a low-rank latent space (`d_model -> 512 -> inner_dim`).
- **Hybrid Local + Global Causal Attention:** Alternates global causal attention (even layers) with sliding-window causal attention (odd layers, `window_size=256`).
- **Block Attention Residuals (`BlockAttnRes`):** Learned depth-wise attention over prior layer hidden states for both the attention and FFN inputs of each block.
- **Rotary Positional Embeddings (RoPE):** Shared rotary embeddings instead of learned absolute position tables.
- **RMSNorm (FP32 compute)** and bias-free **SwiGLU** feed-forward layers.
- **Weight Tying:** Shared `token_emb` and bias-free `lm_head` weights.

### Default Configuration (`LatentGPTConfig`)

| Parameter | Value |
| --- | --- |
| Total trainable parameters | **167,020,544** (`0.167B`) |
| Weight memory (BF16/FP16 / FP32) | `0.31 GiB` / `0.62 GiB` |
| Tokenizer / Vocab size | `NousResearch/Llama-2-7b-hf` (`32,000`) |
| Context length (`max_seq_len`) | `1024` |
| Sliding window (`window_size`) | `256` (odd layers) |
| Hidden size (`d_model`) | `1024` |
| Layers (`n_layers`) | `8` |
| Attention heads (`n_heads`, `head_dim`) | `16` (`64`) |
| K/V latent dim (`latent_dim`) | `512` |
| SwiGLU hidden dim (`ffn_hidden`) | `4096` |
| Dropout | `0.1` |

---

## Evolution: v1 → v2a

| Component | v1 (`f826510`) | v2a (`LatentGPT`) |
| --- | --- | --- |
| Parameters | `17.70M` (`d=256, 6L, 8H`) | `167.02M` (`d=1024, 8L, 16H`) |
| Context length | `128` | `1024` |
| Tokenizer | `tiktoken` (`gpt2`, `50,304`) | `Llama-2` (`32,000`) |
| Positional encoding | Learned absolute embedding | RoPE |
| Normalization / FFN | `LayerNorm` / GELU MLP | `RMSNorm` / SwiGLU |
| Attention | Standard MHA | Latent MHA + global/sliding-window mix |
| Residual routing | Standard residual | `BlockAttnRes` (depth attention) |
| Data pipeline | In-memory JSON | Memory-mapped `uint32` binary stream |
| Checkpointing | Local `.pth` | Local `.pt` + optional W&B Artifact sync |
| Backends | CUDA FP16 | TPU (`torch_xla` BF16), CUDA, CPU |

---

## Project Structure

```text
.
├── model.py          # LatentGPT architecture and config dataclass
├── dataset.py        # Memory-mapped BinaryTokenDataset (uint32)
├── train.py          # Pretraining CLI (TPU / CUDA / CPU, optional W&B sync)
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

For TPU training, also install the `torch_xla` wheel matching your TPU runtime and PyTorch version.

### 2. Inspect parameter count

```bash
python param_count.py
```

Override defaults to estimate other sizes:

```bash
python param_count.py --d-model 1024 --n-layers 12 --n-heads 16 --latent-dim 512 --ffn-hidden 4096
```

### 3. Pretrain (`train.py`)

`train.py` reads a flat `uint32` memory-mapped binary token file (`--data-path`):

```bash
# Auto-detects TPU / CUDA / CPU
python train.py \
  --data-path data/shuffled_training_data.bin \
  --checkpoint-dir checkpoints \
  --batch-size 32 \
  --max-seq-len 1024 \
  --lr 3e-4 \
  --target-tokens 5217273779 \
  --no-wandb
```

#### Optional Weights & Biases logging & cloud checkpoint sync

To resume seamlessly across sessions or machines, set:

```bash
export WANDB_API_KEY="your_api_key"
export WANDB_ENTITY="your_entity"
export WANDB_PROJECT="LatentGPT-TPU"
export WANDB_RUN_ID="your_stable_run_id"
```

Then run `train.py` without `--no-wandb`. Checkpoints are saved locally and uploaded/restored as W&B Artifacts (`<run_id>_checkpoint:latest`).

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

Downloads `HuggingFaceH4/ultrachat_200k` and formats conversations as `<User>...<Bot>...</s>`:

```bash
python prepare_sft.py \
  --dataset HuggingFaceH4/ultrachat_200k \
  --split train_sft \
  --output-json data/ultrachat_200k_processed/ultrachat_200k_all_conversations.json
```

---

## Disclaimer

This repository is an active research and learning project. Pretrained checkpoints require sufficient compute/data and subsequent instruction tuning to produce coherent assistant behavior.
