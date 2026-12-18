"""Pretraining script for LatentGPT (v2a) on TPU (torch_xla), CUDA, or CPU.

Supports optional Weights & Biases logging and cloud artifact checkpoint sync
so training can resume cleanly across sessions and accounts.

Environment variables (optional):
    WANDB_API_KEY   API key for Weights & Biases (or stored in Kaggle Secrets)
    WANDB_ENTITY    W&B entity/username
    WANDB_PROJECT   W&B project name
    WANDB_RUN_ID    Stable W&B run ID for cross-session resume
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from dataset import BinaryTokenDataset
from model import LatentGPT, LatentGPTConfig, count_parameters

try:
    import wandb
except ImportError:
    wandb = None


# =============================================================================
# DEFAULTS
# =============================================================================

TOKENIZER_NAME = "NousResearch/Llama-2-7b-hf"
TARGET_TOTAL_TOKENS = 5_217_273_779
TOKEN_DTYPE = np.uint32

# Model defaults (167.02M params with vocab_size=32,000)
MAX_SEQ_LEN = 1024
WINDOW_SIZE = 256
D_MODEL = 1024
N_LAYERS = 8
N_HEADS = 16
LATENT_DIM = 512
FFN_HIDDEN = D_MODEL * 4
DROPOUT = 0.1

# Training defaults
BATCH_SIZE = 32
LR = 3e-4
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 500
GRAD_CLIP_NORM = 1.0
GRAD_CHECKPOINT = True
LOG_EVERY = 100
SAVE_EVERY = 5000
NUM_WORKERS = 4
SEED = 42


# =============================================================================
# HELPERS
# =============================================================================


def set_seed(seed: int, rank: int = 0) -> None:
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def resolve_wandb_key() -> str:
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if key:
        return key
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("WANDB_API_KEY").strip()
    except Exception:
        return ""


def init_wandb_if_enabled(args: argparse.Namespace, is_master: bool) -> bool:
    if args.no_wandb or not is_master:
        return False
    if wandb is None:
        print("[wandb] wandb package not installed; continuing without W&B.")
        return False

    os.environ.setdefault("WANDB_SILENT", "true")
    api_key = resolve_wandb_key()
    if api_key:
        wandb.login(key=api_key)
    elif not os.environ.get("WANDB_MODE"):
        print("[wandb] No WANDB_API_KEY found; continuing without W&B.")
        return False

    init_kwargs: dict[str, Any] = {
        "project": args.wandb_project,
        "resume": "allow",
        "config": {
            "model_d_model": args.d_model,
            "model_n_layers": args.n_layers,
            "model_n_heads": args.n_heads,
            "model_latent_dim": args.latent_dim,
            "model_ffn_hidden": args.ffn_hidden,
            "window_size": args.window_size,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_seq_len": args.max_seq_len,
            "target_tokens": args.target_tokens,
        },
    }
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    if args.wandb_run_id:
        init_kwargs["id"] = args.wandb_run_id

    wandb.init(**init_kwargs)
    return True


def _artifact_ref(args: argparse.Namespace) -> str:
    name = f"{args.wandb_run_id or 'latentgpt'}_checkpoint"
    if args.wandb_entity:
        return f"{args.wandb_entity}/{args.wandb_project}/{name}:latest"
    return f"{args.wandb_project}/{name}:latest"


def _log(msg: str, use_xla: bool, xm: Any = None) -> None:
    if use_xla and xm is not None:
        xm.master_print(msg)
    else:
        print(msg, flush=True)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
    trained_tokens: int,
    epoch: int,
    ckpt_path: str,
    args: argparse.Namespace,
    use_xla: bool,
    wandb_active: bool,
    xm: Any = None,
) -> None:
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    checkpoint_data = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": global_step,
        "trained_tokens": trained_tokens,
        "epoch": epoch,
    }

    if use_xla:
        xm.save(checkpoint_data, ckpt_path)
        is_master = xm.is_master_ordinal()
    else:
        torch.save(checkpoint_data, ckpt_path)
        is_master = True

    _log(f"[ckpt] Local save completed at step {global_step:,}: {ckpt_path}", use_xla, xm)

    if is_master and wandb_active and wandb is not None:
        try:
            _log("[ckpt] Uploading checkpoint artifact to W&B...", use_xla, xm)
            artifact_name = f"{args.wandb_run_id or 'latentgpt'}_checkpoint"
            artifact = wandb.Artifact(name=artifact_name, type="model")
            artifact.add_file(ckpt_path)
            wandb.log_artifact(artifact, aliases=["latest", f"step_{global_step}"])
            _log("[ckpt] Cloud sync successful.", use_xla, xm)
        except Exception as exc:
            _log(f"[ckpt] Cloud sync failed: {exc}", use_xla, xm)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    ckpt_path: str,
    args: argparse.Namespace,
    use_xla: bool,
    wandb_active: bool,
    xm: Any = None,
) -> tuple[int, int, int]:
    is_master = xm.is_master_ordinal() if use_xla else True
    has_checkpoint = False

    if is_master:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            has_checkpoint = True
            _log(f"[ckpt] Found local checkpoint: {ckpt_path}", use_xla, xm)
        elif wandb_active and wandb is not None:
            ref = _artifact_ref(args)
            try:
                _log(f"[ckpt] Querying W&B artifact: {ref}", use_xla, xm)
                artifact = wandb.use_artifact(ref)
                artifact.download(root=args.checkpoint_dir)
                if os.path.exists(ckpt_path):
                    has_checkpoint = True
                    _log("[ckpt] Cloud checkpoint retrieved.", use_xla, xm)
                else:
                    _log("[ckpt] Artifact downloaded but expected filename not found.", use_xla, xm)
            except Exception as exc:
                _log(f"[ckpt] No cloud checkpoint found; starting fresh. ({exc})", use_xla, xm)

    if use_xla:
        flag = torch.tensor(1 if has_checkpoint else 0, dtype=torch.int32, device=device)
        xm.rendezvous("checkpoint_download_lock")
        has_checkpoint = xm.all_reduce(xm.REDUCE_SUM, flag).item() > 0

    if not has_checkpoint:
        return 0, 0, 0

    _log("[ckpt] Loading checkpoint state...", use_xla, xm)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    move_optimizer_state_to_device(optimizer, device)
    scheduler.load_state_dict(checkpoint["scheduler"])

    global_step = int(checkpoint["global_step"])
    trained_tokens = int(checkpoint["trained_tokens"])
    epoch = int(checkpoint["epoch"])
    _log(
        f"[ckpt] Resumed at step {global_step:,} | Trained: {trained_tokens / 1e9:.3f}B tokens",
        use_xla,
        xm,
    )
    return global_step, trained_tokens, epoch


def resolve_backend(requested: str) -> str:
    if requested == "tpu":
        return "tpu"
    if requested == "cuda":
        return "cuda"
    if requested == "cpu":
        return "cpu"
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return "tpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# =============================================================================
# TRAINING WORKER
# =============================================================================


def train_worker(rank: int, args: argparse.Namespace, backend: str) -> None:
    use_xla = backend == "tpu"
    xm = xr = pl = None

    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore
        import torch_xla.distributed.parallel_loader as pl  # type: ignore
        import torch_xla.runtime as xr  # type: ignore

        device = xm.xla_device()
        world_size = xr.world_size()
        is_master = xm.is_master_ordinal()
    else:
        device = torch.device("cuda" if backend == "cuda" else "cpu")
        world_size = 1
        is_master = True

    set_seed(args.seed, rank)
    wandb_active = init_wandb_if_enabled(args, is_master)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    vocab_size = args.vocab_size if args.vocab_size is not None else len(tokenizer)

    cfg = LatentGPTConfig(
        vocab_size=vocab_size,
        max_seq_len=args.max_seq_len,
        window_size=args.window_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        latent_dim=args.latent_dim,
        ffn_hidden=args.ffn_hidden,
        dropout=args.dropout,
        use_grad_checkpoint=args.grad_checkpoint,
    )
    model = LatentGPT.from_config(cfg).to(device)
    _log(
        f"[model] LatentGPT v2a initialized | {count_parameters(model):,} trainable params | device={device}",
        use_xla,
        xm,
    )

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "norm" in name or "bias" in name or "token_emb" in name or "queries" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    estimated_total_steps = args.target_tokens // (args.batch_size * args.max_seq_len * world_size)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return (step + 1) / max(1, args.warmup_steps)
        t = (step - args.warmup_steps) / max(1, estimated_total_steps - args.warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return max(0.10, 0.5 * (1.0 + math.cos(math.pi * t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ckpt_path = os.path.join(args.checkpoint_dir, "latest_checkpoint.pt")
    global_step, trained_tokens, start_epoch = load_checkpoint(
        model,
        optimizer,
        scheduler,
        device,
        ckpt_path,
        args,
        use_xla,
        wandb_active,
        xm,
    )

    dataset = BinaryTokenDataset(args.data_path, args.max_seq_len, TOKEN_DTYPE)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        drop_last=True,
    )
    train_loader = pl.MpDeviceLoader(loader, device) if use_xla else loader

    model.train()
    epoch = start_epoch
    running_loss = 0.0
    log_steps = 0
    log_start = time.time()

    try:
        while trained_tokens < args.target_tokens:
            sampler.set_epoch(epoch)

            for x, y in train_loader:
                if trained_tokens >= args.target_tokens:
                    break
                if args.max_steps is not None and global_step >= args.max_steps:
                    break

                if not use_xla:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                if use_xla:
                    xm.optimizer_step(optimizer)
                else:
                    optimizer.step()
                scheduler.step()

                batch_tokens = x.numel()
                trained_tokens += int(batch_tokens * world_size)
                global_step += 1
                running_loss += loss.detach().item()
                log_steps += 1

                if global_step % args.log_every == 0:
                    avg_loss = running_loss / max(log_steps, 1)
                    elapsed = max(time.time() - log_start, 1e-6)
                    toks_per_s = (log_steps * args.batch_size * world_size * args.max_seq_len) / elapsed
                    lr_now = scheduler.get_last_lr()[0]

                    _log(
                        f"Step {global_step:,} | "
                        f"Loss {avg_loss:.4f} | "
                        f"LR {lr_now:.2e} | "
                        f"{toks_per_s:,.0f} tok/s | "
                        f"Trained: {trained_tokens / 1e9:.3f}B",
                        use_xla,
                        xm,
                    )

                    if is_master and wandb_active and wandb is not None:
                        wandb.log(
                            {
                                "train/loss": avg_loss,
                                "train/learning_rate": lr_now,
                                "perf/tokens_per_sec": toks_per_s,
                                "progress/trained_tokens_billions": trained_tokens / 1e9,
                                "progress/epoch": epoch,
                            },
                            step=global_step,
                        )

                    running_loss = 0.0
                    log_steps = 0
                    log_start = time.time()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        global_step,
                        trained_tokens,
                        epoch,
                        ckpt_path,
                        args,
                        use_xla,
                        wandb_active,
                        xm,
                    )

            if args.max_steps is not None and global_step >= args.max_steps:
                break

            epoch += 1
            gc.collect()
    except KeyboardInterrupt:
        _log("[interrupt] Saving checkpoint before exit...", use_xla, xm)
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            global_step,
            trained_tokens,
            epoch,
            ckpt_path,
            args,
            use_xla,
            wandb_active,
            xm,
        )

    if is_master and wandb_active and wandb is not None:
        wandb.finish()
    _log(
        f"Training complete. Steps: {global_step:,} | Trained: {trained_tokens / 1e9:.3f}B tokens",
        use_xla,
        xm,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain LatentGPT (v2a).")
    parser.add_argument(
        "--data-path",
        type=str,
        default=os.environ.get("DATA_PATH", "data/shuffled_training_data.bin"),
        help="Path to flat uint32 tokenized binary file.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=os.environ.get("CHECKPOINT_DIR", "checkpoints"),
        help="Directory for saving/loading checkpoints.",
    )
    parser.add_argument("--tokenizer", type=str, default=TOKENIZER_NAME)
    parser.add_argument("--vocab-size", type=int, default=None)

    # Architecture
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--d-model", type=int, default=D_MODEL)
    parser.add_argument("--n-layers", type=int, default=N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=N_HEADS)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--ffn-hidden", type=int, default=FFN_HIDDEN)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    parser.set_defaults(grad_checkpoint=GRAD_CHECKPOINT)

    # Optimization
    parser.add_argument("--target-tokens", type=int, default=TARGET_TOTAL_TOKENS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--grad-clip-norm", type=float, default=GRAD_CLIP_NORM)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps.")

    # Runtime
    parser.add_argument("--device", choices=("auto", "tpu", "cuda", "cpu"), default="auto")
    parser.add_argument("--nprocs", type=int, default=1, help="Number of XLA TPU processes.")
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)

    # W&B
    parser.add_argument("--wandb-entity", type=str, default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-project", type=str, default=os.environ.get("WANDB_PROJECT", "LatentGPT-TPU"))
    parser.add_argument("--wandb-run-id", type=str, default=os.environ.get("WANDB_RUN_ID", ""))
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = resolve_backend(args.device)

    if backend == "tpu":
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        os.environ.setdefault("XLA_USE_BF16", "1")
        import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore

        xmp.spawn(train_worker, args=(args, backend), nprocs=args.nprocs, start_method="spawn")
    else:
        train_worker(0, args, backend)


if __name__ == "__main__":
    main()
