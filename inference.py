"""Text generation CLI for LatentGPT-1B (v2b)."""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import LatentGPT1B, LatentGPT1BConfig

TOKENIZER_NAME = "NousResearch/Llama-2-7b-hf"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(checkpoint_path: str, cfg: LatentGPT1BConfig, device: torch.device) -> LatentGPT1B:
    model = LatentGPT1B.from_config(cfg).to(device)
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Checkpoint loaded successfully.")
    if isinstance(checkpoint, dict):
        if "global_step" in checkpoint:
            print(f"Global Step: {checkpoint['global_step']:,}")
        if "trained_tokens" in checkpoint:
            print(f"Trained Tokens: {checkpoint['trained_tokens'] / 1e9:.3f}B")
    return model


@torch.inference_mode()
def generate(
    model: LatentGPT1B,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_seq_len: int = 512,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
) -> str:
    encoded = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if encoded.size(1) == 0:
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
        encoded = torch.tensor([[bos_id]], dtype=torch.long, device=device)

    input_ids = encoded
    for _ in range(max_new_tokens):
        context = input_ids[:, -max_seq_len:]
        logits = model(context)
        next_token_logits = logits[:, -1, :].clone()

        if repetition_penalty != 1.0:
            for token_id in set(input_ids[0].tolist()):
                if next_token_logits[0, token_id] < 0:
                    next_token_logits[0, token_id] *= repetition_penalty
                else:
                    next_token_logits[0, token_id] /= repetition_penalty

        if temperature <= 0:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        else:
            next_token_logits = next_token_logits / temperature

            if top_k > 0:
                values, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                min_value = values[:, -1]
                next_token_logits[next_token_logits < min_value.unsqueeze(-1)] = -float("inf")

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_mask = cumulative_probs > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = 0
                indices_to_remove = sorted_mask.scatter(1, sorted_indices, sorted_mask)
                next_token_logits[indices_to_remove] = -float("inf")

            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with LatentGPT-1B (v2b).")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest_checkpoint.pt")
    parser.add_argument("--tokenizer", type=str, default=TOKENIZER_NAME)
    parser.add_argument("--prompt", type=str, default="The sky is ")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=24)
    parser.add_argument("--n-heads", type=int, default=16)
    parser.add_argument("--n-kv-heads", type=int, default=8)
    parser.add_argument("--kv-latent-dim", type=int, default=512)
    parser.add_argument("--ffn-hidden", type=int, default=5504)
    parser.add_argument("--depth-window", type=int, default=6)
    parser.add_argument("--compressed-dim", type=int, default=256)
    parser.add_argument("--n-memory-tokens", type=int, default=64)
    parser.add_argument("--depth-attn-heads", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    cfg = LatentGPT1BConfig(
        vocab_size=len(tokenizer),
        max_seq_len=args.max_seq_len,
        window_size=args.window_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        kv_latent_dim=args.kv_latent_dim,
        ffn_hidden=args.ffn_hidden,
        dropout=0.0,
        depth_window=args.depth_window,
        compressed_dim=args.compressed_dim,
        n_memory_tokens=args.n_memory_tokens,
        depth_attn_heads=args.depth_attn_heads,
        use_grad_checkpoint=False,
    )
    model = load_model(args.checkpoint, cfg, device)

    output = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    print("\n" + "=" * 80)
    print(output)
    print("=" * 80)


if __name__ == "__main__":
    main()
