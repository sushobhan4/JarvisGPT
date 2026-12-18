"""Download and format UltraChat 200k into SFT conversation JSON.

Formats each conversation as:
    <User>...<Bot>...</s><User>...<Bot>...</s>
and records token count per sample using the configured tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os

from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer


def normalize_role(role: str) -> str:
    role = (role or "").strip().lower()
    if role in {"user", "human", "prompt"}:
        return "User"
    if role in {"assistant", "gpt", "bot"}:
        return "Bot"
    if role == "system":
        return "System"
    return role.capitalize() if role else "Message"


def messages_to_text(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = normalize_role(msg.get("role", ""))
        content = (msg.get("content", "") or "").strip()
        if not content:
            continue
        parts.append(f"<{role}>{content}")
        if role == "Bot":
            parts.append("</s>")

    text = "".join(parts)
    if text and not text.endswith("</s>"):
        text += "</s>"
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and convert a chat dataset (default: ultrachat_200k) to SFT JSON."
    )
    parser.add_argument("--dataset", type=str, default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--split", type=str, default="train_sft")
    parser.add_argument("--cache-dir", type=str, default="data/sft_cache")
    parser.add_argument("--tokenizer", type=str, default="NousResearch/Llama-2-7b-hf")
    parser.add_argument(
        "--output-json",
        type=str,
        default="data/ultrachat_200k_processed/ultrachat_200k_all_conversations.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)

    print(f"Loading dataset: {args.dataset} (split={args.split})")
    dataset = load_dataset(args.dataset, split=args.split, cache_dir=args.cache_dir)
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records_written = 0
    with open(args.output_json, "w", encoding="utf-8") as f:
        f.write("[\n")
        first = True

        for example in tqdm(dataset, desc="Converting conversations"):
            messages = example.get("messages", [])
            if not messages:
                continue
            text = messages_to_text(messages)
            if not text:
                continue

            num_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
            record = {"text": text, "num_tokens": num_tokens}

            if not first:
                f.write(",\n")
            json.dump(record, f, ensure_ascii=False)
            first = False
            records_written += 1

        f.write("\n]\n")

    print(f"Saved JSON to: {args.output_json}")
    print(f"Total conversations written: {records_written:,}")


if __name__ == "__main__":
    main()
