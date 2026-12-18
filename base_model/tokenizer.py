"""Fast torch-free Rust tokenizer wrapper for LLaMA-2 SentencePiece BPE."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from base_model.config import TOKENIZER_NAME


class FastLlama2Tokenizer:
    """Bit-exact Rust `tokenizers` wrapper matching Hugging Face `legacy=False`."""

    def __init__(self, tok: Any):
        self._tok = tok

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def __call__(self, texts: Any, add_special_tokens: bool = False) -> Dict[str, Any]:
        if isinstance(texts, str):
            return {"input_ids": self._tok.encode(texts, add_special_tokens=add_special_tokens).ids}
        return {
            "input_ids": [
                enc.ids
                for enc in self._tok.encode_batch(list(texts), add_special_tokens=add_special_tokens)
            ]
        }


def load_llama2_tokenizer(model_id: str = TOKENIZER_NAME):
    """Loads LLaMA-2 BPE tokenizer via fast Rust `tokenizers` (falls back to `AutoTokenizer`)."""
    t0 = time.time()
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_json_path = hf_hub_download(model_id, "tokenizer.json")
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

        # Match HF SentencePiece legacy=False without importing torch/transformers
        tok_cfg["normalizer"] = None
        tok_cfg["pre_tokenizer"] = {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "first",
            "split": False,
        }
        if isinstance(tok_cfg.get("model"), dict):
            tok_cfg["model"]["unk_token"] = None
            tok_cfg["model"].setdefault("ignore_merges", False)

        tok = Tokenizer.from_str(json.dumps(tok_cfg))
        print(
            f"[Tokenizer] Loaded fast Rust tokenizer '{model_id}' in {time.time() - t0:.2f}s (torch-free).",
            flush=True,
        )
        return FastLlama2Tokenizer(tok)
    except Exception as exc:
        print(
            f"[Tokenizer Warning] Fast Rust loader failed ({exc}); falling back to AutoTokenizer...",
            flush=True,
        )
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        print(
            f"[Tokenizer] Loaded AutoTokenizer fallback '{model_id}' in {time.time() - t0:.2f}s.",
            flush=True,
        )
        return tok
