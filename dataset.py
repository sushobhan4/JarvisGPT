"""Memory-mapped binary token dataset for LatentGPT pretraining."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class BinaryTokenDataset(Dataset):
    """Reads non-overlapping (x, y) token sequences from a flat memmap binary file."""

    def __init__(self, bin_path: str, seq_len: int, dtype=np.uint32):
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.dtype = dtype
        self.data = np.memmap(bin_path, dtype=dtype, mode="r")
        n_tokens = len(self.data)
        self.n_samples = (n_tokens - (seq_len + 1)) // seq_len

        if self.n_samples <= 0:
            raise ValueError(
                f"Dataset too small: {n_tokens} tokens for seq_len={seq_len}"
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
