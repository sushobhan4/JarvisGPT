"""Multi-source Hugging Face streaming pipeline and async document packer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import queue
import random
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from base_model.config import BOS_TOKEN_ID, DATA_SOURCES, EOS_TOKEN_ID


class MultiSourceStreamer:
    """Streams documents with O(1) stateful cursor resume and zero-repeat EOF retirement."""

    def __init__(
        self,
        tokenizer: Any,
        sources_config: Dict[str, Dict[str, Any]] = DATA_SOURCES,
        seed: int = 42,
        docs_consumed: Optional[Dict[str, int]] = None,
        start_step: int = 0,
        stream_state: Optional[Dict[str, Any]] = None,
    ):
        self.tokenizer = tokenizer
        self.sources_config = sources_config
        self.seed = seed
        self.start_step = start_step
        self.docs_consumed = docs_consumed or {k: 0 for k in sources_config}
        self.sources = list(sources_config.keys())
        self.source_weights = {k: sources_config[k]["weight"] for k in self.sources}
        self.state_lock = threading.Lock()

        if stream_state and isinstance(stream_state, dict):
            self.stream_seed = int(stream_state.get("stream_seed", seed))
            self.stream_states = dict(stream_state.get("stream_states") or {})
            self.exhausted = {
                k: bool((stream_state.get("exhausted") or {}).get(k, False)) for k in self.sources
            }
        else:
            self.stream_seed = int(20261126 + start_step) if start_step > 0 else int(seed)
            self.stream_states = {}
            self.exhausted = {k: False for k in self.sources}

        self._datasets: Dict[str, Any] = {}
        self._streams: Dict[str, Iterator[Any]] = {}
        self._init_streams()

    def _load_source_dataset(self, src: str):
        from datasets import load_dataset

        cfg = self.sources_config[src]
        kw: Dict[str, Any] = {"split": cfg["split"], "streaming": True}
        if "name" in cfg:
            kw["name"] = cfg["name"]
        return load_dataset(cfg["hf_name"], **kw)

    def _prepare_single_stream(self, src: str, saved_sd: Any):
        ds = self._load_source_dataset(src)
        src_idx = self.sources.index(src)
        shuffle_seed = int(self.stream_seed + src_idx * 10007)
        ds = ds.shuffle(seed=shuffle_seed, buffer_size=500)
        if saved_sd and hasattr(ds, "load_state_dict"):
            ds.load_state_dict(saved_sd)
        return ds, iter(ds)

    def _init_single_stream(self, src: str) -> None:
        if self.exhausted.get(src, False):
            self._datasets.pop(src, None)
            self._streams.pop(src, None)
            return
        saved_sd = self.stream_states.get(src)
        ds, it = self._prepare_single_stream(src, saved_sd)
        self._datasets[src] = ds
        self._streams[src] = it

    def _init_streams(self) -> None:
        active_sources = []
        for src in self.sources:
            if self.exhausted.get(src, False):
                print(f"[Data] Stream {src} completed 1 full pass; keeping retired (0 repeats).")
            else:
                active_sources.append(src)
        if not active_sources:
            return

        import datasets  # noqa: F401 — pre-import before spawning worker threads

        t0 = time.time()

        def _worker_init(src: str) -> None:
            with self.state_lock:
                if self.exhausted.get(src, False):
                    return
                saved_sd = self.stream_states.get(src)
            for attempt in range(3):
                try:
                    ds, it = self._prepare_single_stream(src, saved_sd)
                    with self.state_lock:
                        if not self.exhausted.get(src, False):
                            self._datasets[src] = ds
                            self._streams[src] = it
                    return
                except Exception as exc:
                    backoff = min(2 ** attempt, 15)
                    print(
                        f"[Data Warning] Stream {src} init failed ({exc}), "
                        f"retrying in {backoff}s ({attempt + 1}/3)..."
                    )
                    time.sleep(backoff)

        with ThreadPoolExecutor(max_workers=len(active_sources)) as pool:
            for fut in [pool.submit(_worker_init, src) for src in active_sources]:
                fut.result()
        print(
            f"[Data] Initialized {len(self._streams)}/{len(active_sources)} stream(s) "
            f"in {time.time() - t0:.1f}s.",
            flush=True,
        )

    def _sample_active_source(self) -> str:
        with self.state_lock:
            active = [
                (s, self.source_weights[s]) for s in self.sources if not self.exhausted.get(s, False)
            ]
        if not active:
            raise RuntimeError(
                "[Data] All dataset streams exhausted after 1 unique pass; halting to enforce 0 repeats."
            )
        srcs = [s for s, _ in active]
        weights = [w for _, w in active]
        return random.choices(srcs, weights=weights)[0]

    def export_state(self) -> Dict[str, Any]:
        with self.state_lock:
            snap = dict(self.stream_states)
            for src, ds in self._datasets.items():
                if not self.exhausted.get(src, False) and hasattr(ds, "state_dict"):
                    try:
                        snap[src] = ds.state_dict()
                    except Exception:
                        pass
            self.stream_states = snap
            return {
                "stream_seed": int(self.stream_seed),
                "stream_states": snap,
                "exhausted": dict(self.exhausted),
            }

    def _fetch_single_raw(self, src: str) -> str:
        for attempt in range(5):
            sleep_sec = 0.0
            try:
                with self.state_lock:
                    if self.exhausted.get(src, False):
                        return ""
                    if src not in self._streams:
                        self._init_single_stream(src)
                    item = next(self._streams[src])
                    self.docs_consumed[src] += 1
                    return item.get("text") or item.get("content") or ""
            except StopIteration:
                with self.state_lock:
                    self.exhausted[src] = True
                    ds_old = self._datasets.pop(src, None)
                    self._streams.pop(src, None)
                    if ds_old is not None and hasattr(ds_old, "state_dict"):
                        try:
                            self.stream_states[src] = ds_old.state_dict()
                        except Exception:
                            pass
                print(
                    f"[Data] Stream {src} finished 1 unique pass "
                    f"({self.docs_consumed.get(src, 0):,} docs). Retiring."
                )
                return ""
            except Exception as exc:
                sleep_sec = float(min(2 ** attempt, 30))
                print(
                    f"[Data Warning] Stream {src} glitch ({exc}), "
                    f"retrying in {sleep_sec:.0f}s ({attempt + 1}/5)..."
                )
                with self.state_lock:
                    ds_cur = self._datasets.get(src)
                    if ds_cur is not None and hasattr(ds_cur, "state_dict"):
                        try:
                            self.stream_states[src] = ds_cur.state_dict()
                        except Exception:
                            pass
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            try:
                with self.state_lock:
                    if not self.exhausted.get(src, False):
                        self._init_single_stream(src)
            except Exception as init_err:
                print(f"[Data Warning] Stream {src} reconnect failed ({init_err}).")
        return ""

    def next_document_batch(self, batch_docs: int = 32) -> List[List[int]]:
        texts: List[str] = []
        for _ in range(batch_docs):
            src = self._sample_active_source()
            txt = self._fetch_single_raw(src)
            if txt:
                texts.append(txt)
        if not texts:
            return []
        return self.tokenizer(texts, add_special_tokens=False)["input_ids"]


class PackedBatchIterator:
    """Asynchronously packs documents back-to-back with EOS target masking."""

    def __init__(
        self,
        streamer: MultiSourceStreamer,
        seq_len: int,
        batch_size: int,
        grad_accum: int,
        n_devices: int,
        bos_token_id: int = BOS_TOKEN_ID,
        eos_token_id: int = EOS_TOKEN_ID,
    ):
        self.streamer = streamer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.n_devices = n_devices
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.queue: queue.Queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

    def _worker(self) -> None:
        token_buffer: List[int] = []
        while not self.stop_event.is_set():
            step_xs = np.zeros(
                (self.n_devices, self.grad_accum, self.batch_size, self.seq_len), dtype=np.int32
            )
            step_ys = np.zeros(
                (self.n_devices, self.grad_accum, self.batch_size, self.seq_len), dtype=np.int32
            )

            for d in range(self.n_devices):
                for ga in range(self.grad_accum):
                    for b in range(self.batch_size):
                        while len(token_buffer) < self.seq_len + 1:
                            batch_token_lists = self.streamer.next_document_batch(32)
                            if not batch_token_lists:
                                time.sleep(0.05)
                                continue
                            for doc_tokens in batch_token_lists:
                                if doc_tokens:
                                    token_buffer.extend(
                                        [self.bos_token_id] + doc_tokens + [self.eos_token_id]
                                    )

                        seq_tokens = token_buffer[: self.seq_len + 1]
                        token_buffer = token_buffer[self.seq_len :]

                        x = np.array(seq_tokens[:-1], dtype=np.int32)
                        y = np.array(seq_tokens[1:], dtype=np.int32)
                        y[x == self.eos_token_id] = -100

                        step_xs[d, ga, b] = x
                        step_ys[d, ga, b] = y

            out_x = step_xs[0] if self.n_devices == 1 else step_xs
            out_y = step_ys[0] if self.n_devices == 1 else step_ys

            while not self.stop_event.is_set():
                try:
                    self.queue.put((out_x, out_y), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def __iter__(self):
        return self

    def __next__(self):
        return self.queue.get()

    def close(self) -> None:
        self.stop()
