"""Two-phase 100B-token TPU/CPU pretraining script for JarvisGPT-1.5B (v3).

Run as a module from the repo root:
    python -m base_model.pretraining.train
    python -m base_model.pretraining.train --cpu-test --max-steps 2

All credentials and tracking settings are read strictly from environment variables:
    HF_TOKEN              Hugging Face token (optional, for gated tokenizers/datasets)
    WANDB_API_KEY         Weights & Biases API key (optional)
    WANDB_ENTITY          W&B entity/username (optional)
    WANDB_PROJECT         W&B project name (default: JarvisGPT_1.5B)
    WANDB_RUN_ID          Stable W&B run ID for resume (optional)
    CHECKPOINT_DIR        Local checkpoint directory (optional)
    DISCORD_WEBHOOK       Optional webhook URL for phase/handoff alerts
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

# Ensure repo root is importable when executed directly as a script
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

PROCESS_START_TIME = time.time()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain JarvisGPT-1.5B (v3) in JAX.")
    parser.add_argument("--cpu-test", action="store_true", help="Run scaled-down 2-virtual-CPU smoke test.")
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("MAX_STEPS", "0")))
    parser.add_argument("--max-hours", type=float, default=None, help="Optional session wall-clock cap (max 9.0h).")
    parser.add_argument("--exit-buffer-minutes", type=float, default=None, help="Minutes reserved for checkpoint upload.")
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--min-resume-step", type=int, default=int(os.getenv("JARVIS_MIN_RESUME_STEP", "0")))
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


# Configure JAX/XLA environment BEFORE importing jax
_EARLY_ARGS = _parse_args()
IS_CPU_TEST = _EARLY_ARGS.cpu_test or os.getenv("JARVIS_DEVICE", "").upper() == "CPU"
if IS_CPU_TEST:
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
else:
    os.environ.setdefault("PJRT_DEVICE", "TPU")

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH_XLA", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

_TMP_BASE = "/kaggle/tmp" if os.path.exists("/kaggle") else os.path.join(_REPO_ROOT, ".tmp")
os.environ.setdefault("WANDB_DIR", os.path.join(_TMP_BASE, "wandb"))
os.environ.setdefault("WANDB_CACHE_DIR", os.path.join(_TMP_BASE, "wandb_cache"))
os.environ.setdefault("WANDB_DATA_DIR", os.path.join(_TMP_BASE, "wandb_data"))
for _d in (os.environ["WANDB_DIR"], os.environ["WANDB_CACHE_DIR"], os.environ["WANDB_DATA_DIR"]):
    os.makedirs(_d, exist_ok=True)

import jax
import jax.numpy as jnp
import numpy as np

try:
    import wandb
except ImportError:
    wandb = None

from base_model.checkpoint import (
    download_latest_checkpoint_from_wandb,
    load_local_checkpoint,
    save_checkpoint,
)
from base_model.config import (
    COMPUTE_DTYPE,
    DATA_SOURCES,
    ModelConfig,
    PHASE_1_EXACT_WORKING_TOKENS,
    PHASE_1_SEQ_LEN,
    PHASE_1_STEPS,
    PHASE_2_EXACT_WORKING_TOKENS,
    PHASE_2_SEQ_LEN,
    TOKENS_PER_STEP,
    TOKENIZER_NAME,
    TOTAL_STEPS,
    get_env_config,
    get_model_config,
)
from base_model.model import count_parameters, forward_and_loss, init_model_params
from base_model.pretraining.data import MultiSourceStreamer, PackedBatchIterator
from base_model.pretraining.optimizer import (
    adafactor_step,
    init_adafactor_state,
    update_moe_routing_bias,
)
from base_model.pretraining.xla_cache import (
    build_xla_cache_alias,
    restore_xla_cache_from_wandb,
    snapshot_cache_dir,
    upload_xla_cache_to_wandb,
)
from base_model.tokenizer import load_llama2_tokenizer


# Persistent XLA compilation cache
_JAX_CACHE_DIR = os.getenv(
    "JARVIS_JAX_CACHE_DIR",
    "/kaggle/tmp/jax_cache" if os.path.exists("/kaggle") else os.path.join(_REPO_ROOT, ".jax_cache"),
)
try:
    os.makedirs(_JAX_CACHE_DIR, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", _JAX_CACHE_DIR)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
except Exception:
    pass


# =============================================================================
# DEVICE MESH & SHARDING HELPERS
# =============================================================================

_DEVICE_MESH_CACHE: Dict[Tuple[Any, ...], Any] = {}


def get_device_mesh(devices):
    from jax.sharding import Mesh

    dev_key = tuple(devices)
    if dev_key not in _DEVICE_MESH_CACHE:
        _DEVICE_MESH_CACHE[dev_key] = Mesh(np.array(devices), ("data",))
    return _DEVICE_MESH_CACHE[dev_key]


def device_put_replicated(tree, devices):
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = get_device_mesh(devices)
    sharding = NamedSharding(mesh, P())

    def _rep(leaf):
        arr = np.asarray(jax.device_get(leaf))
        shards = [jax.device_put(arr, d) for d in devices]
        return jax.make_array_from_single_device_arrays(arr.shape, sharding, shards)

    return jax.tree_util.tree_map(_rep, tree)


def device_put_batch(arr_np: np.ndarray, devices) -> jax.Array:
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = get_device_mesh(devices)
    spec = P("data", *((None,) * (arr_np.ndim - 1)))
    sharding = NamedSharding(mesh, spec)
    shards = [
        jax.device_put(np.ascontiguousarray(arr_np[i : i + 1]), d) for i, d in enumerate(devices)
    ]
    return jax.make_array_from_single_device_arrays(arr_np.shape, sharding, shards)


def alloc_accumulators(params, aux_state, devices, multi_device: bool):
    if not multi_device:
        return (
            jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=COMPUTE_DTYPE), params),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.zeros_like(aux_state["routing_bias"], dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )

    from jax.sharding import NamedSharding, PartitionSpec as P

    n_devices = len(devices)
    mesh = get_device_mesh(devices)
    data_sharding = NamedSharding(mesh, P("data"))

    def _zero_leaf(p):
        shards = []
        for d in devices:
            with jax.default_device(d):
                shards.append(jnp.zeros((1,) + p.shape, dtype=COMPUTE_DTYPE))
        return jax.make_array_from_single_device_arrays((n_devices,) + p.shape, data_sharding, shards)

    bias_shape = aux_state["routing_bias"].shape
    return (
        jax.tree_util.tree_map(_zero_leaf, params),
        jax.make_array_from_single_device_arrays(
            (n_devices,),
            data_sharding,
            [jax.device_put(np.zeros((1,), dtype=np.float32), d) for d in devices],
        ),
        jax.make_array_from_single_device_arrays(
            (n_devices,) + bias_shape,
            data_sharding,
            [jax.device_put(np.zeros((1,) + bias_shape, dtype=np.float32), d) for d in devices],
        ),
        jax.make_array_from_single_device_arrays(
            (n_devices,),
            data_sharding,
            [jax.device_put(np.zeros((1,), dtype=np.float32), d) for d in devices],
        ),
    )


def _wrap_shard_map(fn, mesh, in_specs, out_specs):
    if hasattr(jax, "shard_map"):
        return jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    from jax.experimental.shard_map import shard_map as exp_shard_map

    return exp_shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False)


def send_alert(message: str, webhook_url: str) -> None:
    print(f"[ALERT] {message}")
    if not webhook_url:
        return
    try:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps({"content": message}).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "JarvisGPT-1.5B-Trainer"},
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception as exc:
        print(f"[Alert Warning] Webhook notification failed: {exc}")


# =============================================================================
# SPLIT COMPILED STEP FUNCTIONS (MICROBATCH ACCUM + COLLECTIVE SYNC/UPDATE)
# =============================================================================

def build_split_train_fns(
    exact_working_tokens: int,
    grad_accum: int,
    phase: int,
    cfg: ModelConfig,
    multi_device: bool = False,
    devices: Optional[List[Any]] = None,
):
    inv_ga = 1.0 / float(grad_accum)

    def _local_microbatch_accum(
        params, aux_state, accum_grads, accum_loss, accum_counts, accum_valid, x_mb, y_mb
    ):
        if multi_device:
            x_mb = x_mb[0]
            y_mb = y_mb[0]
            accum_grads = jax.tree_util.tree_map(lambda g: g[0], accum_grads)
            accum_loss = accum_loss[0]
            accum_counts = accum_counts[0]
            accum_valid = accum_valid[0]

        def loss_fn(p, xb, yb):
            return forward_and_loss(
                p,
                aux_state["routing_bias"],
                xb,
                yb,
                exact_working_tokens=exact_working_tokens,
                cfg=cfg,
            )

        (loss, (r_counts, valid)), grads = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)(
            params, x_mb, y_mb
        )

        new_accum_grads = jax.tree_util.tree_map(
            lambda ag, g: ag + g.astype(COMPUTE_DTYPE), accum_grads, grads
        )
        new_accum_loss = accum_loss + loss.astype(jnp.float32)
        new_accum_counts = accum_counts + r_counts
        new_accum_valid = accum_valid + valid

        if multi_device:
            new_accum_grads = jax.tree_util.tree_map(lambda g: g[None, ...], new_accum_grads)
            new_accum_loss = new_accum_loss[None]
            new_accum_counts = new_accum_counts[None, ...]
            new_accum_valid = new_accum_valid[None]

        return new_accum_grads, new_accum_loss, new_accum_counts, new_accum_valid

    def _local_sync_and_update(
        params, opt_state, aux_state, step_arr, accum_grads, accum_loss, accum_counts, accum_valid
    ):
        if multi_device:
            accum_grads = jax.tree_util.tree_map(lambda g: g[0], accum_grads)
            accum_loss = accum_loss[0]
            accum_counts = accum_counts[0]
            accum_valid = accum_valid[0]

        if multi_device:
            grads = jax.lax.pmean(accum_grads, axis_name="data")
            loss_mean = jax.lax.pmean(accum_loss, axis_name="data") * inv_ga
            total_counts = jax.lax.psum(accum_counts, axis_name="data")
            total_valid = jax.lax.psum(accum_valid, axis_name="data")
        else:
            grads = accum_grads
            loss_mean = accum_loss * inv_ga
            total_counts = accum_counts
            total_valid = accum_valid

        new_params, new_opt_state, grad_norm, lr, beta2 = adafactor_step(
            params, opt_state, grads, step_arr[0], phase=phase, inv_ga=inv_ga
        )
        new_bias, moe_stats = update_moe_routing_bias(
            aux_state["routing_bias"], total_counts, cfg=cfg
        )
        new_aux_state = {"routing_bias": new_bias}

        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, accum_grads)
        zero_loss = jnp.array(0.0, dtype=jnp.float32)
        zero_counts = jnp.zeros_like(accum_counts)
        zero_valid = jnp.array(0.0, dtype=jnp.float32)
        if multi_device:
            zero_grads = jax.tree_util.tree_map(lambda g: g[None, ...], zero_grads)
            zero_loss = zero_loss[None]
            zero_counts = zero_counts[None, ...]
            zero_valid = zero_valid[None]

        metrics = {
            "loss": loss_mean,
            "grad_norm": grad_norm,
            "learning_rate": lr,
            "beta2": beta2,
            "valid_tokens": total_valid,
            **moe_stats,
        }
        return (
            new_params,
            new_opt_state,
            new_aux_state,
            step_arr + 1,
            zero_grads,
            zero_loss,
            zero_counts,
            zero_valid,
            metrics,
        )

    if multi_device:
        from jax.sharding import PartitionSpec as P

        mesh = get_device_mesh(devices)
        rep, data, mb = P(), P("data"), P("data", None, None)
        sm_accum = _wrap_shard_map(
            _local_microbatch_accum,
            mesh,
            in_specs=(rep, rep, data, data, data, data, mb, mb),
            out_specs=(data, data, data, data),
        )
        sm_sync = _wrap_shard_map(
            _local_sync_and_update,
            mesh,
            in_specs=(rep, rep, rep, rep, data, data, data, data),
            out_specs=(rep, rep, rep, rep, data, data, data, data, rep),
        )
        return (
            jax.jit(sm_accum, donate_argnums=(2, 3, 4, 5)),
            jax.jit(sm_sync, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7)),
        )

    return (
        jax.jit(_local_microbatch_accum, donate_argnums=(2, 3, 4, 5)),
        jax.jit(_local_sync_and_update, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7)),
    )


def _aot_compile(fn_label: str, fn, args, phase_num: int):
    print(f"[Phase {phase_num}] Lowering {fn_label} to StableHLO...", flush=True)
    t_l0 = time.time()
    lowered = fn.lower(*args)
    dt_l = time.time() - t_l0
    print(f"[Phase {phase_num}] {fn_label} lowered in {dt_l:.1f}s. Compiling XLA...", flush=True)

    t_c0 = time.time()
    done = threading.Event()

    def _heartbeat():
        while not done.wait(30.0):
            print(
                f"[Phase {phase_num}] Still compiling {fn_label}... ({time.time() - t_c0:.0f}s)",
                flush=True,
            )

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()
    try:
        compiled = lowered.compile()
    finally:
        done.set()
        hb.join(timeout=1.0)
    del lowered
    gc.collect()
    print(
        f"[Phase {phase_num}] {fn_label} compiled in {time.time() - t_c0:.1f}s "
        f"(total AOT {dt_l + (time.time() - t_c0):.1f}s).",
        flush=True,
    )
    return compiled


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def main() -> None:
    args = _EARLY_ARGS
    cfg = get_model_config(cpu_test=IS_CPU_TEST)
    env = get_env_config(cpu_test=IS_CPU_TEST)

    print("=" * 80)
    print("  JarvisGPT-1.5B (v3) — Two-Phase 100B Pretraining")
    print("=" * 80)

    devices = jax.devices()
    n_devices = len(devices)
    multi_device = n_devices > 1
    dev_type = "CPU (Virtual Multi-Core)" if IS_CPU_TEST else "TPU"
    print(f"[Hardware] Detected {n_devices} {dev_type} device(s): {devices}")

    # Session wall-clock budget
    raw_max_h = args.max_hours if args.max_hours is not None else float(os.getenv("JARVIS_MAX_HOURS", "9.0"))
    session_max_hours = max(0.01, min(9.0, float(raw_max_h)))
    exit_buf_min = (
        args.exit_buffer_minutes
        if args.exit_buffer_minutes is not None
        else min(max(4.0, session_max_hours * 3.0), 12.0, session_max_hours * 12.0)
    )
    safe_deadline_ts = max(
        PROCESS_START_TIME,
        PROCESS_START_TIME + session_max_hours * 3600.0 - int(round(exit_buf_min * 60)),
    )

    wandb_enabled = (not args.no_wandb) and (wandb is not None) and bool(env["wandb_api_key"])
    if wandb_enabled:
        try:
            wandb.login(key=env["wandb_api_key"])
        except Exception as exc:
            print(f"[W&B Warning] Login failed: {exc}")
            wandb_enabled = False

    checkpoint_dir = env["checkpoint_dir"]
    local_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.pkl")

    # Overlap fast Rust tokenizer load with optional W&B checkpoint download
    need_ckpt_download = (
        not IS_CPU_TEST and not os.path.exists(local_ckpt_path) and wandb_enabled
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        tok_future = pool.submit(load_llama2_tokenizer, TOKENIZER_NAME)
        if need_ckpt_download:
            download_latest_checkpoint_from_wandb(
                checkpoint_dir,
                env["wandb_entity"],
                env["wandb_project"],
                env["wandb_artifact_name"],
            )
        tokenizer = tok_future.result()

    ckpt = None if IS_CPU_TEST else load_local_checkpoint(local_ckpt_path, args.min_resume_step)

    # Restore XLA cache before allocating JAX arrays
    boot_step = ckpt.get("step", 0) if ckpt is not None else 0
    boot_phase = 1 if boot_step < PHASE_1_STEPS else 2
    boot_seq_len = 128 if IS_CPU_TEST else (PHASE_1_SEQ_LEN if boot_phase == 1 else PHASE_2_SEQ_LEN)
    restored_aliases = set()
    if not IS_CPU_TEST and wandb_enabled:
        boot_alias = build_xla_cache_alias(n_devices, boot_seq_len, boot_phase)
        restore_xla_cache_from_wandb(
            _JAX_CACHE_DIR,
            boot_alias,
            env["wandb_entity"],
            env["wandb_project"],
            env["wandb_xla_cache_artifact"],
            _TMP_BASE,
            refresh=env["refresh_xla_cache"],
        )
        restored_aliases.add(boot_alias)

    step = 0
    total_tokens = 0
    phase = 1
    loss_ema = 0.0
    docs_consumed = {k: 0 for k in DATA_SOURCES}
    stream_state = None

    if ckpt is not None:
        step = int(ckpt["step"])
        phase = int(ckpt["phase"])
        total_tokens = int(ckpt["total_tokens"])
        loss_ema = float(ckpt["loss_ema"])
        docs_consumed = ckpt["docs_consumed"]
        stream_state = ckpt.get("stream_state")
        params = ckpt["params"]
        opt_state = ckpt["opt_state"]
        aux_state = ckpt["aux_state"]
        del ckpt
        if "routing_bias" in aux_state and aux_state["routing_bias"].ndim == 2:
            aux_state["routing_bias"] = aux_state["routing_bias"].reshape(
                cfg.n_blocks, cfg.layers_per_block, cfg.moe_num_experts
            )
        print(f"[Resume] Resuming at Step {step:,} (Phase {phase}, {total_tokens / 1e9:.2f}B tokens)")
    else:
        print("[Init] Initializing weights from scratch...")
        rng = jax.random.PRNGKey(42)
        cpu_devs = []
        try:
            cpu_devs = jax.local_devices(backend="cpu")
        except Exception:
            pass
        if cpu_devs:
            with jax.default_device(cpu_devs[0]):
                params, aux_state = init_model_params(rng, cfg=cfg)
                opt_state = init_adafactor_state(params)
        else:
            params, aux_state = init_model_params(rng, cfg=cfg)
            opt_state = init_adafactor_state(params)
        total_p, active_p = count_parameters(params, cfg=cfg)
        print(f"[Init] Total Parameters:  {total_p:,} ({total_p / 1e9:.4f}B)")
        print(f"[Init] Active Parameters: {active_p:,} ({active_p / 1e9:.4f}B per token)")

    if multi_device:
        params = device_put_replicated(jax.device_get(params), devices)
        opt_state = device_put_replicated(jax.device_get(opt_state), devices)
        aux_state = device_put_replicated(jax.device_get(aux_state), devices)
        gc.collect()
        p1_mb, p2_mb = 1, 1
        p1_grad_accum = max(1, 64 // n_devices)
        p2_grad_accum = max(1, 32 // n_devices)
    else:
        p1_mb, p1_grad_accum = 2, 32
        p2_mb, p2_grad_accum = 1, 32

    test_max_steps = args.max_steps
    log_every = args.log_every
    if IS_CPU_TEST:
        p1_mb = p1_grad_accum = p2_mb = p2_grad_accum = 1
        test_max_steps = 2 if args.max_steps <= 0 else args.max_steps
        log_every = 1
        print(f"[Test Mode] CPU test geometry: MB=1, GA=1, T=128 across {n_devices} devices (max_steps={test_max_steps})")

    stop_event = threading.Event()

    def _sig_handler(sig, _frame):
        if stop_event.is_set():
            sys.exit(1)
        stop_event.set()
        print(f"\n[Interrupt] Caught signal {sig}; finishing current step before saving...")

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    accum_grads, accum_loss, accum_counts, accum_valid = alloc_accumulators(
        params, aux_state, devices, multi_device
    )

    batch_iter = None
    streamer = None
    try:
        while step < TOTAL_STEPS:
            curr_phase = 1 if step < PHASE_1_STEPS else 2
            if curr_phase != phase:
                phase = curr_phase
                save_checkpoint(
                    params, opt_state, aux_state, step, total_tokens, loss_ema,
                    phase, docs_consumed, checkpoint_dir, env["wandb_artifact_name"],
                    stream_state=stream_state,
                )
                send_alert(
                    f"JarvisGPT-1.5B entering Phase {phase} at Step {step:,} ({total_tokens / 1e9:.2f}B tokens).",
                    env["discord_webhook"],
                )

            seq_len = 128 if IS_CPU_TEST else (PHASE_1_SEQ_LEN if phase == 1 else PHASE_2_SEQ_LEN)
            exact_working = (
                128
                if IS_CPU_TEST
                else (PHASE_1_EXACT_WORKING_TOKENS if phase == 1 else PHASE_2_EXACT_WORKING_TOKENS)
            )
            grad_accum = p1_grad_accum if phase == 1 else p2_grad_accum
            mb = p1_mb if phase == 1 else p2_mb

            cache_alias = build_xla_cache_alias(n_devices, seq_len, phase)
            if not IS_CPU_TEST and wandb_enabled and cache_alias not in restored_aliases:
                restore_xla_cache_from_wandb(
                    _JAX_CACHE_DIR,
                    cache_alias,
                    env["wandb_entity"],
                    env["wandb_project"],
                    env["wandb_xla_cache_artifact"],
                    _TMP_BASE,
                    refresh=env["refresh_xla_cache"],
                )
                restored_aliases.add(cache_alias)

            pre_snap = snapshot_cache_dir(_JAX_CACHE_DIR)
            microbatch_accum_fn, sync_and_update_fn = build_split_train_fns(
                exact_working, grad_accum, phase=phase, cfg=cfg, multi_device=multi_device, devices=devices
            )

            step_arr = jnp.array([step], dtype=jnp.int32)
            if multi_device:
                step_arr = device_put_replicated(step_arr, devices)

            dummy_shape = (n_devices, mb, seq_len) if multi_device else (mb, seq_len)
            dummy_x_np = np.zeros(dummy_shape, dtype=np.int32)
            dummy_y_np = np.zeros(dummy_shape, dtype=np.int32)
            dummy_x = device_put_batch(dummy_x_np, devices) if multi_device else dummy_x_np
            dummy_y = device_put_batch(dummy_y_np, devices) if multi_device else dummy_y_np

            microbatch_accum_fn = _aot_compile(
                "microbatch_accum_fn",
                microbatch_accum_fn,
                (params, aux_state, accum_grads, accum_loss, accum_counts, accum_valid, dummy_x, dummy_y),
                phase,
            )
            del dummy_x_np, dummy_y_np, dummy_x, dummy_y
            gc.collect()

            sync_and_update_fn = _aot_compile(
                "sync_and_update_fn",
                sync_and_update_fn,
                (params, opt_state, aux_state, step_arr, accum_grads, accum_loss, accum_counts, accum_valid),
                phase,
            )

            post_snap = snapshot_cache_dir(_JAX_CACHE_DIR)
            cache_updated = (post_snap != pre_snap) and bool(post_snap)

            # Initialize W&B after compilation so slow XLA builds cannot expire heartbeat
            if wandb_enabled and wandb.run is None:
                init_kw: Dict[str, Any] = {
                    "project": env["wandb_project"],
                    "name": f"JarvisGPT_1.5B_CPU_Test" if IS_CPU_TEST else env["wandb_run_name"],
                    "resume": False if IS_CPU_TEST else "allow",
                }
                if env["wandb_entity"]:
                    init_kw["entity"] = env["wandb_entity"]
                if not IS_CPU_TEST and env["wandb_run_id"]:
                    init_kw["id"] = env["wandb_run_id"]
                wandb.init(**init_kw)

            if cache_updated and not IS_CPU_TEST and wandb_enabled and wandb.run is not None:
                upload_xla_cache_to_wandb(
                    _JAX_CACHE_DIR,
                    cache_alias,
                    n_devices,
                    seq_len,
                    phase,
                    env["wandb_xla_cache_artifact"],
                    _TMP_BASE,
                )

            if IS_CPU_TEST:
                streamer = None
                batch_iter = None
            else:
                streamer = MultiSourceStreamer(
                    tokenizer,
                    sources_config=DATA_SOURCES,
                    docs_consumed=docs_consumed,
                    start_step=step,
                    stream_state=stream_state,
                )
                batch_iter = PackedBatchIterator(
                    streamer, seq_len, mb, grad_accum, n_devices,
                    bos_token_id=cfg.bos_token_id, eos_token_id=cfg.eos_token_id,
                )

            target_phase_steps = PHASE_1_STEPS if phase == 1 else TOTAL_STEPS
            t_interval = time.time()
            tokens_interval = 0
            session_steps = 0

            while step < target_phase_steps:
                if IS_CPU_TEST:
                    rng_step = np.random.RandomState(42 + step)
                    cpu_shape = (n_devices, grad_accum, mb, seq_len) if multi_device else (grad_accum, mb, seq_len)
                    xs = rng_step.randint(0, cfg.vocab_size, cpu_shape, dtype=np.int32)
                    ys = np.roll(xs, -1, axis=-1)
                else:
                    xs, ys = next(batch_iter)

                for ga in range(grad_accum):
                    x_mb = device_put_batch(xs[:, ga], devices) if multi_device else xs[ga]
                    y_mb = device_put_batch(ys[:, ga], devices) if multi_device else ys[ga]
                    accum_grads, accum_loss, accum_counts, accum_valid = microbatch_accum_fn(
                        params, aux_state, accum_grads, accum_loss, accum_counts, accum_valid, x_mb, y_mb
                    )

                (
                    params, opt_state, aux_state, step_arr,
                    accum_grads, accum_loss, accum_counts, accum_valid, metrics,
                ) = sync_and_update_fn(
                    params, opt_state, aux_state, step_arr,
                    accum_grads, accum_loss, accum_counts, accum_valid,
                )

                step += 1
                session_steps += 1
                step_tokens = (n_devices * mb * seq_len * grad_accum) if IS_CPU_TEST else TOKENS_PER_STEP
                total_tokens += step_tokens
                tokens_interval += step_tokens

                if step % log_every == 0 or session_steps == 1:
                    m = {k: float(v) for k, v in metrics.items()}
                    loss = m["loss"]
                    loss_ema = 0.95 * loss_ema + 0.05 * loss if loss_ema > 0 else loss
                    ppl = math.exp(min(loss, 20.0))
                    now = time.time()
                    tok_per_sec = tokens_interval / max(now - t_interval, 1e-4)
                    tokens_interval = 0
                    t_interval = now

                    print(
                        f"Step {step:6d}/{TOTAL_STEPS:6d} | P{phase} | "
                        f"Loss: {loss:.4f} (EMA: {loss_ema:.4f}) | PPL: {ppl:6.2f} | "
                        f"Grad: {m['grad_norm']:5.2f} | Entropy: {m['moe/routing_entropy']:.3f} | "
                        f"LR: {m['learning_rate']:.2e} | {tok_per_sec / 1e3:5.1f}k tok/s | "
                        f"Tokens: {total_tokens / 1e9:.3f}B",
                        flush=True,
                    )
                    if wandb is not None and wandb.run is not None:
                        wandb.log(
                            {
                                "train/loss": loss,
                                "train/loss_ema": loss_ema,
                                "train/perplexity": ppl,
                                "train/learning_rate": m["learning_rate"],
                                "train/grad_norm": m["grad_norm"],
                                "train/throughput_tok_s": tok_per_sec,
                                "train/total_tokens": total_tokens,
                                "train/phase": phase,
                                "moe/routing_entropy": m["moe/routing_entropy"],
                                "moe/dead_experts": m["moe/dead_experts"],
                            },
                            step=step,
                        )

                should_stop_on_time = (not IS_CPU_TEST) and (time.time() >= safe_deadline_ts)
                should_stop_test = test_max_steps > 0 and step >= test_max_steps

                if args.save_every > 0 and step % args.save_every == 0 and not (should_stop_on_time or should_stop_test):
                    stream_state = streamer.export_state() if streamer is not None else stream_state
                    save_checkpoint(
                        params, opt_state, aux_state, step, total_tokens, loss_ema,
                        phase, docs_consumed, checkpoint_dir, env["wandb_artifact_name"],
                        stream_state=stream_state,
                    )

                if stop_event.is_set() or should_stop_on_time or should_stop_test:
                    if batch_iter is not None:
                        batch_iter.stop()
                    if not IS_CPU_TEST:
                        stream_state = streamer.export_state() if streamer is not None else stream_state
                        save_checkpoint(
                            params, opt_state, aux_state, step, total_tokens, loss_ema,
                            phase, docs_consumed, checkpoint_dir, env["wandb_artifact_name"],
                            wait_for_upload=True, stream_state=stream_state,
                        )
                    if wandb is not None and wandb.run is not None:
                        wandb.finish()
                    if should_stop_on_time:
                        send_alert(
                            f"JarvisGPT-1.5B session limit reached at Step {step:,} ({total_tokens / 1e9:.2f}B tokens). Checkpoint saved.",
                            env["discord_webhook"],
                        )
                    return

            if streamer is not None:
                stream_state = streamer.export_state()
            if batch_iter is not None:
                batch_iter.stop()

        print(f"\nPretraining complete! {total_tokens:,} tokens across {step:,} steps.")
        if not IS_CPU_TEST:
            save_checkpoint(
                params, opt_state, aux_state, step, total_tokens, loss_ema,
                phase, docs_consumed, checkpoint_dir, env["wandb_artifact_name"],
                wait_for_upload=True, stream_state=stream_state,
            )
        if wandb is not None and wandb.run is not None:
            wandb.finish()
    finally:
        if batch_iter is not None:
            batch_iter.stop()
            batch_iter.thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
