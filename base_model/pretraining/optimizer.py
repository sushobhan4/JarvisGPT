"""Factored Adafactor optimizer, two-phase cosine LR schedule, and MoE bias balancing."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from base_model.config import (
    ADAFACTOR_WEIGHT_DECAY,
    GRAD_CLIP_NORM,
    ModelConfig,
    PHASE_1_LR_MIN,
    PHASE_1_LR_PEAK,
    PHASE_1_STEPS,
    PHASE_1_WARMUP,
    PHASE_2_LR_MIN,
    PHASE_2_LR_PEAK,
    PHASE_2_STEPS,
    PHASE_2_WARMUP,
    PROD_CONFIG,
)


def get_learning_rate(step: jax.Array, phase: int) -> jax.Array:
    """Two-phase cosine learning rate schedule with linear warmup."""
    if phase == 1:
        warmup = float(PHASE_1_WARMUP)
        peak = PHASE_1_LR_PEAK
        floor = PHASE_1_LR_MIN
        total = float(PHASE_1_STEPS)
        s = jnp.minimum(step.astype(jnp.float32), total)
    else:
        warmup = float(PHASE_2_WARMUP)
        peak = PHASE_2_LR_PEAK
        floor = PHASE_2_LR_MIN
        total = float(PHASE_2_STEPS)
        s = jnp.minimum((step - PHASE_1_STEPS).astype(jnp.float32), total)

    return jnp.where(
        s < warmup,
        peak * (s / jnp.maximum(warmup, 1.0)),
        floor
        + 0.5
        * (peak - floor)
        * (1.0 + jnp.cos(math.pi * (s - warmup) / jnp.maximum(total - warmup, 1.0))),
    )


def init_adafactor_state(params: Dict[str, Any]) -> Dict[str, Any]:
    """Initializes factored second-moment state (`v_row`/`v_col` for large matrices)."""

    def init_leaf(p: jax.Array):
        if p.ndim >= 2 and min(p.shape[-2:]) >= 128:
            return {
                "v_row": jnp.zeros(p.shape[:-1], dtype=jnp.float32),
                "v_col": jnp.zeros(p.shape[:-2] + p.shape[-1:], dtype=jnp.float32),
            }
        return {"v": jnp.zeros_like(p, dtype=jnp.float32)}

    return jax.tree_util.tree_map(init_leaf, params)


def update_moe_routing_bias(
    routing_bias: jax.Array,
    route_counts: jax.Array,
    cfg: ModelConfig = PROD_CONFIG,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Auxiliary-loss-free dynamic MoE load-balancing update."""
    num_exp = cfg.moe_num_experts
    total = jnp.sum(route_counts, axis=-1, keepdims=True)
    freq = route_counts / jnp.maximum(total, 1.0)
    target = 1.0 / float(num_exp)
    bias_delta = cfg.moe_balance_update_rate * (target - freq)
    new_bias = jnp.clip(
        routing_bias + bias_delta, -cfg.moe_balance_bias_clip, cfg.moe_balance_bias_clip
    )

    p_safe = jnp.maximum(freq, 1e-12)
    load_entropy = -jnp.sum(p_safe * jnp.log(p_safe), axis=-1) / math.log(num_exp)
    dead_experts = jnp.sum((route_counts == 0).astype(jnp.float32), axis=-1)

    return new_bias, {
        "moe/routing_entropy": jnp.mean(load_entropy),
        "moe/dead_experts": jnp.sum(dead_experts),
    }


def adafactor_step(
    params: Dict[str, Any],
    opt_state: Dict[str, Any],
    grads: Dict[str, Any],
    step_val: jax.Array,
    phase: int,
    inv_ga: float,
    grad_clip_norm: float = GRAD_CLIP_NORM,
    weight_decay: float = ADAFACTOR_WEIGHT_DECAY,
) -> Tuple[Dict[str, Any], Dict[str, Any], jax.Array, jax.Array, jax.Array]:
    """Applies global grad clipping and one Factored Adafactor parameter update."""
    sq_norm = sum(
        jnp.sum((g.astype(jnp.float32) * inv_ga) ** 2) for g in jax.tree_util.tree_leaves(grads)
    )
    grad_norm = jnp.sqrt(sq_norm + 1e-12)
    clip_coef = jnp.minimum(1.0, grad_clip_norm / (grad_norm + 1e-6))
    eff_scale = inv_ga * clip_coef

    lr = get_learning_rate(step_val, phase=phase)
    beta2 = jnp.clip(1.0 - jnp.power(step_val.astype(jnp.float32) + 1.0, -0.8), 0.5, 0.999)

    def _update_leaf(path, p, g, state):
        g_f32 = g.astype(jnp.float32) * eff_scale
        g_sq = (g_f32 ** 2) + 1e-30
        key_str = str(path[-1]) if path else ""
        is_norm_or_gate = ("norm" in key_str) or ("gate" in key_str and p.ndim == 0) or (p.ndim < 2)

        if "v_row" in state:
            r = jnp.mean(g_sq, axis=-1)
            c = jnp.mean(g_sq, axis=-2)
            v_row = beta2 * state["v_row"] + (1.0 - beta2) * r
            v_col = beta2 * state["v_col"] + (1.0 - beta2) * c
            v_hat = (v_row[..., :, None] * v_col[..., None, :]) / jnp.maximum(
                jnp.mean(v_row, axis=-1, keepdims=True)[..., None], 1e-30
            )
            new_state = {"v_row": v_row, "v_col": v_col}
        else:
            v = beta2 * state["v"] + (1.0 - beta2) * g_sq
            v_hat = v
            new_state = {"v": v}

        u = g_f32 * jax.lax.rsqrt(jnp.maximum(v_hat, 1e-30))
        rms_u = jnp.sqrt(jnp.mean(u ** 2) + 1e-12)
        u = u / jnp.maximum(1.0, rms_u)

        wd = 0.0 if is_norm_or_gate else weight_decay
        p_new = p.astype(jnp.float32) - lr * (u + wd * p.astype(jnp.float32))
        return p_new.astype(p.dtype), new_state

    path_leaves_p, treedef = jax.tree_util.tree_flatten_with_path(params)
    leaves_g = jax.tree_util.tree_leaves(grads)
    leaves_s, _ = jax.tree_util.tree_flatten(
        opt_state,
        is_leaf=lambda x: isinstance(x, dict) and ("v_row" in x or "v" in x),
    )

    updated = [
        _update_leaf(path, p, g, s) for (path, p), g, s in zip(path_leaves_p, leaves_g, leaves_s)
    ]
    new_params = jax.tree_util.tree_unflatten(treedef, [u[0] for u in updated])
    new_opt_state = jax.tree_util.tree_unflatten(treedef, [u[1] for u in updated])
    return new_params, new_opt_state, grad_norm, lr, beta2
