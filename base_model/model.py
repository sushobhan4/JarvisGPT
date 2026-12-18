"""Pure JAX JarvisGPT-1.5B (v3) Option A Hybrid Architecture.

Components:
- Multi-Head Latent Attention (MLA) with 4:1 GQA and QK-RMSNorm
- Alternating sliding-window (sublayers 0..4) and global causal (sublayer 5)
  attention with strict intra-document isolation (`same_doc_mask`)
- Per-document RoPE (resets at EOS boundaries)
- Historical Latent Attention (HLA): learned importance-weighted 4:1 semantic
  compression of distant same-document history with chunk-center RoPE on
  sublayers 4 and 5 of each macro-block
- Block Attention Residuals (AttnRes): depth-only 1-head attention over the 5
  prior residual streams on sublayer 5 of each macro-block
- Auxiliary-Loss-Free Top-2+1 SwiGLU MoE (8 routed + 1 shared expert per layer)
  with deterministic position-hash bias on macro-block 0 sublayers 0..3
- Scanned 6-layer macro-blocks via `jax.lax.scan` + `jax.checkpoint`
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from base_model.config import COMPUTE_DTYPE, ModelConfig, PROD_CONFIG


# =============================================================================
# PARAMETER INITIALIZATION & COUNTING
# =============================================================================

def _linear_init(key: jax.Array, in_dim: int, out_dim: int, scale: float = 0.02) -> jax.Array:
    return jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * scale


def _batched_linear_init(
    key: jax.Array, num: int, in_dim: int, out_dim: int, scale: float = 0.02
) -> jax.Array:
    return jax.random.normal(key, (num, in_dim, out_dim), dtype=jnp.float32) * scale


def init_model_params(
    rng_key: jax.Array, cfg: ModelConfig = PROD_CONFIG
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Initializes model parameters stacked into `n_blocks` scanned macro-blocks."""
    keys = iter(jax.random.split(rng_key, 500))
    params: Dict[str, Any] = {}

    params["token_emb"] = (
        jax.random.normal(next(keys), (cfg.vocab_size, cfg.d_model), dtype=jnp.float32) * 0.02
    )

    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    hla_head_dim = cfg.hla_head_dim

    macro_blocks: List[List[Dict[str, Any]]] = []
    for _ in range(cfg.n_blocks):
        sub_layers: List[Dict[str, Any]] = []
        for pos_in_block in range(cfg.layers_per_block):
            is_layer_6 = pos_in_block == cfg.layers_per_block - 1
            use_hla = (pos_in_block == cfg.layers_per_block - 2) or is_layer_6
            use_res = is_layer_6

            block: Dict[str, Any] = {
                "norm_sa": jnp.ones((cfg.d_model,), dtype=jnp.float32),
                "norm_moe": jnp.ones((cfg.d_model,), dtype=jnp.float32),
                "self_attn": {
                    "q_proj": _linear_init(next(keys), cfg.d_model, q_dim),
                    "kv_down": _linear_init(next(keys), cfg.d_model, cfg.kv_latent_dim),
                    "k_up": _linear_init(next(keys), cfg.kv_latent_dim, kv_dim),
                    "v_up": _linear_init(next(keys), cfg.kv_latent_dim, kv_dim),
                    "out_proj": _linear_init(next(keys), q_dim, cfg.d_model),
                    "q_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                    "k_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                },
                "moe": {
                    "router_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
                    "router": _linear_init(next(keys), cfg.d_model, cfg.moe_num_experts),
                    "exp_norm": jnp.ones((cfg.moe_num_experts, cfg.d_model), dtype=jnp.float32),
                    "exp_w_gate": _batched_linear_init(
                        next(keys), cfg.moe_num_experts, cfg.d_model, cfg.expert_hidden
                    ),
                    "exp_w_up": _batched_linear_init(
                        next(keys), cfg.moe_num_experts, cfg.d_model, cfg.expert_hidden
                    ),
                    "exp_w_down": _batched_linear_init(
                        next(keys), cfg.moe_num_experts, cfg.expert_hidden, cfg.d_model
                    ),
                    "sh_norm": jnp.ones((cfg.moe_shared_experts, cfg.d_model), dtype=jnp.float32),
                    "sh_w_gate": _batched_linear_init(
                        next(keys), cfg.moe_shared_experts, cfg.d_model, cfg.expert_hidden
                    ),
                    "sh_w_up": _batched_linear_init(
                        next(keys), cfg.moe_shared_experts, cfg.d_model, cfg.expert_hidden
                    ),
                    "sh_w_down": _batched_linear_init(
                        next(keys), cfg.moe_shared_experts, cfg.expert_hidden, cfg.d_model
                    ),
                },
            }

            if use_hla:
                block["norm_hla"] = jnp.ones((cfg.d_model,), dtype=jnp.float32)
                block["historical_attn"] = {
                    "comp_score_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
                    "comp_importance": _linear_init(next(keys), cfg.d_model, 1),
                    "comp_value_proj": _linear_init(next(keys), cfg.d_model, cfg.d_model),
                    "comp_out_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
                    "q_proj": _linear_init(next(keys), cfg.d_model, cfg.d_model),
                    "k_proj": _linear_init(next(keys), cfg.d_model, cfg.d_model),
                    "v_proj": _linear_init(next(keys), cfg.d_model, cfg.d_model),
                    "out_proj": _linear_init(next(keys), cfg.d_model, cfg.d_model),
                    "q_norm": jnp.ones((hla_head_dim,), dtype=jnp.float32),
                    "k_norm": jnp.ones((hla_head_dim,), dtype=jnp.float32),
                    "gate": jnp.array(0.1, dtype=jnp.float32),
                }

            if use_res:
                block["norm_res"] = jnp.ones((cfg.d_model,), dtype=jnp.float32)
                block["residual_attn"] = {
                    "q_proj": _linear_init(next(keys), cfg.d_model, cfg.head_dim),
                    "k_proj": _linear_init(next(keys), cfg.d_model, cfg.head_dim),
                    "v_proj": _linear_init(next(keys), cfg.d_model, cfg.head_dim),
                    "out_proj": _linear_init(next(keys), cfg.head_dim, cfg.d_model),
                    "q_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                    "k_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                    "gate": jnp.array(0.1, dtype=jnp.float32),
                }

            sub_layers.append(block)
        macro_blocks.append(sub_layers)

    params["macro_blocks"] = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves, axis=0), *macro_blocks
    )
    params["norm_f"] = jnp.ones((cfg.d_model,), dtype=jnp.float32)

    aux_state = {
        "routing_bias": jnp.zeros(
            (cfg.n_blocks, cfg.layers_per_block, cfg.moe_num_experts), dtype=jnp.float32
        ),
    }
    return params, aux_state


def count_parameters(params: Dict[str, Any], cfg: ModelConfig = PROD_CONFIG) -> Tuple[int, int]:
    """Returns `(total_params, active_params_per_token)`."""
    total_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params))
    inactive_experts = cfg.moe_num_experts - cfg.moe_top_k
    moe_inactive_per_layer = inactive_experts * (3 * cfg.d_model * cfg.expert_hidden)
    active_params = total_params - (cfg.n_layers * moe_inactive_per_layer)
    return total_params, active_params


# =============================================================================
# DYNAMIC ROPE & ATTENTION MASK TABLES
# =============================================================================

def compute_dynamic_tables(max_seq_len: int, cfg: ModelConfig = PROD_CONFIG) -> Dict[str, jax.Array]:
    """Builds RoPE cos/sin and causal/sliding-window masks natively inside XLA."""
    half = cfg.head_dim // 2
    inv_freq = 1.0 / (10_000.0 ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    pos = jnp.arange(max_seq_len, dtype=jnp.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    c, s = jnp.cos(freqs), jnp.sin(freqs)
    rope_cos = jnp.stack([c, c], axis=-1).reshape(max_seq_len, cfg.head_dim)
    rope_sin = jnp.stack([s, s], axis=-1).reshape(max_seq_len, cfg.head_dim)

    hla_head_dim = cfg.hla_head_dim
    hla_half = hla_head_dim // 2
    hla_inv_freq = 1.0 / (10_000.0 ** (jnp.arange(0, hla_half, dtype=jnp.float32) / float(hla_half)))
    hla_freqs = pos[:, None] * hla_inv_freq[None, :]
    hc, hs = jnp.cos(hla_freqs), jnp.sin(hla_freqs)
    hla_rope_cos = jnp.stack([hc, hc], axis=-1).reshape(max_seq_len, hla_head_dim)
    hla_rope_sin = jnp.stack([hs, hs], axis=-1).reshape(max_seq_len, hla_head_dim)

    idx = jnp.arange(max_seq_len, dtype=jnp.int32)
    causal = idx[None, :] <= idx[:, None]
    strictly_causal = idx[None, :] < idx[:, None]
    local = causal & (idx[None, :] >= (idx[:, None] - cfg.seq_window_size + 1))

    return {
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        "hla_rope_cos": hla_rope_cos,
        "hla_rope_sin": hla_rope_sin,
        "causal_mask": causal,
        "strictly_causal_mask": strictly_causal,
        "window_mask": local,
    }


# =============================================================================
# CORE BUILDING BLOCKS
# =============================================================================

def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    normed = x_f32 * jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def rotate_half(x: jax.Array) -> jax.Array:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return jnp.stack((-x_odd, x_even), axis=-1).reshape(x.shape)


def apply_rope_bthd(
    q: jax.Array,
    k: jax.Array,
    pos_ids_q: jax.Array,
    pos_ids_k: jax.Array,
    rope_cos: jax.Array,
    rope_sin: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    cos_q = rope_cos[pos_ids_q][:, :, None, :].astype(q.dtype)
    sin_q = rope_sin[pos_ids_q][:, :, None, :].astype(q.dtype)
    cos_k = rope_cos[pos_ids_k][:, :, None, :].astype(k.dtype)
    sin_k = rope_sin[pos_ids_k][:, :, None, :].astype(k.dtype)
    return (
        q * cos_q + rotate_half(q) * sin_q,
        k * cos_k + rotate_half(k) * sin_k,
    )


def build_document_metadata(
    input_ids: jax.Array,
    eos_token_id: int,
    strictly_causal_mask: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Computes per-document RoPE positions, doc IDs, and isolation mask in XLA."""
    _, seq_len = input_ids.shape
    is_eos = input_ids == eos_token_id
    is_new_doc = jnp.pad(is_eos[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    doc_ids = jnp.cumsum(is_new_doc.astype(jnp.int32), axis=1)
    same_doc_mask = doc_ids[:, :, None] == doc_ids[:, None, :]
    pos_ids = jnp.sum(
        same_doc_mask & strictly_causal_mask[:seq_len, :seq_len][None, :, :], axis=-1
    ).astype(jnp.int32)
    return pos_ids, doc_ids, same_doc_mask


def mla_self_attention(
    x: jax.Array,
    p: Dict[str, jax.Array],
    pos_ids: jax.Array,
    same_doc_mask: jax.Array,
    base_mask: jax.Array,
    rope_cos: jax.Array,
    rope_sin: jax.Array,
    cfg: ModelConfig = PROD_CONFIG,
) -> jax.Array:
    """Multi-Head Latent Attention (MLA) with 4:1 GQA and QK-RMSNorm."""
    bsz, seq_len, d_model = x.shape
    q = rms_norm(
        jnp.matmul(x, p["q_proj"].astype(COMPUTE_DTYPE)).reshape(bsz, seq_len, cfg.n_heads, cfg.head_dim),
        p["q_norm"],
    )
    kv_latent = jnp.matmul(x, p["kv_down"].astype(COMPUTE_DTYPE))
    k = rms_norm(
        jnp.matmul(kv_latent, p["k_up"].astype(COMPUTE_DTYPE)).reshape(
            bsz, seq_len, cfg.n_kv_heads, cfg.head_dim
        ),
        p["k_norm"],
    )
    v = jnp.matmul(kv_latent, p["v_up"].astype(COMPUTE_DTYPE)).reshape(
        bsz, seq_len, cfg.n_kv_heads, cfg.head_dim
    )

    q_rot, k_rot = apply_rope_bthd(q, k, pos_ids, pos_ids, rope_cos, rope_sin)
    full_mask = base_mask[:seq_len, :seq_len][None, None, :, :] & same_doc_mask[:, None, :, :]
    out = jax.nn.dot_product_attention(q_rot, k_rot, v, mask=full_mask, is_causal=False)
    return jnp.matmul(out.reshape(bsz, seq_len, d_model), p["out_proj"].astype(COMPUTE_DTYPE))


def historical_latent_attention(
    x: jax.Array,
    doc_ids: jax.Array,
    pos_ids: jax.Array,
    p: Dict[str, jax.Array],
    hla_rope_cos: jax.Array,
    hla_rope_sin: jax.Array,
    exact_working_tokens: int,
    cfg: ModelConfig = PROD_CONFIG,
) -> jax.Array:
    """Historical Latent Attention (HLA) with 4:1 semantic compression & chunk-center RoPE."""
    bsz, seq_len, d_model = x.shape
    ratio = cfg.latent_compression_ratio
    max_hist_len = seq_len - exact_working_tokens
    num_groups = max_hist_len // ratio
    if num_groups <= 0:
        return jnp.zeros_like(x)

    hist_len = num_groups * ratio
    grouped = x[:, :hist_len, :].reshape(bsz, num_groups, ratio, d_model)

    # Learned importance-weighted 4:1 compressor
    comp_norm = rms_norm(grouped, p["comp_score_norm"])
    imp_scores = jnp.matmul(comp_norm, p["comp_importance"].astype(COMPUTE_DTYPE)).squeeze(-1)
    imp_weights = jax.nn.softmax(imp_scores.astype(jnp.float32), axis=-1).astype(COMPUTE_DTYPE)
    comp_vals = jnp.matmul(grouped, p["comp_value_proj"].astype(COMPUTE_DTYPE))
    latents = rms_norm(jnp.sum(imp_weights[..., None] * comp_vals, axis=2), p["comp_out_norm"])

    # Pure intra-document causality masking
    latent_end_pos = jnp.arange(num_groups, dtype=jnp.int32) * ratio + (ratio - 1)
    query_pos = jnp.arange(seq_len, dtype=jnp.int32)
    time_ok = latent_end_pos[None, :] <= (query_pos[:, None] - exact_working_tokens)

    group_docs = doc_ids[:, :hist_len].reshape(bsz, num_groups, ratio)
    group_pure = group_docs[:, :, 0] == group_docs[:, :, -1]
    latent_doc = group_docs[:, :, 0]
    doc_ok = (doc_ids[:, :, None] == latent_doc[:, None, :]) & group_pure[:, None, :]

    mask = time_ok[None, :, :] & doc_ok
    has_valid = jnp.any(mask, axis=-1)
    first_col = mask[:, :, :1] | (~has_valid)[:, :, None]
    safe_mask = jnp.concatenate([first_col, mask[:, :, 1:]], axis=-1) if num_groups > 1 else first_col

    # Chunk-center RoPE on latent keys
    hla_heads = cfg.historical_attn_heads
    hla_head_dim = cfg.hla_head_dim
    latent_chunk_center = jnp.arange(num_groups, dtype=jnp.int32) * ratio + 2
    latent_pos_ids = pos_ids[:, latent_chunk_center]

    q = rms_norm(
        jnp.matmul(x, p["q_proj"].astype(COMPUTE_DTYPE)).reshape(bsz, seq_len, hla_heads, hla_head_dim),
        p["q_norm"],
    )
    k = rms_norm(
        jnp.matmul(latents, p["k_proj"].astype(COMPUTE_DTYPE)).reshape(
            bsz, num_groups, hla_heads, hla_head_dim
        ),
        p["k_norm"],
    )
    v = jnp.matmul(latents, p["v_proj"].astype(COMPUTE_DTYPE)).reshape(
        bsz, num_groups, hla_heads, hla_head_dim
    )
    q_rot, k_rot = apply_rope_bthd(q, k, pos_ids, latent_pos_ids, hla_rope_cos, hla_rope_sin)

    out = jax.nn.dot_product_attention(q_rot, k_rot, v, mask=safe_mask[:, None, :, :], is_causal=False)
    out = jnp.matmul(out.reshape(bsz, seq_len, d_model), p["out_proj"].astype(COMPUTE_DTYPE))
    out = out * has_valid[:, :, None].astype(COMPUTE_DTYPE)
    return p["gate"].astype(COMPUTE_DTYPE) * out


def residual_stream_attention(
    x: jax.Array,
    residuals: jax.Array,
    p: Dict[str, jax.Array],
    cfg: ModelConfig = PROD_CONFIG,
) -> jax.Array:
    """Block Attention Residuals (AttnRes): depth-only 1-head residual attention."""
    res_bt = jnp.transpose(residuals, (1, 2, 0, 3))  # [B, T, R, D]
    q = rms_norm(jnp.matmul(x, p["q_proj"].astype(COMPUTE_DTYPE)), p["q_norm"])[:, :, None, :]
    k = rms_norm(jnp.matmul(res_bt, p["k_proj"].astype(COMPUTE_DTYPE)), p["k_norm"])
    v = jnp.matmul(res_bt, p["v_proj"].astype(COMPUTE_DTYPE))

    scores = jnp.sum(q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1) * (cfg.head_dim ** -0.5)
    weights = jax.nn.softmax(scores, axis=-1).astype(COMPUTE_DTYPE)
    out = jnp.sum(weights[..., None] * v, axis=2)
    return p["gate"].astype(COMPUTE_DTYPE) * jnp.matmul(out, p["out_proj"].astype(COMPUTE_DTYPE))


def moe_layer(
    x: jax.Array,
    pos_ids: jax.Array,
    p: Dict[str, jax.Array],
    routing_bias: jax.Array,
    sub_idx: Any,
    is_first_block: jax.Array,
    use_hash_routing: bool,
    cfg: ModelConfig = PROD_CONFIG,
) -> Tuple[jax.Array, jax.Array]:
    """Aux-Loss-Free Top-2+1 SwiGLU MoE with capacity-factor batched dispatch."""
    bsz, seq_len, d_model = x.shape
    num_exp = cfg.moe_num_experts
    top_k = cfg.moe_top_k

    r_in = rms_norm(x, p["router_norm"])
    logits = jnp.matmul(r_in, p["router"].astype(COMPUTE_DTYPE)).astype(jnp.float32) + routing_bias

    if use_hash_routing:
        hashed = (pos_ids * 5 + 1 + sub_idx) & (num_exp - 1)
        hash_one_hot = jax.nn.one_hot(hashed, num_exp, dtype=jnp.float32)
        hash_bias = jnp.where(is_first_block, cfg.hash_routing_bias * hash_one_hot, 0.0)
        logits = logits + hash_bias

    top_logits, top_idx = jax.lax.top_k(logits, top_k)
    top_weights = jax.nn.softmax(top_logits, axis=-1).astype(COMPUTE_DTYPE)

    one_hot_top = jax.nn.one_hot(top_idx, num_exp, dtype=jnp.float32)
    route_counts = jax.lax.stop_gradient(jnp.sum(one_hot_top, axis=(0, 1, 2)))

    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + 1e-6)
    x_unit = (x_f32 * inv_rms).astype(COMPUTE_DTYPE)

    exp_norm = p["exp_norm"].astype(COMPUTE_DTYPE)
    exp_w_gate = p["exp_w_gate"].astype(COMPUTE_DTYPE)
    exp_w_up = p["exp_w_up"].astype(COMPUTE_DTYPE)
    exp_w_down = p["exp_w_down"].astype(COMPUTE_DTYPE)

    n_tok = bsz * seq_len
    n_routes = n_tok * top_k
    x_unit_flat = x_unit.reshape(n_tok, d_model)
    flat_experts = top_idx.reshape(-1)
    token_ids = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), top_k)

    sort_order = jnp.argsort(flat_experts)
    sorted_experts = flat_experts[sort_order]
    sorted_tokens = token_ids[sort_order]
    sorted_weights = top_weights.reshape(-1)[sort_order]

    raw_cap = int(math.ceil((n_routes * 1.25) / num_exp))
    capacity = ((raw_cap + 127) // 128) * 128 if raw_cap >= 128 else max(raw_cap, 1)

    counts = jnp.bincount(sorted_experts, length=num_exp).astype(jnp.int32)
    starts = jnp.cumsum(counts) - counts
    pos_in_expert = jnp.arange(n_routes, dtype=jnp.int32) - starts[sorted_experts]

    valid = pos_in_expert < capacity
    safe_pos = jnp.where(valid, pos_in_expert, capacity)

    sorted_x_in = jnp.where(
        valid[:, None], x_unit_flat[sorted_tokens], jnp.array(0.0, dtype=COMPUTE_DTYPE)
    )
    buf_x = jnp.zeros((num_exp, capacity + 1, d_model), dtype=COMPUTE_DTYPE)
    buf_x = buf_x.at[sorted_experts, safe_pos].add(sorted_x_in)
    x_cap = buf_x[:, :capacity, :]

    x_normed = x_cap * exp_norm[:, None, :]
    gate = jax.nn.silu(jnp.einsum("ecd,edh->ech", x_normed, exp_w_gate))
    up = jnp.einsum("ecd,edh->ech", x_normed, exp_w_up)
    out_cap = jnp.einsum("ech,ehd->ecd", gate * up, exp_w_down)

    out_padded = jnp.pad(out_cap, ((0, 0), (0, 1), (0, 0)))
    out_sorted = out_padded[sorted_experts, safe_pos]
    out_sorted = out_sorted * (sorted_weights * valid.astype(COMPUTE_DTYPE))[:, None]
    routed_out = jnp.zeros((n_tok, d_model), dtype=COMPUTE_DTYPE).at[sorted_tokens].add(out_sorted)
    routed_out = routed_out.reshape(bsz, seq_len, d_model)

    # Dedicated shared expert
    sh_norm = p["sh_norm"].astype(COMPUTE_DTYPE)
    sh_w_gate = p["sh_w_gate"].astype(COMPUTE_DTYPE)
    sh_w_up = p["sh_w_up"].astype(COMPUTE_DTYPE)
    sh_w_down = p["sh_w_down"].astype(COMPUTE_DTYPE)

    sh_normed = x_unit * sh_norm[0, None, None, :]
    sh_gate = jax.nn.silu(jnp.matmul(sh_normed, sh_w_gate[0]))
    sh_up = jnp.matmul(sh_normed, sh_w_up[0])
    shared_out = jnp.matmul(sh_gate * sh_up, sh_w_down[0])

    return routed_out + shared_out, route_counts


# =============================================================================
# FULL FORWARD PASS & CROSS-ENTROPY LOSS
# =============================================================================

def _run_backbone(
    params: Dict[str, Any],
    routing_bias: jax.Array,
    input_ids: jax.Array,
    exact_working_tokens: int,
    cfg: ModelConfig = PROD_CONFIG,
) -> Tuple[jax.Array, jax.Array]:
    _, seq_len = input_ids.shape
    tables = compute_dynamic_tables(seq_len, cfg=cfg)
    pos_ids, doc_ids, same_doc_mask = build_document_metadata(
        input_ids, cfg.eos_token_id, tables["strictly_causal_mask"]
    )

    def _embed_fn(emb_w, ids):
        return emb_w.astype(COMPUTE_DTYPE)[ids]

    x = jax.checkpoint(_embed_fn)(params["token_emb"], input_ids)

    def run_sublayer(
        lp, bias_i, x_in, res_stack, sub_idx, is_first_block,
        is_layer_6, has_hla, has_res, use_hash_routing,
    ):
        base_mask = tables["causal_mask"] if is_layer_6 else tables["window_mask"]
        h = x_in + mla_self_attention(
            rms_norm(x_in, lp["norm_sa"]),
            lp["self_attn"],
            pos_ids,
            same_doc_mask,
            base_mask,
            tables["rope_cos"],
            tables["rope_sin"],
            cfg=cfg,
        )
        if has_hla:
            h = h + historical_latent_attention(
                rms_norm(h, lp["norm_hla"]),
                doc_ids,
                pos_ids,
                lp["historical_attn"],
                tables["hla_rope_cos"],
                tables["hla_rope_sin"],
                exact_working_tokens=exact_working_tokens,
                cfg=cfg,
            )
        if has_res and res_stack is not None:
            h = h + residual_stream_attention(
                rms_norm(h, lp["norm_res"]),
                res_stack,
                lp["residual_attn"],
                cfg=cfg,
            )
        moe_out, r_counts = moe_layer(
            rms_norm(h, lp["norm_moe"]),
            pos_ids,
            lp["moe"],
            bias_i,
            sub_idx=sub_idx,
            is_first_block=is_first_block,
            use_hash_routing=use_hash_routing,
            cfg=cfg,
        )
        return h + moe_out, r_counts

    def _run_early(lp, lb, carry_x, s_idx, is_fb):
        return run_sublayer(lp, lb, carry_x, None, s_idx, is_fb, False, False, False, True)

    def _run_sub4(lp, lb, carry_x, is_fb):
        return run_sublayer(lp, lb, carry_x, None, jnp.int32(4), is_fb, False, True, False, False)

    def _run_sub5(lp, lb, carry_x, res_st, is_fb):
        return run_sublayer(lp, lb, carry_x, res_st, jnp.int32(5), is_fb, True, True, True, False)

    def macro_block_step(x_in, block_data):
        mb_params, mb_bias, block_idx = block_data
        is_first_block = block_idx == 0

        early_params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mb_params[:4])
        early_bias = mb_bias[:4]
        early_indices = jnp.arange(4, dtype=jnp.int32)

        def early_layer_step(carry_x, layer_data):
            lp, lb, s_idx = layer_data
            x_next, r_c = jax.checkpoint(_run_early)(lp, lb, carry_x, s_idx, is_first_block)
            return x_next, (x_next, r_c)

        x3, (early_res, early_counts) = jax.lax.scan(
            early_layer_step,
            x_in,
            (early_params, early_bias, early_indices),
            length=4,
        )

        x4, r4 = jax.checkpoint(_run_sub4)(mb_params[4], mb_bias[4], x3, is_first_block)
        res_stack = jnp.concatenate([early_res, x4[None, ...]], axis=0)
        x5, r5 = jax.checkpoint(_run_sub5)(mb_params[5], mb_bias[5], x4, res_stack, is_first_block)

        mb_route_counts = jnp.concatenate([early_counts, r4[None, :], r5[None, :]], axis=0)
        return x5, mb_route_counts

    block_indices = jnp.arange(cfg.n_blocks, dtype=jnp.int32)
    x_final, all_route_counts = jax.lax.scan(
        macro_block_step,
        x,
        (params["macro_blocks"], routing_bias, block_indices),
        length=cfg.n_blocks,
    )
    return x_final, all_route_counts


def forward_model(
    params: Dict[str, Any],
    routing_bias: jax.Array,
    input_ids: jax.Array,
    exact_working_tokens: int,
    cfg: ModelConfig = PROD_CONFIG,
) -> Tuple[jax.Array, jax.Array]:
    x_final, all_route_counts = _run_backbone(
        params, routing_bias, input_ids, exact_working_tokens, cfg=cfg
    )
    x_final = rms_norm(x_final, params["norm_f"])
    logits = jnp.matmul(x_final, params["token_emb"].T.astype(COMPUTE_DTYPE))
    return logits, all_route_counts


def compute_cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> Tuple[jax.Array, jax.Array]:
    valid = targets >= 0
    safe_targets = jnp.where(valid, targets, 0)
    logits_f32 = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(logits_f32, axis=-1)
    target_logits = jnp.take_along_axis(logits_f32, safe_targets[..., None], axis=-1).squeeze(-1)
    loss_per_token = lse - target_logits
    total_loss = jnp.sum(jnp.where(valid, loss_per_token, 0.0))
    n_valid = jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)
    return total_loss / n_valid, n_valid


def forward_and_loss(
    params: Dict[str, Any],
    routing_bias: jax.Array,
    input_ids: jax.Array,
    targets: jax.Array,
    exact_working_tokens: int,
    cfg: ModelConfig = PROD_CONFIG,
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    x_final, all_route_counts = _run_backbone(
        params, routing_bias, input_ids, exact_working_tokens, cfg=cfg
    )

    def _lm_head_loss(x_in, norm_f_w, emb_w, y_targets):
        x_norm = rms_norm(x_in, norm_f_w)
        logits = jnp.matmul(x_norm, emb_w.T.astype(COMPUTE_DTYPE))
        return compute_cross_entropy_loss(logits, y_targets)

    loss, valid = jax.checkpoint(_lm_head_loss)(x_final, params["norm_f"], params["token_emb"], targets)
    return loss, (all_route_counts, valid)
