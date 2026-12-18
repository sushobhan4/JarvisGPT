"""Shared checkpoint persistence, W&B artifact sync, and JAX -> PyTorch export."""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, Optional

import jax
import numpy as np

from base_model.config import ModelConfig, PROD_CONFIG

try:
    import wandb
except ImportError:
    wandb = None


def convert_jax_to_pytorch(
    jax_params: Dict[str, Any],
    routing_bias: np.ndarray,
    cfg: ModelConfig = PROD_CONFIG,
) -> Dict[str, Any]:
    """Converts a JAX parameter tree into a PyTorch `state_dict` for inference/serving."""
    import torch

    sd: Dict[str, torch.Tensor] = {
        "token_emb.weight": torch.from_numpy(np.array(jax_params["token_emb"])).float(),
        "norm_f.weight": torch.from_numpy(np.array(jax_params["norm_f"])).float(),
    }

    r_bias_np = np.array(routing_bias)
    r_bias_flat = (
        r_bias_np.reshape(-1, cfg.moe_num_experts) if r_bias_np.ndim == 3 else r_bias_np
    )

    has_mbs = "macro_blocks" in jax_params
    for i in range(cfg.n_layers):
        p = f"blocks.{i}"
        if has_mbs:
            m = i // cfg.layers_per_block
            pos = i % cfg.layers_per_block
            b = jax.tree_util.tree_map(lambda x: np.array(x)[m], jax_params["macro_blocks"][pos])
        else:
            b = jax_params["blocks"][i]

        sd[f"{p}.norm_sa.weight"] = torch.from_numpy(np.array(b["norm_sa"])).float()
        sd[f"{p}.norm_moe.weight"] = torch.from_numpy(np.array(b["norm_moe"])).float()

        sa = b["self_attn"]
        sd[f"{p}.self_attn.q_proj.weight"] = torch.from_numpy(np.array(sa["q_proj"])).T.float()
        sd[f"{p}.self_attn.kv_down.weight"] = torch.from_numpy(np.array(sa["kv_down"])).T.float()
        sd[f"{p}.self_attn.k_up.weight"] = torch.from_numpy(np.array(sa["k_up"])).T.float()
        sd[f"{p}.self_attn.v_up.weight"] = torch.from_numpy(np.array(sa["v_up"])).T.float()
        sd[f"{p}.self_attn.out_proj.weight"] = torch.from_numpy(np.array(sa["out_proj"])).T.float()
        sd[f"{p}.self_attn.q_norm.weight"] = torch.from_numpy(np.array(sa["q_norm"])).float()
        sd[f"{p}.self_attn.k_norm.weight"] = torch.from_numpy(np.array(sa["k_norm"])).float()

        moe = b["moe"]
        sd[f"{p}.moe.routing_bias"] = torch.from_numpy(np.array(r_bias_flat[i])).float()
        sd[f"{p}.moe.router.weight"] = torch.from_numpy(np.array(moe["router"])).T.float()
        sd[f"{p}.moe.router_norm.weight"] = torch.from_numpy(np.array(moe["router_norm"])).float()

        w_gate = np.array(moe["exp_w_gate"])
        w_up = np.array(moe["exp_w_up"])
        w_down = np.array(moe["exp_w_down"])
        norm = np.array(moe["exp_norm"])
        for e in range(w_gate.shape[0]):
            sd[f"{p}.moe.experts.{e}.w_gate.weight"] = torch.from_numpy(w_gate[e]).T.float()
            sd[f"{p}.moe.experts.{e}.w_up.weight"] = torch.from_numpy(w_up[e]).T.float()
            sd[f"{p}.moe.experts.{e}.w_down.weight"] = torch.from_numpy(w_down[e]).T.float()
            sd[f"{p}.moe.experts.{e}.norm.weight"] = torch.from_numpy(norm[e]).float()

        sh_w_gate = np.array(moe["sh_w_gate"])
        sh_w_up = np.array(moe["sh_w_up"])
        sh_w_down = np.array(moe["sh_w_down"])
        sh_norm = np.array(moe["sh_norm"])
        for s in range(sh_w_gate.shape[0]):
            sd[f"{p}.moe.shared_experts.{s}.w_gate.weight"] = torch.from_numpy(sh_w_gate[s]).T.float()
            sd[f"{p}.moe.shared_experts.{s}.w_up.weight"] = torch.from_numpy(sh_w_up[s]).T.float()
            sd[f"{p}.moe.shared_experts.{s}.w_down.weight"] = torch.from_numpy(sh_w_down[s]).T.float()
            sd[f"{p}.moe.shared_experts.{s}.norm.weight"] = torch.from_numpy(sh_norm[s]).float()

        if "historical_attn" in b:
            ha = b["historical_attn"]
            sd[f"{p}.norm_hla.weight"] = torch.from_numpy(np.array(b["norm_hla"])).float()
            sd[f"{p}.historical_attn.comp_score_norm.weight"] = torch.from_numpy(np.array(ha["comp_score_norm"])).float()
            sd[f"{p}.historical_attn.comp_importance.weight"] = torch.from_numpy(np.array(ha["comp_importance"])).T.float()
            sd[f"{p}.historical_attn.comp_value_proj.weight"] = torch.from_numpy(np.array(ha["comp_value_proj"])).T.float()
            sd[f"{p}.historical_attn.comp_out_norm.weight"] = torch.from_numpy(np.array(ha["comp_out_norm"])).float()
            sd[f"{p}.historical_attn.q_proj.weight"] = torch.from_numpy(np.array(ha["q_proj"])).T.float()
            sd[f"{p}.historical_attn.k_proj.weight"] = torch.from_numpy(np.array(ha["k_proj"])).T.float()
            sd[f"{p}.historical_attn.v_proj.weight"] = torch.from_numpy(np.array(ha["v_proj"])).T.float()
            sd[f"{p}.historical_attn.out_proj.weight"] = torch.from_numpy(np.array(ha["out_proj"])).T.float()
            sd[f"{p}.historical_attn.q_norm.weight"] = torch.from_numpy(np.array(ha["q_norm"])).float()
            sd[f"{p}.historical_attn.k_norm.weight"] = torch.from_numpy(np.array(ha["k_norm"])).float()
            sd[f"{p}.historical_attn.gate"] = torch.from_numpy(np.array(ha["gate"])).float()

        if "residual_attn" in b:
            ra = b["residual_attn"]
            sd[f"{p}.norm_res.weight"] = torch.from_numpy(np.array(b["norm_res"])).float()
            sd[f"{p}.residual_attn.q_proj.weight"] = torch.from_numpy(np.array(ra["q_proj"])).T.float()
            sd[f"{p}.residual_attn.k_proj.weight"] = torch.from_numpy(np.array(ra["k_proj"])).T.float()
            sd[f"{p}.residual_attn.v_proj.weight"] = torch.from_numpy(np.array(ra["v_proj"])).T.float()
            sd[f"{p}.residual_attn.out_proj.weight"] = torch.from_numpy(np.array(ra["out_proj"])).T.float()
            sd[f"{p}.residual_attn.q_norm.weight"] = torch.from_numpy(np.array(ra["q_norm"])).float()
            sd[f"{p}.residual_attn.k_norm.weight"] = torch.from_numpy(np.array(ra["k_norm"])).float()
            sd[f"{p}.residual_attn.gate"] = torch.from_numpy(np.array(ra["gate"])).float()

    return sd


def save_checkpoint(
    params: Dict[str, Any],
    opt_state: Dict[str, Any],
    aux_state: Dict[str, Any],
    step: int,
    total_tokens: int,
    loss_ema: float,
    phase: int,
    docs_consumed: Dict[str, int],
    checkpoint_dir: str,
    wandb_artifact_name: str = "JarvisGPT_1.5B_checkpoint",
    wait_for_upload: bool = False,
    stream_state: Optional[Dict[str, Any]] = None,
) -> str:
    """Atomically saves a JAX `.pkl` checkpoint and optionally uploads it to W&B."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    local_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.pkl")

    def _extract_host(tree):
        return jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), tree)

    payload = {
        "step": int(step),
        "phase": int(phase),
        "total_tokens": int(total_tokens),
        "loss_ema": float(loss_ema),
        "params": _extract_host(params),
        "opt_state": _extract_host(opt_state),
        "aux_state": _extract_host(aux_state),
        "docs_consumed": docs_consumed,
        "stream_state": stream_state,
    }

    tmp_pkl = local_ckpt_path + ".tmp"
    with open(tmp_pkl, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_pkl, local_ckpt_path)
    print(f"\n[Checkpoint] Saved JAX checkpoint: {local_ckpt_path} (Step {step:,})")

    if wandb is not None and wandb.run is not None:
        try:
            art = wandb.Artifact(name=wandb_artifact_name, type="model")
            art.add_file(local_ckpt_path)
            logged_art = wandb.log_artifact(art, aliases=["latest", f"step_{step}"])
            if wait_for_upload:
                print(f"[W&B] Waiting for artifact upload (Step {step:,})...")
                logged_art.wait()
            print(f"[W&B] Checkpoint (Step {step:,}) committed to W&B Artifacts.")
        except Exception as exc:
            print(f"[W&B Warning] Artifact upload failed: {exc}")

    return local_ckpt_path


def download_latest_checkpoint_from_wandb(
    checkpoint_dir: str,
    wandb_entity: str,
    wandb_project: str,
    wandb_artifact_name: str,
) -> bool:
    """Downloads `:latest` checkpoint artifact from W&B into `checkpoint_dir`."""
    if wandb is None:
        return False
    ref = (
        f"{wandb_entity}/{wandb_project}/{wandb_artifact_name}:latest"
        if wandb_entity
        else f"{wandb_project}/{wandb_artifact_name}:latest"
    )
    try:
        print(f"[Resume] Checking W&B for checkpoint {ref}...")
        api = wandb.Api()
        artifact = api.artifact(ref)
        os.makedirs(checkpoint_dir, exist_ok=True)
        artifact.download(root=checkpoint_dir)
        print(f"[Resume] Downloaded latest artifact into {checkpoint_dir}")
        return True
    except Exception as exc:
        print(f"[Resume] No existing W&B artifact found ({exc}). Initializing fresh.")
        return False


def load_local_checkpoint(local_ckpt_path: str, min_resume_step: int = 0) -> Optional[Dict[str, Any]]:
    """Loads a local `.pkl` checkpoint, ignoring stale runs below `min_resume_step`."""
    if not os.path.exists(local_ckpt_path):
        return None
    print(f"[Resume] Loading existing checkpoint from {local_ckpt_path}...")
    with open(local_ckpt_path, "rb") as f:
        ckpt = pickle.load(f)
    if ckpt.get("step", 0) < min_resume_step:
        print(
            f"[Resume] Ignoring checkpoint at Step {ckpt.get('step', 0):,} "
            f"(< min_resume_step={min_resume_step}). Starting fresh."
        )
        return None
    return ckpt
