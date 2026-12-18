"""Optional persistent JAX/XLA compilation cache sync via W&B tarball artifacts."""

from __future__ import annotations

import os
import re
import shutil
import tarfile
import tempfile
import time
from typing import Dict, Tuple

import jax

try:
    import wandb
except ImportError:
    wandb = None


def build_xla_cache_alias(n_devices: int, seq_len: int, phase: int) -> str:
    jax_ver = re.sub(r"[^a-zA-Z0-9._-]", "_", str(getattr(jax, "__version__", "unknown")))
    return f"tpu{int(n_devices)}_jax{jax_ver}_t{int(seq_len)}_p{int(phase)}"


def snapshot_cache_dir(cache_dir: str) -> Dict[str, Tuple[int, int]]:
    snap: Dict[str, Tuple[int, int]] = {}
    if not cache_dir or not os.path.isdir(cache_dir):
        return snap
    for root, _, files in os.walk(cache_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                st = os.stat(fpath)
                rel = os.path.relpath(fpath, cache_dir).replace("\\", "/")
                snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
            except OSError:
                pass
    return snap


def _clear_dir_contents(target_dir: str) -> None:
    if not target_dir or not os.path.isdir(target_dir):
        return
    for entry in os.listdir(target_dir):
        full = os.path.join(target_dir, entry)
        try:
            if os.path.isdir(full) and not os.path.islink(full):
                shutil.rmtree(full)
            else:
                os.remove(full)
        except OSError:
            pass


def _safe_extract_tar_gz(tar_path: str, dest_dir: str) -> int:
    os.makedirs(dest_dir, exist_ok=True)
    dest_real = os.path.realpath(dest_dir)
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.name or member.name == ".":
                continue
            if member.issym() or member.islnk():
                raise ValueError(f"Unsafe link in XLA cache tarball: {member.name}")
            target_real = os.path.realpath(os.path.join(dest_real, member.name))
            if target_real != dest_real and not target_real.startswith(dest_real + os.sep):
                raise ValueError(f"Path traversal in XLA cache tarball: {member.name}")
            if member.isdir():
                os.makedirs(target_real, exist_ok=True)
            elif member.isfile():
                os.makedirs(os.path.dirname(target_real), exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                with src_f, open(target_real, "wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
                extracted += 1
    return extracted


def restore_xla_cache_from_wandb(
    cache_dir: str,
    cache_alias: str,
    wandb_entity: str,
    wandb_project: str,
    artifact_name: str,
    tmp_base: str,
    refresh: bool = False,
) -> bool:
    """Downloads and extracts a cached XLA compilation tarball from W&B if present."""
    if refresh:
        print(f"[XLA Cache] Refresh requested — clearing '{cache_dir}'.")
        _clear_dir_contents(cache_dir)
        return False
    if wandb is None:
        return False

    art_ref = (
        f"{wandb_entity}/{wandb_project}/{artifact_name}:{cache_alias}"
        if wandb_entity
        else f"{wandb_project}/{artifact_name}:{cache_alias}"
    )
    t0 = time.time()
    try:
        api = wandb.Api(timeout=20)
        artifact = api.artifact(art_ref, type="xla-cache")
    except Exception as exc:
        msg = str(exc)
        if "404" in msg or "not found" in msg.lower():
            print(f"[XLA Cache] No cache tarball for '{cache_alias}' — will cold-compile.")
        else:
            print(f"[XLA Cache Warning] Could not query '{art_ref}': {exc}.")
        return False

    try:
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="xla_dl_", dir=tmp_base) as tmp_dl:
            dl_dir = artifact.download(root=tmp_dl)
            tar_path = os.path.join(dl_dir, "xla_cache.tar.gz")
            if not os.path.exists(tar_path):
                matches = [
                    os.path.join(r, fn)
                    for r, _, fns in os.walk(dl_dir)
                    for fn in fns
                    if fn.endswith((".tar.gz", ".tgz"))
                ]
                tar_path = matches[0] if matches else ""
            if not tar_path or not os.path.exists(tar_path):
                return False
            tar_mb = os.path.getsize(tar_path) / (1024 * 1024)
            n_files = _safe_extract_tar_gz(tar_path, cache_dir)
        print(
            f"[XLA Cache] Restored {n_files} file(s) from '{art_ref}' "
            f"({tar_mb:.2f} MB) in {time.time() - t0:.1f}s.",
            flush=True,
        )
        return n_files > 0
    except Exception as exc:
        print(f"[XLA Cache Warning] Failed to restore '{art_ref}': {exc}. Cold-compiling.")
        _clear_dir_contents(cache_dir)
        return False


def upload_xla_cache_to_wandb(
    cache_dir: str,
    cache_alias: str,
    n_devices: int,
    seq_len: int,
    phase: int,
    artifact_name: str,
    tmp_base: str,
) -> bool:
    """Packs the populated JAX compilation cache directory and uploads it to W&B."""
    if wandb is None or wandb.run is None:
        return False
    snap = snapshot_cache_dir(cache_dir)
    if not snap:
        return False

    tar_path = os.path.join(tmp_base, f"xla_cache_upload_{os.getpid()}.tar.gz")
    t0 = time.time()
    try:
        with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
            for rel_path in sorted(snap.keys()):
                abs_path = os.path.join(cache_dir, rel_path.replace("/", os.sep))
                if os.path.isfile(abs_path):
                    tf.add(abs_path, arcname=rel_path)

        tar_mb = os.path.getsize(tar_path) / (1024 * 1024)
        print(
            f"[XLA Cache] Uploading {len(snap)} file(s) ({tar_mb:.2f} MB) as '{cache_alias}'...",
            flush=True,
        )
        art = wandb.Artifact(
            name=artifact_name,
            type="xla-cache",
            metadata={
                "cache_alias": cache_alias,
                "jax_version": str(getattr(jax, "__version__", "unknown")),
                "n_devices": int(n_devices),
                "seq_len": int(seq_len),
                "phase": int(phase),
                "file_count": len(snap),
            },
        )
        art.add_file(tar_path, name="xla_cache.tar.gz")
        logged_art = wandb.log_artifact(art, aliases=["latest", cache_alias])
        logged_art.wait()
        print(
            f"[XLA Cache] Uploaded '{artifact_name}:{cache_alias}' in {time.time() - t0:.1f}s.",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[XLA Cache Warning] Upload failed (training unaffected): {exc}")
        return False
    finally:
        if os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except OSError:
                pass
