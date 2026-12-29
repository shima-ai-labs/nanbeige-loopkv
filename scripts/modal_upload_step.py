#!/usr/bin/env python3
"""Pull a checkpoint subfolder from HF straight into a Modal Volume (CPU-only, < $0.01)."""
import os
from pathlib import Path
import modal

VOL_NAME = "nanbeige-weights"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
app = modal.App("nanbeige-weights-sync")

_hf_tok = os.environ.get("HF_TOKEN", "").strip()
_tok_path = Path("/home/alfi/.t3/userdata/secrets/files/010d60b1683244c993d6a9bd8095de02")
if not _hf_tok and _tok_path.exists():
    _hf_tok = _tok_path.read_text().strip()
secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []


@app.function(image=image, volumes={"/weights": vol}, secrets=secrets, timeout=600, cpu=2, memory=4096)
def pull_from_hf(
    repo_id: str = "alfiwillianz/KVLoop",
    subfolder: str = "eval_step1900",
    dst_name: str = "step_0001900",
):
    import shutil, time
    from pathlib import Path
    from huggingface_hub import snapshot_download

    t0 = time.time()
    dst = Path("/weights") / dst_name
    if (dst / "model.safetensors").exists():
        print(f"Already present: {dst} ({(dst / 'model.safetensors').stat().st_size} bytes)")
        return
    tmp = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[f"{subfolder}/*"],
        token=os.environ.get("HF_TOKEN") or None,
    )
    src = Path(tmp) / subfolder
    assert (src / "model.safetensors").exists(), f"missing model.safetensors in {src}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    vol.commit()
    files = sorted((p.name, p.stat().st_size) for p in dst.iterdir())
    print(f"Synced {repo_id}/{subfolder} -> /weights/{dst_name} in {time.time()-t0:.1f}s")
    for name, sz in files:
        print(f"  {name}: {sz:,} bytes")


@app.local_entrypoint()
def main(repo_id: str = "alfiwillianz/KVLoop", subfolder: str = "eval_step1900", dst_name: str = "step_0001900"):
    pull_from_hf.remote(repo_id=repo_id, subfolder=subfolder, dst_name=dst_name)
