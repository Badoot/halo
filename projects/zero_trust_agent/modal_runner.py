"""Modal serverless GPU runner for Halo Gemma-4 26B-A4B SFT, eval, and Async GRPO.

Prerequisites:
    modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal secret create whitecircle-secret WHITECIRCLE_API_KEY=wc-...

Usage:
    modal run projects/zero_trust_agent/modal_runner.py::run_sft --dataset-repo Badoot/ztd-gemma4-sft
    modal run projects/zero_trust_agent/modal_runner.py::run_eval_endpoint \
        --base-url http://... --model google/gemma-4-26B-A4B-it --dataset Badoot/ztd-gemma4-rl
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal
import yaml

APP_NAME = "halo-zero-trust-gemma4"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)

halo_image = (
    modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/workspace",
        ignore=[".git", ".env", "checkpoints", "__pycache__", "*.pyc"],
    )
)

volume = modal.Volume.from_name("halo-zt-runs", create_if_missing=True, version=2)


def _prepare_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "eval_outputs", "data"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _write_override_yaml(base_config_path: str, updates: dict[str, object]) -> str:
    """Materialize a temporary YAML with non-scalar overrides (e.g. ``dataset``)."""
    cfg = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    cfg.update(updates)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir="/mnt/halo/tmp", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(cfg, tmp, sort_keys=False)
        return tmp.name


@app.function(
    image=halo_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_sft(
    dataset_repo: str = "Badoot/ztd-gemma4-sft",
    output_name: str = "gemma4-26b-a4b-zt-sft-lora",
    hub_model_id: str = "",
    epochs: float = 2.0,
    lr: float = 5e-5,
) -> None:
    """Run Stage 1 LoRA SFT on 1x B200 and persist adapter to the Modal volume (and optionally HF)."""
    _prepare_dirs()
    os.chdir("/workspace")
    out_dir = f"/mnt/halo/checkpoints/{output_name}"
    # HaloArgumentParser refuses --dataset=... on CLI because dataset is str | list[str]; set it in YAML.
    cfg_path = _write_override_yaml(
        "projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_lora.yaml",
        {
            "dataset": dataset_repo,
            "output_dir": out_dir,
            "num_train_epochs": epochs,
            "learning_rate": lr,
        },
    )
    cmd = ["python", "scripts/training/sft.py", cfg_path]
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(
    image=halo_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval_endpoint(
    base_url: str,
    model: str,
    dataset: str = "Badoot/ztd-gemma4-rl",
    num_samples: int = 3,
    split: str = "test",
    output_tag: str = "eval",
) -> None:
    """Run token-free multi-seed evaluation against an OpenAI-compatible vLLM endpoint."""
    _prepare_dirs()
    os.chdir("/workspace")
    ts = int(time.time())
    out_json = f"/mnt/halo/eval_outputs/{output_tag}-{ts}.json"
    traj_dir = f"/mnt/halo/eval_outputs/{output_tag}-{ts}-trajectories"
    Path(traj_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "projects/zero_trust_agent/eval_agent.py",
        "--env_type",
        "zero_trust_tools",
        "--dataset",
        dataset,
        "--split",
        split,
        "--context_fields",
        "episode_spec",
        "category",
        "--group_by",
        "category",
        "--base_url",
        base_url,
        "--model",
        model,
        "--num_examples",
        "0",
        "--num_samples",
        str(num_samples),
        "--max_turns",
        "8",
        "--max_workers",
        "32",
        "--output_path",
        out_json,
        "--trajectory_dir",
        traj_dir,
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
