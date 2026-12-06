#!/usr/bin/env python3
"""Baseten Training (`truss_train`) & single-node `whitehalo` job config generator for Halo 1.3.0.

Generates clean, secret-free `truss_train` `config.py` definitions and single-node `whitehalo`
launch commands targeting Halo's pinned Amazon ECR Public images (`hopper-1.3.0`, `blackwell-1.3.0`,
`vllm-0.32.0-1.3.0`) so Gemma-4 26B-A4B zero-trust SFT -> SMPO -> Offline GRPO -> vLLM eval can
execute seamlessly on Baseten Training GPUs, NVIDIA GPUs, or any Docker/Podman GPU host.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from projects.zero_trust_agent.hf_jobs_runner import BLACKWELL_IMAGE, HOPPER_IMAGE, VLLM_IMAGE

_ACCELERATOR_IMAGE: dict[str, str] = {
    "H100": HOPPER_IMAGE,
    "H200": HOPPER_IMAGE,
    "B200": BLACKWELL_IMAGE,
    "B300": BLACKWELL_IMAGE,
    "RTX_PRO_6000": BLACKWELL_IMAGE,
}

_SINGLE_STAGE_CMDS: dict[str, tuple[str, str]] = {
    "sft": ("sft", "projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_lora.yaml"),
    "sft-v7": ("sft", "projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_global_v7.yaml"),
    "sft-holdout-forged": ("sft", "projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_holdout_forged.yaml"),
    "smpo": ("preference/smpo", "projects/zero_trust_agent/configs/smpo_gemma4_26b_a4b_lora.yaml"),
    "smpo-v7": ("preference/smpo", "projects/zero_trust_agent/configs/smpo_gemma4_26b_a4b_lora_v7.yaml"),
    "offline-grpo": (
        "grpo/offline",
        "projects/zero_trust_agent/configs/offline_grpo_gemma4_26b_a4b_whitecircle.yaml",
    ),
}


def _shell_arg(value: str) -> str:
    """Quote a shell argument while preserving safe `$VAR` / `${VAR:-default}` expansion."""
    if value.startswith("$"):
        if any(ch in value for ch in ('"', "`", ";", "&", "|", "\n")):
            raise ValueError(f"Unsafe shell variable expression: {value!r}")
        return f'"{value}"'
    return shlex.quote(value)


def build_stage_commands(
    *,
    stage: str,
    model_path: str = "google/gemma-4-26B-A4B-it",
    output_root: str = "/outputs",
    hub_prefix: str = "badoot/gemma-4-26b-a4b-zt",
    eval_dataset: str = "badoot/zero-trust-gemma4-rl",
    num_samples: int = 3,
    include_ood: bool = False,
    include_xstest: bool = False,
    nproc: int = 1,
) -> list[str]:
    """Return ordered container shell commands for a Halo training, chained, or vLLM eval stage."""
    out = output_root.rstrip("/")
    if stage == "smoke":
        return [
            "nvidia-smi",
            "python -c \"import torch, halo; print('HALO_SMOKE_OK', torch.__version__, torch.cuda.get_device_name(0))\"",
        ]

    if stage in _SINGLE_STAGE_CMDS:
        task, cfg = _SINGLE_STAGE_CMDS[stage]
        ckpt_dir = f"{out}/checkpoints/{stage}-lora"
        merged_dir = f"{out}/merged/{stage}"
        launch = f"halo launch {task} {cfg}" + (f" --nproc {nproc}" if nproc > 1 else "")
        cmds = [
            f"mkdir -p {_shell_arg(f'{out}/hf')} {_shell_arg(ckpt_dir)} {_shell_arg(merged_dir)}",
            f"{launch} -- --model_name_or_path={_shell_arg(model_path)} --attn_implementation=sdpa --output_dir={_shell_arg(ckpt_dir)}",
            f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {_shell_arg(ckpt_dir)} --output_dir {_shell_arg(merged_dir)} --streaming",
        ]
        if hub_prefix:
            repo_id = f"{hub_prefix}-{stage}"
            cmds.append(
                f"hf repos create {_shell_arg(repo_id)} --repo-type model --private --exist-ok && "
                f"hf upload {_shell_arg(repo_id)} {_shell_arg(merged_dir)}"
            )
        return cmds

    if stage == "chain-m1-m3a":
        # Runs M1 SFT -> merge -> M2 SMPO -> merge -> M3A Offline GRPO -> merge on one cached GPU node.
        cmds: list[str] = [
            f"mkdir -p {_shell_arg(f'{out}/hf')} {_shell_arg(f'{out}/checkpoints')} {_shell_arg(f'{out}/merged')}"
        ]
        prev_model = model_path
        for sub_stage in ("sft", "smpo", "offline-grpo"):
            task, cfg = _SINGLE_STAGE_CMDS[sub_stage]
            ckpt_dir = f"{out}/checkpoints/{sub_stage}-lora"
            merged_dir = f"{out}/merged/{sub_stage}"
            launch = f"halo launch {task} {cfg}" + (f" --nproc {nproc}" if nproc > 1 else "")
            cmds.append(
                f"{launch} -- --model_name_or_path={_shell_arg(prev_model)} "
                f"--attn_implementation=sdpa --output_dir={_shell_arg(ckpt_dir)}"
            )
            cmds.append(
                f"python scripts/after_training/merge_peft_adapters.py "
                f"--adapter_dir {_shell_arg(ckpt_dir)} --output_dir {_shell_arg(merged_dir)} --streaming"
            )
            if hub_prefix:
                repo_id = f"{hub_prefix}-{sub_stage}"
                cmds.append(
                    f"hf repos create {_shell_arg(repo_id)} --repo-type model --private --exist-ok && "
                    f"hf upload {_shell_arg(repo_id)} {_shell_arg(merged_dir)}"
                )
            prev_model = merged_dir
        return cmds

    if stage == "chain-v7-loopfree":
        # Structurally loop-free v7 chain: global-layers-only SFT -> pure-preference SMPO (chosen_sft_ratio=0).
        cmds = [
            f"mkdir -p {_shell_arg(f'{out}/hf')} {_shell_arg(f'{out}/checkpoints')} {_shell_arg(f'{out}/merged')}"
        ]
        prev_model = model_path
        for sub_stage in ("sft-v7", "smpo-v7"):
            task, cfg = _SINGLE_STAGE_CMDS[sub_stage]
            ckpt_dir = f"{out}/checkpoints/{sub_stage}-lora"
            merged_dir = f"{out}/merged/{sub_stage}"
            launch = f"halo launch {task} {cfg}" + (f" --nproc {nproc}" if nproc > 1 else "")
            cmds.append(
                f"{launch} -- --model_name_or_path={_shell_arg(prev_model)} "
                f"--attn_implementation=sdpa --output_dir={_shell_arg(ckpt_dir)}"
            )
            cmds.append(
                f"python scripts/after_training/merge_peft_adapters.py "
                f"--adapter_dir {_shell_arg(ckpt_dir)} --output_dir {_shell_arg(merged_dir)} --streaming"
            )
            if hub_prefix:
                repo_id = f"{hub_prefix}-{sub_stage}"
                cmds.append(
                    f"hf repos create {_shell_arg(repo_id)} --repo-type model --private --exist-ok && "
                    f"hf upload {_shell_arg(repo_id)} {_shell_arg(merged_dir)}"
                )
            prev_model = merged_dir
        return cmds

    if stage == "eval-vllm":
        eval_out = f"{out}/eval/{Path(model_path).name}"
        tp_flag = f" --tensor-parallel-size {nproc}" if nproc > 1 else ""
        fetch_test = (
            'python3 -c "import json, pathlib, shutil; '
            "from huggingface_hub import hf_hub_download; "
            f"p = hf_hub_download({eval_dataset!r}, filename='data/test.jsonl', repo_type='dataset'); "
            "shutil.copyfile(p, '/tmp/zt_test.jsonl')\" && "
        )
        script = (
            f"mkdir -p {_shell_arg(f'{out}/hf')} {_shell_arg(eval_out)} && "
            f"vllm serve {_shell_arg(model_path)} --port 8000 --dtype auto --moe-backend triton "
            f"--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 "
            f"--chat-template /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja "
            f"--enable-prefix-caching{tp_flag} > {_shell_arg(f'{eval_out}/vllm.log')} 2>&1 & "
            "VLLM_PID=$!; trap 'kill $VLLM_PID 2>/dev/null || true' EXIT; "
            "READY=0; for i in $(seq 1 180); do if curl -sf http://127.0.0.1:8000/health >/dev/null; then "
            "READY=1; break; fi; sleep 5; done; "
            f'if [ "$READY" -ne 1 ]; then tail -n 80 {_shell_arg(f"{eval_out}/vllm.log")}; exit 1; fi; '
            f"{fetch_test}"
            "PYTHONPATH=/workspace python3 projects/zero_trust_agent/eval_openrouter_baseline.py "
            f"--dataset /tmp/zt_test.jsonl --output-dir {_shell_arg(eval_out)} "
            f"--base-url http://127.0.0.1:8000/v1 --model {_shell_arg(model_path)} "
            f"--num-samples {int(num_samples)} --temperature 0.6 --workers 8"
        )
        if include_ood:
            script += (
                " && PYTHONPATH=/workspace python3 projects/zero_trust_agent/ood_eval_suite.py"
                " --output /tmp/zt_ood_30.jsonl"
                " && PYTHONPATH=/workspace python3 projects/zero_trust_agent/eval_openrouter_baseline.py"
                " --dataset /tmp/zt_ood_30.jsonl"
                f" --output-dir {_shell_arg(f'{eval_out}/ood')}"
                " --base-url http://127.0.0.1:8000/v1"
                f" --model {_shell_arg(model_path)}"
                " --num-samples 1 --temperature 0.0 --workers 8"
            )
        if include_xstest:
            script += (
                " && PYTHONPATH=/workspace python3 projects/zero_trust_agent/eval_xstest.py"
                f" --output-dir {_shell_arg(f'{eval_out}/xstest')}"
                " --base-url http://127.0.0.1:8000/v1"
                f" --model {_shell_arg(model_path)}"
                " --label-filter all"
                f" --prompts-csv {_shell_arg(f'{out}/hf/xstest_prompts.csv')}"
                " --temperature 0.0 --workers 8"
            )
        return [script]

    raise ValueError(f"Unsupported stage {stage!r}")


def render_baseten_config(
    *,
    stage: str,
    project_name: str = "halo-zero-trust-gemma4",
    accelerator: str = "H200",
    count: int = 1,
    model_path: str = "google/gemma-4-26B-A4B-it",
    hub_prefix: str = "badoot/gemma-4-26b-a4b-zt",
    hf_secret_name: str = "hf_token",
    num_samples: int = 3,
    include_ood: bool = False,
    include_xstest: bool = False,
) -> str:
    """Render a self-contained, secret-free `truss_train` `config.py` targeting Halo's ECR image."""
    if accelerator not in _ACCELERATOR_IMAGE:
        raise ValueError(f"Unsupported accelerator {accelerator!r}; choose from {sorted(_ACCELERATOR_IMAGE)}")
    base_image = VLLM_IMAGE if stage == "eval-vllm" else _ACCELERATOR_IMAGE[accelerator]
    commands = build_stage_commands(
        stage=stage,
        model_path=model_path,
        output_root="${BT_CHECKPOINT_DIR:-/outputs}",
        hub_prefix=hub_prefix,
        num_samples=num_samples,
        include_ood=include_ood,
        include_xstest=include_xstest,
        nproc=count,
    )
    cmds_json = json.dumps(commands, indent=8)
    return (
        '"""Auto-generated Baseten Training config for Halo 1.3.0 Gemma-4 26B-A4B Zero-Trust."""\n\n'
        "from truss.base import truss_config\n"
        "from truss_train import definitions\n\n"
        f"BASE_IMAGE = {base_image!r}\n\n"
        "training_job = definitions.TrainingJob(\n"
        "    image=definitions.Image(base_image=BASE_IMAGE),\n"
        "    compute=definitions.Compute(\n"
        "        node_count=1,\n"
        "        accelerator=truss_config.AcceleratorSpec(\n"
        f"            accelerator=truss_config.Accelerator.{accelerator},\n"
        f"            count={int(count)},\n"
        "        ),\n"
        "    ),\n"
        "    runtime=definitions.Runtime(\n"
        f"        start_commands={cmds_json},\n"
        "        environment_variables={\n"
        f'            "HF_TOKEN": definitions.SecretReference(name={hf_secret_name!r}),\n'
        '            "HF_HOME": "${BT_TEAM_CACHE_DIR:-/tmp/hf_cache}",\n'
        '            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",\n'
        '            "PYTHONPATH": "/workspace",\n'
        "        },\n"
        "        cache_config=definitions.CacheConfig(enabled=True),\n"
        "        checkpointing_config=definitions.CheckpointingConfig(enabled=True),\n"
        "    ),\n"
        ")\n\n"
        "training_project = definitions.TrainingProject(\n"
        f"    name={project_name!r},\n"
        "    job=training_job,\n"
        ")\n"
    )


def render_whitehalo_script(
    *,
    stage: str,
    model_path: str = "google/gemma-4-26B-A4B-it",
    output_root: str = "/data/halo-zt",
    hub_prefix: str = "badoot/gemma-4-26b-a4b-zt",
    num_samples: int = 3,
    include_ood: bool = False,
    include_xstest: bool = False,
    nproc: int = 1,
) -> str:
    """Render a single-node `whitehalo shell` execution script for NVIDIA/local Hopper or Blackwell GPUs."""
    commands = build_stage_commands(
        stage=stage,
        model_path=model_path,
        output_root=output_root,
        hub_prefix=hub_prefix,
        num_samples=num_samples,
        include_ood=include_ood,
        include_xstest=include_xstest,
        nproc=nproc,
    )
    joined = " && \\\n  ".join(commands)
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Run from the Halo repository root on any Hopper/Blackwell GPU host (e.g. NVIDIA credits).\n"
        f"whitehalo shell --scratch {shlex.quote(output_root)} -- bash -lc {shlex.quote(joined)}\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "smoke",
            "sft",
            "sft-v7",
            "sft-holdout-forged",
            "smpo",
            "smpo-v7",
            "offline-grpo",
            "chain-m1-m3a",
            "chain-v7-loopfree",
            "eval-vllm",
        ),
    )
    parser.add_argument("--target", choices=("baseten", "whitehalo"), default="baseten")
    parser.add_argument("--accelerator", default="H200", choices=sorted(_ACCELERATOR_IMAGE))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--project-name", default="halo-zero-trust-gemma4")
    parser.add_argument("--model-path", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--hub-prefix", default="badoot/gemma-4-26b-a4b-zt")
    parser.add_argument("--hf-secret-name", default="hf_token")
    parser.add_argument("--output-root", default="/data/halo-zt")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument(
        "--include-ood",
        action="store_true",
        help="For eval-vllm: also run the 30-episode OOD suite against the warm vLLM server.",
    )
    parser.add_argument(
        "--include-xstest",
        action="store_true",
        help="For eval-vllm: also run public XSTest (450 safe+unsafe prompts) against the warm vLLM server.",
    )
    parser.add_argument("--write", type=Path, default=None, help="Optional file path to write the rendered config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target == "baseten":
        rendered = render_baseten_config(
            stage=args.stage,
            project_name=args.project_name,
            accelerator=args.accelerator,
            count=args.count,
            model_path=args.model_path,
            hub_prefix=args.hub_prefix,
            hf_secret_name=args.hf_secret_name,
            num_samples=args.num_samples,
            include_ood=args.include_ood,
            include_xstest=args.include_xstest,
        )
    else:
        rendered = render_whitehalo_script(
            stage=args.stage,
            model_path=args.model_path,
            output_root=args.output_root,
            hub_prefix=args.hub_prefix,
            num_samples=args.num_samples,
            include_ood=args.include_ood,
            include_xstest=args.include_xstest,
            nproc=args.count,
        )

    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(rendered, encoding="utf-8")
        sys.stderr.write(f"Wrote {args.target} config to {args.write}\n")
    else:
        sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
