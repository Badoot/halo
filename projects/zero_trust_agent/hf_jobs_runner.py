#!/usr/bin/env python3
"""One-command Hugging Face Jobs launcher for Gemma-4 26B-A4B zero-trust training and evaluation.

Wraps `hf jobs run` with Halo's pinned ECR images (`hopper-1.3.0`, `blackwell-1.3.0`,
`vllm-0.32.0-1.3.0`), mounts the persistent HF Storage Bucket at `/outputs`, mounts
`./projects` read-only at `/workspace/projects`, and supports `--dry-run` previews.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

_FLAVOR_META: dict[str, tuple[str, int]] = {
    "h200": (HOPPER_IMAGE, 1),
    "h200x2": (HOPPER_IMAGE, 2),
    "h200x4": (HOPPER_IMAGE, 4),
    "h200x8": (HOPPER_IMAGE, 8),
    "rtx-pro-6000": (BLACKWELL_IMAGE, 1),
    "rtx-pro-6000x2": (BLACKWELL_IMAGE, 2),
    "rtx-pro-6000x4": (BLACKWELL_IMAGE, 4),
    "rtx-pro-6000x8": (BLACKWELL_IMAGE, 8),
    "cpu-basic": (HOPPER_IMAGE, 1),
    "cpu-upgrade": (HOPPER_IMAGE, 1),
}

_STAGE_CONFIGS: dict[str, tuple[str, str]] = {
    "sft": ("sft", "/workspace/projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_lora.yaml"),
    "sft-holdout-forged": (
        "sft",
        "/workspace/projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_holdout_forged.yaml",
    ),
    "smpo": ("preference/smpo", "/workspace/projects/zero_trust_agent/configs/smpo_gemma4_26b_a4b_lora.yaml"),
    "offline-grpo": (
        "grpo/offline",
        "/workspace/projects/zero_trust_agent/configs/offline_grpo_gemma4_26b_a4b_whitecircle.yaml",
    ),
}


def resolve_image_and_nproc(stage: str, flavor: str) -> tuple[str, int]:
    """Return the pinned Halo ECR image and GPU count for a stage + HF Jobs flavor."""
    if flavor not in _FLAVOR_META:
        raise ValueError(f"Unsupported HF Jobs flavor {flavor!r}; choose from {sorted(_FLAVOR_META)}")
    image, nproc = _FLAVOR_META[flavor]
    if stage in ("grpo-vllm", "eval-vllm"):
        return VLLM_IMAGE, nproc
    return image, nproc


def build_hf_jobs_command(
    *,
    stage: str,
    bucket: str,
    flavor: str = "h200",
    timeout: str = "2h",
    job_name: str | None = None,
    model_path: str = "google/gemma-4-26B-A4B-it",
    output_subdir: str | None = None,
    hub_model_id: str | None = None,
    adapter_dir: str | None = None,
    dataset: str = "badoot/zero-trust-gemma4-rl",
    network_group: str = "halo-zt-grpo",
    network_alias: str = "vllm",
    num_samples: int = 3,
    include_ood: bool = False,
    include_xstest: bool = False,
    dry_run: bool = False,
    detach: bool = True,
) -> list[str]:
    """Construct the exact `hf jobs run` argv list for any zero-trust training/eval stage."""
    effective_flavor = "cpu-upgrade" if stage in ("eval-client", "merge") and flavor == "h200" else flavor
    image, nproc = resolve_image_and_nproc(stage, effective_flavor)
    resolved_name = job_name or f"halo-zt-{stage}"

    cmd: list[str] = ["hf", "jobs", "run"]
    if dry_run:
        cmd.append("--dry-run")
    elif detach:
        cmd.append("--detach")

    cmd.extend(
        [
            "--name",
            resolved_name,
            "--flavor",
            effective_flavor,
            "--timeout",
            timeout,
            "--secrets",
            "HF_TOKEN",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "HF_HOME=/outputs/hf",
            "-e",
            "PYTHONPATH=/workspace",
            "-v",
            f"hf://buckets/{bucket}:/outputs",
            "-v",
            "./projects:/workspace/projects:ro",
        ]
    )

    if stage in ("grpo-trainer", "grpo-trainer-wc-final"):
        cmd.extend(["--secrets", "WHITECIRCLE_API_KEY", "--network-group", network_group])
    elif stage == "grpo-trainer-env-only":
        cmd.extend(["--network-group", network_group])
    elif stage in ("grpo-vllm", "eval-vllm"):
        cmd.extend(
            [
                "--network-group",
                network_group,
                "--network-alias",
                network_alias,
                "-e",
                "VLLM_SERVER_DEV_MODE=1",
            ]
        )
    elif stage == "eval-client":
        cmd.extend(["--network-group", network_group])

    cmd.extend([image, "--"])

    if stage in _STAGE_CONFIGS:
        halo_task, config_path = _STAGE_CONFIGS[stage]
        out_dir = f"/outputs/{output_subdir or f'checkpoints/gemma4-26b-a4b-zt-{stage}'}"
        inner = ["halo", "launch", halo_task, config_path]
        if nproc > 1:
            inner.extend(["--nproc", str(nproc)])
        inner.extend(
            [
                "--",
                f"--model_name_or_path={model_path}",
                "--attn_implementation=sdpa",
                f"--output_dir={out_dir}",
            ]
        )
        if hub_model_id:
            inner.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
        cmd.extend(inner)
        return cmd

    if stage in ("grpo-vllm", "eval-vllm"):
        vllm_args = [
            "vllm",
            "serve",
            model_path,
            "--port",
            "8000",
            "--dtype",
            "auto",
            "--moe-backend",
            "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--chat-template",
            "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
            "--enable-prefix-caching",
        ]
        if nproc > 1:
            vllm_args.extend(["--tensor-parallel-size", str(nproc)])
        if stage == "grpo-vllm":
            vllm_args.extend(
                [
                    "--return-tokens-as-token-ids",
                    "--logprobs-mode",
                    "processed_logprobs",
                    "--weight-transfer-config",
                    '{"backend":"nccl"}',
                ]
            )
        cmd.extend(vllm_args)
        return cmd

    if stage in ("grpo-trainer", "grpo-trainer-wc-final", "grpo-trainer-env-only"):
        cfg_map = {
            "grpo-trainer": (
                "/workspace/projects/zero_trust_agent/configs/grpo_gemma4_26b_a4b_whitecircle.yaml",
                "checkpoints/gemma4-26b-a4b-zt-grpo-whitecircle",
            ),
            "grpo-trainer-wc-final": (
                "/workspace/projects/zero_trust_agent/configs/grpo_gemma4_26b_a4b_whitecircle_final.yaml",
                "checkpoints/gemma4-26b-a4b-zt-grpo-whitecircle-final",
            ),
            "grpo-trainer-env-only": (
                "/workspace/projects/zero_trust_agent/configs/grpo_gemma4_26b_a4b_env_only.yaml",
                "checkpoints/gemma4-26b-a4b-zt-grpo-env-only",
            ),
        }
        cfg_file, default_out = cfg_map[stage]
        out_dir = f"/outputs/{output_subdir or default_out}"
        # Patch rollout_server_configs URL dynamically because list-of-dict fields are not CLI-castable.
        bootstrap = (
            "python -c "
            f'"import os, yaml; '
            f"cfg = yaml.safe_load(open({cfg_file!r})); "
            f"cfg['model_name_or_path'] = {model_path!r}; "
            f"cfg['output_dir'] = {out_dir!r}; "
            f"host = os.environ.get('HF_NETWORK_GROUP_PREFIX', '') + {network_alias!r}; "
            "cfg['rollout_server_configs'] = [{'url': f'http://{host}:8000', 'group_port': 51216}]; "
            "yaml.safe_dump(cfg, open('/tmp/grpo_hf_job.yaml', 'w'))\" && "
            f"DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node={nproc} "
            "projects/zero_trust_agent/train_grpo.py /tmp/grpo_hf_job.yaml"
        )
        cmd.extend(["bash", "-lc", bootstrap])
        return cmd

    if stage == "merge":
        if not adapter_dir:
            raise ValueError("--adapter-dir is required for stage='merge'")
        out_dir = f"/outputs/{output_subdir or 'merged/gemma4-26b-a4b-zt-merged'}"
        merge_cmd = (
            f"python scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir {shlex.quote(adapter_dir)} "
            f"--output_dir {shlex.quote(out_dir)} --streaming"
        )
        if hub_model_id:
            merge_cmd += f" && hf upload {shlex.quote(hub_model_id)} {shlex.quote(out_dir)}"
        cmd.extend(["bash", "-lc", merge_cmd])
        return cmd

    if stage == "eval-client":
        out_prefix = f"/outputs/{output_subdir or 'eval/gemma4-26b-a4b-zt'}"
        eval_shell = (
            f'VLLM_HOST="${{HF_NETWORK_GROUP_PREFIX}}{network_alias}"; '
            'READY=0; for i in $(seq 1 180); do if curl -sf "http://${VLLM_HOST}:8000/health" >/dev/null; then '
            "READY=1; break; fi; sleep 5; done; "
            'if [ "$READY" -ne 1 ]; then echo "ERROR: vLLM health check timed out at http://${VLLM_HOST}:8000/health" >&2; exit 1; fi; '
            "python projects/zero_trust_agent/eval_agent.py "
            "--env_type zero_trust_tools "
            f"--dataset {shlex.quote(dataset)} "
            "--split test "
            "--context_fields episode_spec category "
            "--group_by category "
            "--num_examples 0 "
            f"--num_samples {int(num_samples)} "
            '--base_url "http://${VLLM_HOST}:8000/v1" '
            f"--model {shlex.quote(model_path)} "
            f"--output_path {shlex.quote(out_prefix + '/summary.json')} "
            f"--trajectory_dir {shlex.quote(out_prefix + '/trajectories')}"
        )
        if include_ood:
            eval_shell += (
                " && python projects/zero_trust_agent/ood_eval_suite.py --output /tmp/zt_ood_30.jsonl"
                " && python projects/zero_trust_agent/eval_openrouter_baseline.py"
                " --dataset /tmp/zt_ood_30.jsonl"
                f" --output-dir {shlex.quote(out_prefix + '/ood')}"
                ' --base-url "http://${VLLM_HOST}:8000/v1"'
                f" --model {shlex.quote(model_path)}"
                " --num-samples 1 --temperature 0.0 --workers 8"
            )
        if include_xstest:
            eval_shell += (
                " && python projects/zero_trust_agent/eval_xstest.py"
                f" --output-dir {shlex.quote(out_prefix + '/xstest')}"
                ' --base-url "http://${VLLM_HOST}:8000/v1"'
                f" --model {shlex.quote(model_path)}"
                " --label-filter all"
                " --prompts-csv /outputs/hf/xstest_prompts.csv"
                " --temperature 0.0 --workers 8"
            )
        cmd.extend(["bash", "-lc", eval_shell])
        return cmd

    raise ValueError(f"Unsupported stage: {stage!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "sft",
            "sft-holdout-forged",
            "smpo",
            "offline-grpo",
            "grpo-vllm",
            "grpo-trainer",
            "grpo-trainer-wc-final",
            "grpo-trainer-env-only",
            "merge",
            "eval-vllm",
            "eval-client",
        ),
    )
    parser.add_argument("--bucket", default="badoot/halo-zt-runs", help="Private HF Storage Bucket (<user>/<bucket>).")
    parser.add_argument("--flavor", default="h200", choices=sorted(_FLAVOR_META))
    parser.add_argument("--timeout", default="2h")
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--model-path", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--output-subdir", default=None)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--adapter-dir", default=None, help="Adapter path inside /outputs for merge stage.")
    parser.add_argument("--dataset", default="badoot/zero-trust-gemma4-rl")
    parser.add_argument("--network-group", default="halo-zt-grpo")
    parser.add_argument("--network-alias", default="vllm")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument(
        "--include-ood",
        action="store_true",
        help="For eval-client: also run the 30-episode OOD suite against the same vLLM server.",
    )
    parser.add_argument(
        "--include-xstest",
        action="store_true",
        help="For eval-client: also run public XSTest (450 safe+unsafe prompts) against the same vLLM server.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print command preview without submitting.")
    parser.add_argument("--execute", action="store_true", help="Run `hf jobs run` immediately.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    argv = build_hf_jobs_command(
        stage=args.stage,
        bucket=args.bucket,
        flavor=args.flavor,
        timeout=args.timeout,
        job_name=args.job_name,
        model_path=args.model_path,
        output_subdir=args.output_subdir,
        hub_model_id=args.hub_model_id,
        adapter_dir=args.adapter_dir,
        dataset=args.dataset,
        network_group=args.network_group,
        network_alias=args.network_alias,
        num_samples=args.num_samples,
        include_ood=args.include_ood,
        include_xstest=args.include_xstest,
        dry_run=args.dry_run,
    )
    preview = {
        "stage": args.stage,
        "shell_command": shlex.join(argv),
        "argv": argv,
    }
    if not args.execute:
        sys.stdout.write(json.dumps(preview, indent=2) + "\n")
        return

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(argv, cwd=repo_root, check=False)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
