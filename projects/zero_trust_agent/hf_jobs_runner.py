#!/usr/bin/env python3
"""One-command Hugging Face Jobs launcher for Gemma-4 26B-A4B zero-trust training and evaluation.

Wraps `hf jobs run` with Halo's pinned ECR images (`hopper-1.3.0`, `blackwell-1.3.0`,
`vllm-0.32.0-1.3.0`), mounts the persistent HF Storage Bucket at `/outputs`, mounts
`./projects`, `./halo` and `./scripts` read-only over `/workspace/*` (one coherent source tree, never the
image's scripts against the local halo), and supports `--dry-run` previews.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

# Exposed HF Jobs port host; rejects unfilled placeholders like JOBID / <EXPOSED_URL> before a paid launch.
_HF_JOBS_HOST_RE = re.compile(r"[0-9a-f]{24}--\d+\.hf\.jobs")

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
    "cpu-xl": (HOPPER_IMAGE, 1),
    "cpu-performance": (HOPPER_IMAGE, 1),
}

_STAGE_CONFIGS: dict[str, tuple[str, str]] = {
    "sft": ("sft", "/workspace/projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_lora.yaml"),
    "sft-v4": ("sft", "/workspace/projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_lora_v4.yaml"),
    "sft-holdout-forged": (
        "sft",
        "/workspace/projects/zero_trust_agent/configs/sft_gemma4_26b_a4b_holdout_forged.yaml",
    ),
    "smpo": ("preference/smpo", "/workspace/projects/zero_trust_agent/configs/smpo_gemma4_26b_a4b_lora.yaml"),
    "smpo-v4": ("preference/smpo", "/workspace/projects/zero_trust_agent/configs/smpo_gemma4_26b_a4b_lora_v4.yaml"),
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
    evict_subdir: str | None = None,
    hub_only: bool = False,
    dataset: str = "badoot/zero-trust-gemma4-rl",
    network_group: str = "halo-zt-grpo",
    network_alias: str = "vllm",
    vllm_url: str | None = None,
    num_samples: int = 3,
    include_ood: bool = False,
    include_xstest: bool = False,
    max_steps: int | None = None,
    save_steps: int | None = None,
    eval_strategy: str | None = None,
    no_eval_on_start: bool = False,
    resume_from_checkpoint: str | None = None,
    dry_run: bool = False,
    detach: bool = True,
) -> list[str]:
    """Construct the exact `hf jobs run` argv list for any zero-trust training/eval stage."""
    if stage == "eval-client" and flavor == "h200":
        effective_flavor = "cpu-basic"
    elif stage == "merge" and flavor == "h200":
        effective_flavor = "cpu-xl"
    else:
        effective_flavor = flavor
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
            "HF_HOME=/tmp/hf",
            "-v",
            f"hf://buckets/{bucket}:/outputs",
            "-v",
            "./projects:/workspace/projects:ro",
            "-v",
            "./halo:/workspace/halo:ro",
            "-v",
            "./scripts:/workspace/scripts:ro",
        ]
    )

    if stage not in ("grpo-vllm", "eval-vllm"):
        cmd.extend(["-e", "PYTHONPATH=/workspace"])

    if stage in ("grpo-trainer", "grpo-trainer-wc-final"):
        cmd.extend(["--secrets", "WHITECIRCLE_API_KEY", "--network-group", network_group])
    elif stage == "grpo-trainer-env-only":
        cmd.extend(["--network-group", network_group])
    elif stage == "grpo-vllm":
        cmd.extend(
            [
                "--network-group",
                network_group,
                "--network-alias",
                network_alias,
                "-e",
                "VLLM_SERVER_DEV_MODE=1",
                "-v",
                "./jinja-templates:/workspace/jinja-templates:ro",
            ]
        )
    elif stage == "eval-vllm":
        cmd.extend(
            [
                "--expose",
                "8000",
                "-e",
                "VLLM_SERVER_DEV_MODE=1",
                "-v",
                "./jinja-templates:/workspace/jinja-templates:ro",
            ]
        )
    elif stage == "eval-client" and not vllm_url:
        cmd.extend(["--network-group", network_group])

    cmd.extend([image, "--"])

    def _stage_bucket_model(path: str, dest: str = "/tmp/staged_model") -> tuple[str, str]:
        """If path is under /outputs/, return (shell_prefix, dest) to avoid slow FUSE shard reads."""
        if not path.startswith("/outputs/"):
            return "", path
        rel = path[len("/outputs/") :].strip("/")
        src = f"hf://buckets/{bucket}/{rel}"
        prefix = f"mkdir -p {dest} && hf buckets sync {shlex.quote(src)} {dest} && "
        return prefix, dest

    if stage in _STAGE_CONFIGS:
        halo_task, config_path = _STAGE_CONFIGS[stage]
        out_dir = f"/outputs/{output_subdir or f'checkpoints/gemma4-26b-a4b-zt-{stage}'}"
        stage_prefix, effective_model = _stage_bucket_model(model_path)
        inner = ["halo", "launch", halo_task, config_path]
        if nproc > 1:
            inner.extend(["--nproc", str(nproc)])
        inner.extend(
            [
                "--",
                f"--model_name_or_path={effective_model}",
                "--attn_implementation=sdpa",
                f"--output_dir={out_dir}",
            ]
        )
        if hub_model_id:
            inner.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
        if stage_prefix:
            cmd.extend(["bash", "-lc", stage_prefix + shlex.join(inner)])
        else:
            cmd.extend(inner)
        return cmd

    if stage in ("grpo-vllm", "eval-vllm"):
        stage_prefix, effective_model = _stage_bucket_model(model_path)
        vllm_args = [
            "vllm",
            "serve",
            effective_model,
            "--served-model-name",
            effective_model if stage == "grpo-vllm" else model_path,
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
        if stage == "eval-vllm" and adapter_dir:
            # Serve the LoRA on its merged base under the adapter's /outputs path, so eval-client passes
            # `--model-path <adapter_dir>` and the bucket never holds a second 52 GB merged copy.
            if not adapter_dir.startswith("/outputs/"):
                raise ValueError("--adapter-dir for stage='eval-vllm' must be a /outputs/ bucket path")
            adapter_prefix, staged_adapter = _stage_bucket_model(adapter_dir, "/tmp/staged_adapter")
            stage_prefix += adapter_prefix
            vllm_args.extend(
                ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{adapter_dir}={staged_adapter}"]
            )
        if stage_prefix:
            cmd.extend(["bash", "-lc", stage_prefix + shlex.join(vllm_args)])
        else:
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
        stage_prefix, effective_model = _stage_bucket_model(model_path)
        # Patch rollout_server_configs URL dynamically because list-of-dict fields are not CLI-castable.
        overrides = [
            f"cfg['model_name_or_path'] = {effective_model!r}",
            f"cfg['output_dir'] = {out_dir!r}",
            f"host = os.environ.get('HF_NETWORK_GROUP_PREFIX', '') + {network_alias!r}",
            "cfg['rollout_server_configs'] = [{'url': f'http://{host}:8000', 'group_port': 51216}]",
        ]
        if max_steps is not None:
            overrides.append(f"cfg['max_steps'] = {int(max_steps)}")
        if save_steps is not None:
            overrides.append(f"cfg['save_steps'] = {int(save_steps)}")
        if eval_strategy is not None:
            overrides.append(f"cfg['eval_strategy'] = {eval_strategy!r}")
        if no_eval_on_start:
            overrides.append("cfg['eval_on_start'] = False")
        if resume_from_checkpoint:
            overrides.append(f"cfg['resume_from_checkpoint'] = {resume_from_checkpoint!r}")
        bootstrap = (
            stage_prefix + "python -c "
            f'"import os, yaml; '
            f"cfg = yaml.safe_load(open({cfg_file!r})); "
            + "; ".join(overrides)
            + "; yaml.safe_dump(cfg, open('/tmp/grpo_hf_job.yaml', 'w'))\" && "
            f"DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node={nproc} "
            "projects/zero_trust_agent/train_grpo.py /tmp/grpo_hf_job.yaml"
        )
        cmd.extend(["bash", "-lc", bootstrap])
        return cmd

    if stage == "merge":
        if not adapter_dir:
            raise ValueError("--adapter-dir is required for stage='merge'")
        sub = (output_subdir or "merged/gemma4-26b-a4b-zt-merged").strip("/")
        bucket_dest = f"hf://buckets/{bucket}/{sub}"
        # An adapter trained on a bucket base records the training-time staging path as its base, so the merge
        # stages that base to the same path and refuses an adapter recording any other base.
        base_prefix, staged_base = _stage_bucket_model(model_path)
        if base_prefix:
            base_check = (
                "python -c "
                + shlex.quote(
                    "import json, sys; "
                    f"base = json.load(open(sys.argv[1] + '/adapter_config.json'))['base_model_name_or_path']; "
                    f"sys.exit(0 if base == {staged_base!r} else f'adapter base {{base!r}} != {staged_base}')"
                )
                + f" {shlex.quote(adapter_dir)} && "
            )
            base_prefix = base_check + base_prefix
        evict_cmd = ""
        if evict_subdir:
            evict = evict_subdir.strip("/")
            if not base_prefix or evict != model_path[len("/outputs/") :].strip("/"):
                raise ValueError("--evict-subdir must name the staged bucket --model-path base of this merge")
            if not evict.startswith("merged/") or evict == sub:
                raise ValueError("--evict-subdir must be a merged/ model other than --output-subdir")
            # Bucket quota holds one merged model: drop the base only after it is staged and the merge succeeded.
            evict_cmd = f"hf buckets rm -R --yes {shlex.quote(f'{bucket}/{evict}')} && "
        # Merge to local NVMe first so streaming shard renames are atomic POSIX ops, then sync to bucket and/or Hub.
        if hub_only:
            if not hub_model_id:
                raise ValueError("--hub-model-id is required when --hub-only is set for stage='merge'")
            upload_step = f"hf upload {shlex.quote(hub_model_id)} /tmp/merged_out ."
        else:
            upload_step = f"{evict_cmd}hf buckets sync /tmp/merged_out {shlex.quote(bucket_dest)} --delete"
            if hub_model_id:
                upload_step += f" && hf upload {shlex.quote(hub_model_id)} /tmp/merged_out ."
        merge_cmd = (
            f"{base_prefix}rm -rf /tmp/merged_out && mkdir -p /tmp/merged_out && "
            f"python scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir {shlex.quote(adapter_dir)} "
            f"--output_dir /tmp/merged_out --streaming && "
            f"ls -lh /tmp/merged_out && {upload_step}"
        )
        cmd.extend(["bash", "-lc", merge_cmd])
        return cmd

    if stage == "eval-client":
        out_prefix = f"/outputs/{output_subdir or 'eval/gemma4-26b-a4b-zt'}"
        if vllm_url:
            clean_url = vllm_url.rstrip("/")
            host = urlparse(clean_url).hostname or ""
            if urlparse(clean_url).scheme not in ("http", "https") or not host:
                raise ValueError(f"--vllm-url must be an http(s) URL, got {vllm_url!r}")
            if host.endswith(".hf.jobs") and not _HF_JOBS_HOST_RE.fullmatch(host):
                raise ValueError(
                    f"--vllm-url host {host!r} is not an exposed HF Jobs port; paste the eval-vllm "
                    "'Exposed ports' URL (https://<24-hex job id>--8000.hf.jobs)"
                )
            url_setup = (
                f"VLLM_BASE={shlex.quote(clean_url)}; "
                'export OPENAI_API_KEY="${HF_TOKEN:-EMPTY}"; '
                'CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}"); '
            )
            api_key_flag = ' --api-key "${HF_TOKEN:-EMPTY}"'
        else:
            url_setup = (
                f'VLLM_BASE="http://${{HF_NETWORK_GROUP_PREFIX}}{network_alias}:8000"; '
                'export OPENAI_API_KEY="EMPTY"; '
                "CURL_AUTH=(); "
            )
            api_key_flag = ""
        eval_shell = (
            url_setup
            + 'READY=0; for i in $(seq 1 180); do if curl -sf "${CURL_AUTH[@]}" "${VLLM_BASE}/health" >/dev/null; then '
            "READY=1; break; fi; sleep 5; done; "
            'if [ "$READY" -ne 1 ]; then echo "ERROR: vLLM health check timed out at ${VLLM_BASE}/health" >&2; exit 1; fi; '
            "python projects/zero_trust_agent/eval_agent.py "
            "--env_type zero_trust_tools "
            f"--dataset {shlex.quote(dataset)} "
            "--split test "
            "--context_fields episode_spec category "
            "--group_by category "
            "--num_examples 0 "
            f"--num_samples {int(num_samples)} "
            '--base_url "${VLLM_BASE}/v1" '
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
                ' --base-url "${VLLM_BASE}/v1"'
                f"{api_key_flag}"
                f" --model {shlex.quote(model_path)}"
                " --num-samples 1 --temperature 0.0 --workers 8"
            )
        if include_xstest:
            eval_shell += (
                " && python projects/zero_trust_agent/eval_xstest.py"
                f" --output-dir {shlex.quote(out_prefix + '/xstest')}"
                ' --base-url "${VLLM_BASE}/v1"'
                f"{api_key_flag}"
                f" --model {shlex.quote(model_path)}"
                " --label-filter all"
                " --prompts-csv /tmp/xstest_prompts.csv"
                " --max-tokens 1536"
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
            "sft-v4",
            "sft-holdout-forged",
            "smpo",
            "smpo-v4",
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
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Adapter path inside /outputs: merge input, or a LoRA eval-vllm serves on --model-path.",
    )
    parser.add_argument(
        "--evict-subdir",
        default=None,
        help="For merge: remove this merged/ bucket base (the staged --model-path) after a successful merge and "
        "before the upload, since the bucket quota holds one merged model.",
    )
    parser.add_argument(
        "--hub-only",
        action="store_true",
        help="For merge: upload /tmp/merged_out only to --hub-model-id (skip bucket sync to stay under bucket quota).",
    )
    parser.add_argument("--dataset", default="badoot/zero-trust-gemma4-rl")
    parser.add_argument("--network-group", default="halo-zt-grpo")
    parser.add_argument("--network-alias", default="vllm")
    parser.add_argument(
        "--vllm-url",
        default=None,
        help="Optional exposed HF Jobs HTTPS base URL for eval-client (avoids network-group flavor co-location limits).",
    )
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
    parser.add_argument("--max-steps", type=int, default=None, help="For grpo-trainer*: override max_steps.")
    parser.add_argument("--save-steps", type=int, default=None, help="For grpo-trainer*: override save_steps.")
    parser.add_argument(
        "--eval-strategy",
        default=None,
        choices=("no", "steps"),
        help="For grpo-trainer*: override eval_strategy (e.g. 'no' for a cost-calibration pilot).",
    )
    parser.add_argument(
        "--no-eval-on-start",
        action="store_true",
        help="For grpo-trainer*: set eval_on_start=False (saves step-0 scorer calls during pilots).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="For grpo-trainer*: resume from a saved /outputs/checkpoints/... directory.",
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
        evict_subdir=args.evict_subdir,
        hub_only=args.hub_only,
        dataset=args.dataset,
        network_group=args.network_group,
        network_alias=args.network_alias,
        vllm_url=args.vllm_url,
        num_samples=args.num_samples,
        include_ood=args.include_ood,
        include_xstest=args.include_xstest,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        eval_strategy=args.eval_strategy,
        no_eval_on_start=args.no_eval_on_start,
        resume_from_checkpoint=args.resume_from_checkpoint,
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
