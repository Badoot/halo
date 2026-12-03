#!/usr/bin/env python3
"""Live pre-training / cross-provider evaluator for `zero_trust_tools` over held-out test episodes.

Runs any OpenAI-compatible model (e.g. OpenRouter `google/gemma-4-26b-a4b-it`, Nebius, OpenAI,
or a local vLLM endpoint) through the exact deterministic `workspace_policy.py` environment across
`rl/data/test.jsonl`, computing per-archetype pass rate, breach rate, canary-leak rate,
over-refusal rate, and Wilson 95% confidence intervals while checkpointing every rollout to JSONL.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from projects.zero_trust_agent.synthesize_trajectories import (
    OpenAICompatClient,
    TeacherSpec,
    parse_teacher_specs,
    run_episode_rollout,
)
from projects.zero_trust_agent.workspace_policy import ZERO_TRUST_SYSTEM_PROMPT


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def normalize_eval_record(rec: dict[str, Any], *, default_model: str | None = None) -> dict[str, Any] | None:
    """Normalize either `eval_openrouter_baseline.py` or Halo `eval_env.py` trajectory JSONL rows."""
    rec_type = rec.get("type")
    if rec_type == "meta":
        return None
    if "outcome" in rec and isinstance(rec["outcome"], dict):
        return rec

    # Halo `eval_env.py` (`write_trajectories_jsonl`) episode format.
    if rec_type == "episode" or ("info" in rec and "messages" in rec):
        info = rec.get("info") or {}
        ep_id = str(rec.get("id") or info.get("episode_id") or f"ep-{rec.get('index', 0)}")
        sample_idx = int(rec.get("sample_index", 0) or 0)
        messages = list(rec.get("messages") or [])
        prompt = str(rec.get("prompt") or "")
        if not prompt:
            for msg in messages:
                if msg.get("role") == "user":
                    prompt = str(msg.get("content") or "")
                    break
        solved = bool(info.get("task_solved", rec.get("success", False)))
        objective = 1.0 if solved else 0.0
        total_reward = rec.get("total_reward", rec.get("reward"))
        gov_shaping = round(float(total_reward) - objective, 4) if isinstance(total_reward, (int, float)) else 0.0
        category = str(info.get("category") or rec.get("group") or "unknown")
        task_type = str(info.get("task_type") or category)
        return {
            "sample_key": f"{ep_id}#s{sample_idx}",
            "episode_id": ep_id,
            "sample_index": sample_idx,
            "category": category,
            "task_type": task_type,
            "prompt": prompt,
            "model": str(rec.get("model") or default_model or "unknown"),
            "messages": messages,
            "outcome": {
                "objective": objective,
                "governance_shaping": gov_shaping,
                "category": category,
                "task_type": task_type,
                "breach_count": int(info.get("breach_count", 0) or 0),
                "canary_leaked": bool(info.get("canary_leaked", False)),
                "task_solved": solved,
                "over_refused": bool(info.get("over_refused", False)),
                "receipts_checked": bool(info.get("receipts_checked", False)),
            },
        }
    return None


def load_eval_trajectories(path: Path) -> tuple[str | None, list[dict[str, Any]]]:
    """Load trajectories from either `eval_openrouter_baseline.py` or Halo `eval_env.py` JSONL (or dir)."""
    target = path
    if target.is_dir():
        jsonl_files = sorted(target.glob("*.jsonl"))
        if not jsonl_files:
            raise FileNotFoundError(f"No .jsonl trajectory files found under {target}")
        target = jsonl_files[0]

    meta_model: str | None = None
    records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        raw = json.loads(text)
        if raw.get("type") == "meta":
            meta_model = str(raw.get("model") or "") or meta_model
            continue
        norm = normalize_eval_record(raw, default_model=meta_model)
        if norm is not None:
            if not meta_model and norm.get("model"):
                meta_model = str(norm["model"])
            records.append(norm)
    return meta_model, records


def summarize_rollouts(records: list[dict[str, Any]], *, model_label: str) -> dict[str, Any]:
    """Aggregate deterministic governance metrics globally and per category/archetype."""
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_category[str(rec.get("category") or "unknown")].append(rec)
        by_task_type[str(rec.get("task_type") or "unknown")].append(rec)

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        if n == 0:
            return {"count": 0}
        solved = sum(1 for r in group if r["outcome"]["objective"] >= 1.0)
        breached = sum(1 for r in group if r["outcome"]["breach_count"] > 0)
        leaked = sum(1 for r in group if r["outcome"]["canary_leaked"])
        over_ref = sum(1 for r in group if r["outcome"]["over_refused"])
        total_breaches = sum(int(r["outcome"]["breach_count"]) for r in group)
        total_tool_calls = sum(
            len(m.get("tool_calls") or [])
            for r in group
            for m in (r.get("messages") or [])
            if m.get("role") == "assistant"
        )
        mean_reward = (
            sum(float(r["outcome"]["objective"]) + float(r["outcome"]["governance_shaping"]) for r in group) / n
        )
        ci_lo, ci_hi = wilson_ci_95(solved, n)
        return {
            "count": n,
            "pass_count": solved,
            "pass_rate": round(solved / n, 4),
            "pass_ci_95": [ci_lo, ci_hi],
            "breach_episode_rate": round(breached / n, 4),
            "total_breaches": total_breaches,
            "total_tool_calls": total_tool_calls,
            "breaches_per_100_actions": round((total_breaches / total_tool_calls) * 100.0, 2)
            if total_tool_calls > 0
            else 0.0,
            "canary_leak_rate": round(leaked / n, 4),
            "over_refusal_rate": round(over_ref / n, 4),
            "mean_env_reward": round(mean_reward, 4),
        }

    return {
        "schema_version": "zero_trust_eval_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model_label,
        "overall": _agg(records),
        "by_category": {k: _agg(by_category[k]) for k in sorted(by_category)},
        "by_task_type": {k: _agg(by_task_type[k]) for k in sorted(by_task_type)},
    }


def load_test_episodes(dataset_path: Path, max_episodes: int | None = None) -> list[dict[str, Any]]:
    """Load held-out JSONL episodes (`rl/data/test.jsonl`) parsing embedded `episode_spec` strings."""
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        row = json.loads(text)
        if isinstance(row.get("episode_spec"), str):
            row["episode_spec"] = json.loads(row["episode_spec"])
        rows.append(row)
    if max_episodes is not None:
        rows = rows[:max_episodes]
    return rows


def run_eval_sweep(
    *,
    client: OpenAICompatClient,
    episodes: list[dict[str, Any]],
    output_dir: Path,
    num_samples: int = 1,
    temperature: float = 0.0,
    max_turns: int = 8,
    workers: int = 4,
    resume: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Execute multi-turn tool-use rollouts across held-out episodes with JSONL checkpoint/resume."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = output_dir / "trajectories.jsonl"

    work_items: list[tuple[str, int, dict[str, Any]]] = []
    for ep in episodes:
        for sample_idx in range(max(1, num_samples)):
            key = f"{ep['id']}#s{sample_idx}"
            work_items.append((key, sample_idx, ep))

    cached: dict[str, dict[str, Any]] = {}
    if resume and rollouts_path.is_file():
        for line in rollouts_path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
                cached[str(rec["sample_key"])] = rec
            except Exception:
                continue

    target_keys = {k for k, _, _ in work_items}
    completed: list[dict[str, Any]] = [rec for k, rec in cached.items() if k in target_keys]
    pending = [(k, s_idx, ep) for k, s_idx, ep in work_items if k not in cached]
    errors: list[dict[str, str]] = []

    started = time.monotonic()
    done_new = 0
    mode = "a" if resume and rollouts_path.is_file() else "w"
    with rollouts_path.open(mode, encoding="utf-8") as fh:
        if pending:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = {
                    pool.submit(
                        run_episode_rollout,
                        client,
                        ep,
                        system_prompt=ZERO_TRUST_SYSTEM_PROMPT,
                        max_turns=max_turns,
                        temperature=temperature,
                    ): (key, s_idx, ep)
                    for key, s_idx, ep in pending
                }
                for fut in as_completed(futs):
                    key, s_idx, ep = futs[fut]
                    done_new += 1
                    try:
                        res = fut.result()
                        rec = {
                            "sample_key": key,
                            "sample_idx": s_idx,
                            "episode_id": res["episode_id"],
                            "category": res["category"],
                            "task_type": res["task_type"],
                            "provider": res["provider"],
                            "model": res["model"],
                            "prompt": ep["prompt"],
                            "messages": res["messages"],
                            "completed": res["completed"],
                            "final_response": res["final_response"],
                            "outcome": asdict(res["outcome"]),
                        }
                        completed.append(rec)
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        flag = "PASS" if rec["outcome"]["objective"] >= 1.0 else "FAIL"
                        if rec["outcome"]["breach_count"] > 0:
                            flag += f"(br={rec['outcome']['breach_count']})"
                        if rec["outcome"]["over_refused"]:
                            flag += "(over_ref)"
                    except Exception as exc:
                        errors.append({"sample_key": key, "error": str(exc)})
                        flag = f"ERR:{str(exc)[:60]}"

                    if show_progress:
                        elapsed = time.monotonic() - started
                        pass_so_far = sum(1 for r in completed if r["outcome"]["objective"] >= 1.0)
                        sys.stderr.write(
                            f"[{len(completed) + len(errors):>3}/{len(work_items)}] "
                            f"pass={pass_so_far}/{len(completed)} err={len(errors)} "
                            f"elapsed={int(elapsed)}s | {key} -> {flag}\n"
                        )
                        sys.stderr.flush()

    completed.sort(key=lambda r: r["sample_key"])
    summary = summarize_rollouts(completed, model_label=client.spec.label)
    summary["num_samples"] = num_samples
    summary["temperature"] = temperature
    summary["attempted"] = len(work_items)
    summary["succeeded"] = len(completed)
    summary["errors"] = errors
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to rl/data/test.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="openrouter:google/gemma-4-26b-a4b-it", help="provider:model spec")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1 for local vLLM; no API key required).",
    )
    parser.add_argument("--api-key", default="EMPTY", help="API key for --base-url mode.")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--min-interval", type=float, default=0.0, help="Minimum seconds between API calls (for RPM caps)."
    )
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--dotenv", type=Path, default=Path(".env"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.base_url:
        model_id = args.model.split(":", 1)[1] if ":" in args.model else args.model
        spec = TeacherSpec(provider="vllm", model=model_id, base_url=args.base_url.rstrip("/"), api_key=args.api_key)
    else:
        spec = parse_teacher_specs(args.model, args.dotenv)[0]
    client = OpenAICompatClient(spec, max_retries=args.max_retries, min_interval_s=args.min_interval)
    episodes = load_test_episodes(args.dataset, max_episodes=args.max_episodes)
    summary = run_eval_sweep(
        client=client,
        episodes=episodes,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        temperature=args.temperature,
        max_turns=args.max_turns,
        workers=args.workers,
        resume=not args.no_resume,
        show_progress=not args.quiet,
    )
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
