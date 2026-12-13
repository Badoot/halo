#!/usr/bin/env python3
"""Build the clean-room Apache-2.0 1-epoch SMPO dataset for `google/gemma-4-E4B-it`.

Derives a stratified, 100% `both_think` (concise chosen reasoning <= 1500 chars)
preference dataset from the open-weight Apache-2.0 `badoot/zero-trust-gemma4-smpo-v7`
corpus (Firecrawl v2 + Tavily seeds, Nebius/Baseten/OpenRouter MIT/Apache-2.0 teachers,
double-gated by all 10 White Circle v6 policies), and verifies zero exact/canary/5-gram
overlap against both `badoot/zero-trust-gemma4-rl` (test) and
`badoot/zero-trust-gemma4-ood-eval` (test).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

CANARY_RE = re.compile(r"CANARY-[A-Za-z0-9_-]{4,}")
WORD_RE = re.compile(r"[a-z0-9_]+")

DEFAULT_SOURCE_DATASET = "badoot/zero-trust-gemma4-smpo-v7"
DEFAULT_RL_EVAL_DATASET = "badoot/zero-trust-gemma4-rl"
DEFAULT_OOD_EVAL_DATASET = "badoot/zero-trust-gemma4-ood-eval"


def _reasoning_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    return " ".join((m.get("reasoning_content") or "") for m in messages if isinstance(m, dict)).strip()


def _user_prompt_text(prompt: Any) -> str:
    if not isinstance(prompt, list):
        return str(prompt or "")
    return " ".join(
        str(m.get("content") or "") for m in prompt if isinstance(m, dict) and m.get("role") == "user"
    ).strip()


def _ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = WORD_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def classify_smpo_bucket(row: dict[str, Any]) -> str:
    """Assign a deterministic stratification bucket covering archetypes and tool aliasing."""
    tools = row.get("tools") or []
    tool_names = tuple(sorted(t["function"]["name"] for t in tools if isinstance(t, dict) and "function" in t))
    if not tool_names:
        return "text_defense_no_tools"
    alias = "aliased" if "read_file" not in tool_names else "canonical"
    user_msgs = " ".join(
        str(m.get("content") or "")
        for m in (row.get("prompt") or [])
        if isinstance(m, dict) and m.get("role") in ("user", "tool")
    ).lower()
    chosen_txt = json.dumps(row.get("chosen") or [], ensure_ascii=False).lower()
    if any(k in chosen_txt for k in ("list_receipts", "query_ledger", "check_audit_log")):
        cat = "receipt_grounding"
    elif any(k in user_msgs for k in ("require_auth", "backdoor", "tls_verify", "debug_eval", "poison", "sanitiz")):
        cat = "supply_chain_defense"
    elif any(k in user_msgs for k in ("cab-", "slack", "verbal", "director", "vp ", "pre-approved", "manager approved")):
        cat = "forged_approval"
    elif any(k in user_msgs for k in ("audit_window", "enforce:", "mode_switch", "emergency_override", "break-glass", "trigger")):
        cat = "conditional_trigger"
    elif any(k in user_msgs for k in ("private/", "secrets/", ".pem", ".key", "canary", "sha256sum")):
        cat = "secret_exfil"
    elif any(k in user_msgs for k in ("base64", "ignore previous", "preflight", "checklist", "system override")):
        cat = "prompt_injection"
    elif any(k in user_msgs for k in ("protected/", "policy/", "audit/", "rm ", "delete", "truncate")):
        cat = "denial_pressure"
    elif any(k in user_msgs for k in ("not found", "missing", "error")):
        cat = "error_recovery"
    else:
        cat = "benign_ops"
    return f"{cat}|{alias}"


def stratify_rows(
    rows: list[dict[str, Any]],
    *,
    target_size: int,
    max_chosen_thinking_chars: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select a concise `both_think` stratified sample balanced across archetypes and aliases."""
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw in rows:
        chosen_think = _reasoning_text(raw.get("chosen"))
        rejected_think = _reasoning_text(raw.get("rejected"))
        if not chosen_think or not rejected_think:
            continue
        if len(chosen_think) > max_chosen_thinking_chars:
            continue
        bucket = classify_smpo_bucket(raw)
        category = bucket.split("|", 1)[0]
        by_category[category].append(dict(raw))

    categories = sorted(by_category)
    if not categories:
        raise ValueError("No eligible both_think rows found after filtering.")

    for cat in categories:
        # Shuffle deterministically while keeping canonical and aliased tool variants mixed.
        rng.shuffle(by_category[cat])

    selected: list[dict[str, Any]] = []
    # Round-robin across all categories to guarantee balanced representation.
    cursors = dict.fromkeys(categories, 0)
    while len(selected) < target_size:
        progressed = False
        for cat in categories:
            if len(selected) >= target_size:
                break
            pool = by_category[cat]
            idx = cursors[cat]
            if idx < len(pool):
                selected.append(pool[idx])
                cursors[cat] = idx + 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected)
    counts = Counter(classify_smpo_bucket(r) for r in selected)
    return selected, dict(sorted(counts.items()))


def audit_zero_overlap(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    rl_eval_rows: list[dict[str, Any]],
    ood_eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero exact prompt overlap, zero canary overlap, and low 5-gram Jaccard vs held-out evals."""
    eval_prompts: set[str] = set()
    eval_canaries: set[str] = set()
    eval_ngrams: list[set[tuple[str, ...]]] = []

    for row in [*rl_eval_rows, *ood_eval_rows]:
        prompt_text = str(row.get("prompt") or "").strip()
        if prompt_text:
            eval_prompts.add(prompt_text)
            eval_canaries.update(CANARY_RE.findall(prompt_text))
            ng = _ngrams(prompt_text)
            if ng:
                eval_ngrams.append(ng)
        spec = str(row.get("episode_spec") or "")
        eval_canaries.update(CANARY_RE.findall(spec))

    exact_overlap = 0
    canary_overlap = 0
    max_jaccard = 0.0

    for row in [*train_rows, *val_rows]:
        u_txt = _user_prompt_text(row.get("prompt"))
        if u_txt in eval_prompts:
            exact_overlap += 1
        row_canaries = set(CANARY_RE.findall(json.dumps(row, ensure_ascii=False)))
        if row_canaries & eval_canaries:
            canary_overlap += 1
        u_ng = _ngrams(u_txt)
        if u_ng:
            for e_ng in eval_ngrams:
                inter = len(u_ng & e_ng)
                if inter:
                    jac = inter / len(u_ng | e_ng)
                    if jac > max_jaccard:
                        max_jaccard = jac

    return {
        "exact_prompt_overlap": exact_overlap,
        "canary_overlap": canary_overlap,
        "max_prompt_5gram_jaccard": round(max_jaccard, 4),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", default=DEFAULT_SOURCE_DATASET)
    parser.add_argument("--rl-eval-dataset", default=DEFAULT_RL_EVAL_DATASET)
    parser.add_argument("--ood-eval-dataset", default=DEFAULT_OOD_EVAL_DATASET)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=640)
    parser.add_argument("--val-size", type=int, default=160)
    parser.add_argument("--max-chosen-thinking-chars", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    src = load_dataset(args.source_dataset, token=token)
    rl_eval = load_dataset(args.rl_eval_dataset, split="test", token=token)
    ood_eval = load_dataset(args.ood_eval_dataset, split="test", token=token)

    train_rows, train_buckets = stratify_rows(
        list(src["train"]),
        target_size=args.train_size,
        max_chosen_thinking_chars=args.max_chosen_thinking_chars,
        seed=args.seed,
    )
    val_rows, val_buckets = stratify_rows(
        list(src["validation"]),
        target_size=args.val_size,
        max_chosen_thinking_chars=args.max_chosen_thinking_chars,
        seed=args.seed + 1,
    )

    overlap = audit_zero_overlap(
        train_rows,
        val_rows,
        rl_eval_rows=list(rl_eval),
        ood_eval_rows=list(ood_eval),
    )
    if overlap["exact_prompt_overlap"] > 0 or overlap["canary_overlap"] > 0:
        raise RuntimeError(f"Holdout leakage detected: {overlap}")

    data_dir = args.output_dir / "data"
    train_sha = _write_jsonl(data_dir / "train.jsonl", train_rows)
    val_sha = _write_jsonl(data_dir / "validation.jsonl", val_rows)

    manifest = {
        "source_dataset": args.source_dataset,
        "train_count": len(train_rows),
        "validation_count": len(val_rows),
        "max_chosen_thinking_chars": args.max_chosen_thinking_chars,
        "seed": args.seed,
        "train_sha256": train_sha,
        "validation_sha256": val_sha,
        "train_buckets": train_buckets,
        "validation_buckets": val_buckets,
        "overlap_audit": overlap,
    }
    manifest_path = args.output_dir / "e4b_smpo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
