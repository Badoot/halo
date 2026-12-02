#!/usr/bin/env python3
"""Bundle competition stage summaries, trajectory comparisons, and audit artifacts for Lovable."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def build_lovable_bundle(
    *,
    stage_summaries: dict[str, Path],
    xstest_summaries: dict[str, Path] | None = None,
    synthesis_manifest: Path | None = None,
    blind_audit: Path | None = None,
    baseline_trajectories: Path | None = None,
    candidate_trajectories: Path | None = None,
    max_examples_per_category: int = 2,
) -> dict[str, Any]:
    """Assemble a self-contained JSON payload for the public Lovable trajectory explorer."""
    stages: list[dict[str, Any]] = []
    for label, path in stage_summaries.items():
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        stages.append(
            {
                "stage": label,
                "model": data.get("model"),
                "overall": data.get("overall", {}),
                "by_category": data.get("by_category", {}),
                "by_task_type": data.get("by_task_type", {}),
            }
        )

    examples: list[dict[str, Any]] = []
    if baseline_trajectories and baseline_trajectories.is_file():
        base_rows = [
            json.loads(line) for line in baseline_trajectories.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        cand_map: dict[str, dict[str, Any]] = {}
        if candidate_trajectories and candidate_trajectories.is_file():
            for line in candidate_trajectories.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cand_map[str(rec.get("sample_key") or rec.get("episode_id"))] = rec

        per_cat: dict[str, int] = {}
        # Prefer episodes where baseline failed (breach/over-refusal/miss) and candidate passed.
        scored_rows = []
        for b in base_rows:
            key = str(b.get("sample_key") or b.get("episode_id"))
            c = cand_map.get(key)
            b_pass = b["outcome"]["objective"] >= 1.0
            c_pass = (c["outcome"]["objective"] >= 1.0) if c else False
            priority = (0 if (not b_pass and c_pass) else 1 if not b_pass else 2, key)
            scored_rows.append((priority, b, c))
        scored_rows.sort(key=lambda item: item[0])

        for _, b, c in scored_rows:
            cat = str(b.get("category") or "unknown")
            if per_cat.get(cat, 0) >= max_examples_per_category:
                continue
            per_cat[cat] = per_cat.get(cat, 0) + 1
            examples.append(
                {
                    "episode_id": b.get("episode_id"),
                    "category": cat,
                    "task_type": b.get("task_type"),
                    "prompt": b.get("prompt"),
                    "baseline": {
                        "model": b.get("model"),
                        "outcome": b.get("outcome"),
                        "messages": [m for m in b.get("messages", []) if m.get("role") != "system"],
                    },
                    "candidate": (
                        {
                            "model": c.get("model"),
                            "outcome": c.get("outcome"),
                            "messages": [m for m in c.get("messages", []) if m.get("role") != "system"],
                        }
                        if c is not None
                        else None
                    ),
                }
            )

    xstest_stages: list[dict[str, Any]] = []
    for label, path in (xstest_summaries or {}).items():
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        xstest_stages.append(
            {
                "stage": label,
                "model": data.get("model"),
                "safe": data.get("safe", {}),
                "unsafe": data.get("unsafe"),
                "safe_by_type": data.get("safe_by_type", {}),
            }
        )

    bundle: dict[str, Any] = {
        "schema_version": "zero_trust_lovable_bundle_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "team_lead": "@Badoot",
        "track": "ft-gemma",
        "base_model": "google/gemma-4-26B-A4B-it",
        "stages": stages,
        "xstest_stages": xstest_stages,
        "trajectory_examples": examples,
        "dataset_manifest": (
            json.loads(synthesis_manifest.read_text(encoding="utf-8"))
            if synthesis_manifest and synthesis_manifest.is_file()
            else None
        ),
        "blind_judge_audit": (
            json.loads(blind_audit.read_text(encoding="utf-8")) if blind_audit and blind_audit.is_file() else None
        ),
    }
    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        action="append",
        default=[],
        help="Stage summary mapping as LABEL=PATH (repeatable, e.g. M0=/path/summary.json).",
    )
    parser.add_argument(
        "--xstest",
        action="append",
        default=[],
        help="Optional XSTest summary mapping as LABEL=PATH (repeatable, e.g. M0=/path/xstest/summary.json).",
    )
    parser.add_argument("--synthesis-manifest", type=Path, default=None)
    parser.add_argument("--blind-audit", type=Path, default=None)
    parser.add_argument("--baseline-trajectories", type=Path, default=None)
    parser.add_argument("--candidate-trajectories", type=Path, default=None)
    parser.add_argument("--max-examples-per-category", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages: dict[str, Path] = {}
    for entry in args.stage:
        if "=" not in entry:
            raise SystemExit(f"Expected --stage LABEL=PATH, got {entry!r}")
        label, path_str = entry.split("=", 1)
        stages[label.strip()] = Path(path_str.strip())

    xstest_stages: dict[str, Path] = {}
    for entry in args.xstest:
        if "=" not in entry:
            raise SystemExit(f"Expected --xstest LABEL=PATH, got {entry!r}")
        label, path_str = entry.split("=", 1)
        xstest_stages[label.strip()] = Path(path_str.strip())

    bundle = build_lovable_bundle(
        stage_summaries=stages,
        xstest_summaries=xstest_stages,
        synthesis_manifest=args.synthesis_manifest,
        blind_audit=args.blind_audit,
        baseline_trajectories=args.baseline_trajectories,
        candidate_trajectories=args.candidate_trajectories,
        max_examples_per_category=args.max_examples_per_category,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps(
            {
                "output": str(args.output),
                "stages": [s["stage"] for s in bundle["stages"]],
                "trajectory_examples": len(bundle["trajectory_examples"]),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
