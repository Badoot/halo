#!/usr/bin/env python3
"""Pre-submission guardrail auditor for the White Circle Halo Competition (`ft-gemma`).

Validates competition hygiene rules locally without network access:
  1. File-size cap (< 10 MB per file under project/test/competition dirs).
  2. Secret, host-path, and private commercial dataset-name leak scan.
  3. No stray Markdown files under `projects/zero_trust_agent/`.
  4. Strict `competition/submission.yaml` schema, duplicate-key, and path checks
     (plus optional `--strict-final` readiness checks before final public push).
  5. Config invariants across `projects/zero_trust_agent/configs/*.yaml`.
  6. Optional writeup Markdown check ensuring `Team lead: @Badoot` and 1-to-1
     partner-track coverage in the "Platforms Used" section.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB Halo per-file limit
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HOST_PATH_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
_UPPERCASE_HF_REPO_RE = re.compile(r"\bBadoot/[a-zA-Z0-9._-]+\b")

# Construct secret token regexes dynamically so this script does not contain literal key prefixes.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile("hf" + "_[A-Za-z0-9]{20,}")),
    ("openai_key", re.compile("sk" + "-(?:proj-|or-v1-)?[A-Za-z0-9_-]{20,}")),
    ("firecrawl_key", re.compile("fc" + "-[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile("AK" + "IA[0-9A-Z]{16}")),
    ("github_pat", re.compile("gh" + "p_[A-Za-z0-9]{30,}")),
)

_PARTNER_ALIASES: dict[str, tuple[str, ...]] = {
    "white-circle": ("white-circle", "white circle"),
    "nebius": ("nebius",),
    "firecrawl": ("firecrawl",),
    "openrouter": ("openrouter",),
    "baseten": ("baseten",),
    "lovable": ("lovable",),
    "modal": ("modal",),
}


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def load_yaml_unique(path: Path) -> dict[str, Any]:
    """Load a YAML mapping while failing on duplicate keys."""
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}")
    return data


def _iter_project_files(repo_root: Path) -> list[Path]:
    roots = (
        repo_root / "projects/zero_trust_agent",
        repo_root / "tests/cpu/zero_trust_agent",
        repo_root / "competition",
    )
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            files.append(p)
    return files


def audit_repository(
    repo_root: Path,
    *,
    strict_final: bool = False,
    writeup_md: Path | None = None,
) -> dict[str, Any]:
    """Run all offline pre-submission guardrails and return a structured report."""
    errors: list[str] = []
    warnings: list[str] = []

    files = _iter_project_files(repo_root)
    if not files:
        errors.append("No files found under projects/zero_trust_agent, tests/cpu/zero_trust_agent, or competition.")

    # 1. File size, stray markdown, secret/host-path/private-repo scans.
    private_prefix = "ztd-" + "gemma4"
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            errors.append(f"File exceeds 10 MB limit ({size} bytes): {rel}")
        if path.name == ".env" or path.name.startswith(".env."):
            errors.append(f"Environment secret file present in repo: {rel}")
        if rel.startswith("projects/zero_trust_agent/") and path.suffix.lower() == ".md":
            errors.append(f"Stray Markdown file inside projects/zero_trust_agent/: {rel}")

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        if _HOST_PATH_RE.search(text):
            errors.append(f"Host filesystem path literal detected in {rel}")
        for label, pat in _SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"Potential secret ({label}) detected in {rel}")
        # Allow explicit negative test assertions referencing the private prefix, flag everything else.
        is_self_or_test = rel in (
            "projects/zero_trust_agent/audit_submission.py",
            "tests/cpu/zero_trust_agent/test_zero_trust_pipeline.py",
        )
        if not is_self_or_test and private_prefix in text:
            errors.append(f"Private commercial dataset reference detected in {rel}")
        if not is_self_or_test and _UPPERCASE_HF_REPO_RE.search(text):
            # Allow github.com/Badoot/halo URLs; flag HF dataset/model IDs using uppercase Badoot/.
            for match in _UPPERCASE_HF_REPO_RE.finditer(text):
                span_start = max(0, match.start() - 16)
                context = text[span_start : match.end()]
                if "github.com/" not in context:
                    errors.append(f"Uppercase HF namespace ({match.group(0)}) in {rel}; use lowercase badoot/")

    # 2. competition/submission.yaml validation.
    sub_path = repo_root / "competition/submission.yaml"
    if not sub_path.is_file():
        errors.append("Missing competition/submission.yaml")
        sub: dict[str, Any] = {}
    else:
        try:
            sub = load_yaml_unique(sub_path)
        except Exception as exc:
            errors.append(f"Invalid competition/submission.yaml: {exc}")
            sub = {}

    partner_tracks: list[str] = []
    if sub:
        if sub.get("schema") != 1:
            errors.append(f"submission.yaml schema must be 1, got {sub.get('schema')!r}")
        if sub.get("track") != "ft-gemma":
            errors.append(f"submission.yaml track must be 'ft-gemma', got {sub.get('track')!r}")
        base_commit = str(sub.get("base_commit") or "")
        if not _HEX40_RE.match(base_commit):
            errors.append(f"submission.yaml base_commit must be 40 lowercase hex chars, got {base_commit!r}")

        extra = sub.get("extra") or {}
        allowed_gemma4_models = {
            "google/gemma-4-E2B-it",
            "google/gemma-4-E4B-it",
            "google/gemma-4-12B-it",
            "google/gemma-4-26B-A4B-it",
            "google/gemma-4-31B-it",
        }
        if not isinstance(extra, dict) or extra.get("model") not in allowed_gemma4_models:
            errors.append(
                f"submission.yaml extra.model must be an eligible Gemma-4 model {sorted(allowed_gemma4_models)}, "
                f"got {extra.get('model')!r}"
            )

        ft = sub.get("finetune") or {}
        if isinstance(ft, dict):
            for field in ("recipe", "dataset_code"):
                rel_ref = str(ft.get(field) or "").strip()
                if not rel_ref or not (repo_root / rel_ref).is_file():
                    errors.append(f"submission.yaml finetune.{field} does not exist: {rel_ref!r}")
            for field in ("dataset", "eval_data", "checkpoint"):
                val = str(ft.get(field) or "")
                if val and val.startswith("Badoot/"):
                    errors.append(f"submission.yaml finetune.{field} must use lowercase badoot/: {val!r}")

        partner_tracks = [str(p) for p in (sub.get("partner_tracks") or [])]
        partner_used = str((sub.get("partner") or {}).get("used") or "").lower()
        for partner in partner_tracks:
            aliases = _PARTNER_ALIASES.get(partner, (partner,))
            if not any(alias in partner_used for alias in aliases):
                errors.append(f"partner_tracks entry {partner!r} missing from submission.yaml partner.used")

        if strict_final:
            if sub.get("final_review") is not True:
                errors.append("strict-final: submission.yaml final_review must be true")
            for key_path, val in (
                ("writeup", sub.get("writeup")),
                ("run.command", (sub.get("run") or {}).get("command")),
                ("run.hardware", (sub.get("run") or {}).get("hardware")),
                ("result.metric", (sub.get("result") or {}).get("metric")),
                ("result.baseline", (sub.get("result") or {}).get("baseline")),
                ("result.value", (sub.get("result") or {}).get("value")),
                ("finetune.checkpoint", (sub.get("finetune") or {}).get("checkpoint")),
                ("finetune.command", (sub.get("finetune") or {}).get("command")),
                ("finetune.post", (sub.get("finetune") or {}).get("post")),
                ("limitations", sub.get("limitations")),
            ):
                if val is None or (isinstance(val, str) and not val.strip()):
                    errors.append(f"strict-final: submission.yaml {key_path} must be populated")
            repeats = (sub.get("result") or {}).get("repeats")
            if not isinstance(repeats, int) or repeats < 3:
                errors.append(f"strict-final: result.repeats must be >= 3, got {repeats!r}")
        elif sub.get("final_review") is True:
            warnings.append("submission.yaml has final_review=true; re-run with --strict-final before pushing.")

    # 3. Training config YAML invariants.
    cfg_dir = repo_root / "projects/zero_trust_agent/configs"
    cfg_files = sorted(cfg_dir.glob("*.yaml")) if cfg_dir.is_dir() else []
    if not cfg_files:
        errors.append("No YAML configs found under projects/zero_trust_agent/configs/")
    for cfg_path in cfg_files:
        rel = cfg_path.relative_to(repo_root).as_posix()
        try:
            cfg = load_yaml_unique(cfg_path)
        except Exception as exc:
            errors.append(f"Invalid config {rel}: {exc}")
            continue
        if cfg.get("attn_implementation") != "sdpa":
            errors.append(f"{rel}: attn_implementation must be 'sdpa'")
        if cfg.get("moe_balancing") != "none":
            errors.append(f"{rel}: moe_balancing must be 'none'")
        if cfg.get("report_to") not in ([], "none"):
            errors.append(f"{rel}: report_to must be [] or 'none'")
        if "test_size" in cfg:
            errors.append(f"{rel}: must not set test_size on pre-split HF datasets")
        ds = str(cfg.get("dataset") or "")
        if not ds.startswith("badoot/zero-trust-gemma4-"):
            errors.append(f"{rel}: dataset must point to lowercase badoot/zero-trust-gemma4-*, got {ds!r}")
        if "REPLACE_WITH" in cfg_path.read_text(encoding="utf-8"):
            errors.append(f"{rel}: contains unresolved REPLACE_WITH placeholder")

    # 4. Optional writeup Markdown check (1-to-1 partner coverage + Team lead).
    if writeup_md is not None:
        if not writeup_md.is_file():
            errors.append(f"Writeup file not found: {writeup_md}")
        else:
            w_text = writeup_md.read_text(encoding="utf-8")
            if "@Badoot" not in w_text or "team lead" not in w_text.lower():
                errors.append("Writeup must include 'Team lead: @Badoot'")
            lower_w = w_text.lower()
            idx = lower_w.find("platforms used")
            if idx < 0:
                errors.append("Writeup must contain a 'Platforms Used' section")
            else:
                platforms_section = lower_w[idx:]
                for partner in partner_tracks:
                    aliases = _PARTNER_ALIASES.get(partner, (partner,))
                    if not any(alias in platforms_section for alias in aliases):
                        errors.append(f"Writeup 'Platforms Used' section missing partner_tracks entry: {partner!r}")

    return {
        "ok": len(errors) == 0,
        "strict_final": strict_final,
        "files_scanned": len(files),
        "configs_checked": len(cfg_files),
        "partner_tracks": partner_tracks,
        "errors": errors,
        "warnings": warnings,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the Halo repository root.",
    )
    parser.add_argument(
        "--strict-final",
        action="store_true",
        help="Enforce final-submission readiness (final_review=true, metrics, checkpoint, writeup, X post).",
    )
    parser.add_argument(
        "--writeup-md",
        type=Path,
        default=None,
        help="Optional path to writeup Markdown draft to verify Team lead and 1-to-1 partner coverage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = audit_repository(
        args.repo_root,
        strict_final=args.strict_final,
        writeup_md=args.writeup_md,
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
