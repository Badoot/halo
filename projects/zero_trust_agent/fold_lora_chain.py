#!/usr/bin/env python3
"""Sequentially fold one or more PEFT linear LoRA adapters into a Hugging Face safetensors base checkpoint.

Uses only stdlib + torch + safetensors + huggingface_hub so it runs identically in both
`halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0` containers without requiring PEFT or bucket storage.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _resolve_adapter_dir(spec: str, tmp_root: Path, index: int) -> Path:
    if spec.startswith("hf://buckets/"):
        dest = tmp_root / f"adapter_{index}"
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["hf", "buckets", "sync", spec, str(dest)], check=True)
        return dest
    path = Path(spec)
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {path}")
    return path


def _load_lora_pairs(adapter_dir: Path) -> tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    ad = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key in ad:
        if ".lora_A." not in key:
            continue
        mod = key.split(".lora_A.")[0]
        kb = key.replace(".lora_A.", ".lora_B.")
        if kb not in ad:
            raise KeyError(f"Missing paired lora_B tensor for {key}: {kb}")
        norm = mod[len("base_model.model.") :] if mod.startswith("base_model.model.") else mod
        pairs[norm + ".weight"] = (ad[key], ad[kb])
    if not pairs:
        raise ValueError(f"No LoRA A/B tensor pairs found in {adapter_dir}")
    return scale, pairs


def _resolve_weight_keys(
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    weight_map: dict[str, str],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    resolved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for target_k, ab in pairs.items():
        if target_k in weight_map:
            resolved[target_k] = ab
        elif ("model." + target_k) in weight_map:
            resolved["model." + target_k] = ab
        elif target_k.startswith("model.") and target_k[len("model.") :] in weight_map:
            resolved[target_k[len("model.") :]] = ab
        else:
            sample = list(weight_map)[:5]
            raise RuntimeError(f"Unmatched LoRA key {target_k!r}; sample base keys: {sample}")
    return resolved


def fold_chain(base_model: str, adapter_specs: list[str], output_dir: Path, *, clear_base_cache: bool) -> None:
    if not adapter_specs:
        raise ValueError("At least one --adapter must be provided")
    base_dir = Path(snapshot_download(base_model))
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for entry in base_dir.iterdir():
        if entry.is_file() and not entry.name.endswith(".safetensors"):
            shutil.copy2(entry, output_dir / entry.name)

    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    shards = sorted(set(weight_map.values()))

    with tempfile.TemporaryDirectory(prefix="fold_lora_") as tmp:
        tmp_root = Path(tmp)
        resolved_stages: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]], Path]] = []
        for i, spec in enumerate(adapter_specs):
            ad_dir = _resolve_adapter_dir(spec, tmp_root, i)
            scale, pairs = _load_lora_pairs(ad_dir)
            resolved = _resolve_weight_keys(pairs, weight_map)
            resolved_stages.append((scale, resolved, ad_dir))
            sys.stdout.write(
                f"[stage {i + 1}/{len(adapter_specs)}] loaded {len(resolved)} pairs (scale={scale}) from {spec}\n"
            )
            sys.stdout.flush()

        stage_counts = [0] * len(resolved_stages)
        for sname in shards:
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(base_dir / sname), framework="pt", device="cpu") as sf:
                meta = sf.metadata()
                for key in list(sf.keys()):
                    t = sf.get_tensor(key)
                    for idx_stage, (scale, resolved, _) in enumerate(resolved_stages):
                        if key in resolved:
                            a, b = resolved[key]
                            delta = (b.float() @ a.float()) * scale
                            t = (t.float() + delta).to(t.dtype)
                            stage_counts[idx_stage] += 1
                    tensors[key] = t
            save_file(tensors, str(output_dir / sname), metadata=meta)
            del tensors
            sys.stdout.write(f"Merged shard {sname} (counts={stage_counts})\n")
            sys.stdout.flush()

        for idx_stage, (_, resolved, ad_dir) in enumerate(resolved_stages):
            if stage_counts[idx_stage] != len(resolved):
                raise RuntimeError(
                    f"Stage {idx_stage + 1} folded {stage_counts[idx_stage]} tensors != expected {len(resolved)}"
                )
            for aux in ("chat_template.jinja", "tokenizer_config.json", "processor_config.json"):
                src = ad_dir / aux
                if src.exists():
                    shutil.copy2(src, output_dir / aux)

    if clear_base_cache:
        # Remove snapshot cache directory under HF_HOME to reclaim ~52 GB on /tmp NVMe.
        cache_root = base_dir.parent.parent
        if cache_root.name.startswith("models--"):
            shutil.rmtree(cache_root, ignore_errors=True)
            sys.stdout.write(f"Cleared base HF cache: {cache_root}\n")
    sys.stdout.write(f"Sequential fold COMPLETE -> {output_dir}\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Base HF model ID or local path.")
    parser.add_argument(
        "--adapter",
        action="append",
        required=True,
        help="Adapter directory or hf://buckets/... URI (repeatable, applied in order).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for folded safetensors model.")
    parser.add_argument("--clear-base-cache", action="store_true", help="Delete downloaded HF base cache after fold.")
    args = parser.parse_args()
    fold_chain(args.base, args.adapter, args.output, clear_base_cache=args.clear_base_cache)


if __name__ == "__main__":
    main()
