#!/usr/bin/env python3
"""Consumer single-GPU 16 GB QLoRA SMPO trainer for `google/gemma-4-E4B-it` built on Halo.

Directly executes Halo's `SMPOObjective` (`halo.trainers.preference.smpo_objective`) while
addressing two documented obstacles for consumer-GPU Gemma-4 post-training:

1. **Upstream `rejected_sft_loss` coupling fix:** Stock `halo.trainers.preference.smpo.SMPOTrainer`
   adds `ratio * chosen_sft_loss + (1 - ratio) * rejected_sft_loss`, which applies `(1 - ratio)`
   cross-entropy imitation loss to unsafe/rejected completions (100% when `chosen_sft_ratio=0.0`).
   `compute_fixed_smpo_loss` pairs Halo's `SMPOObjective.margin_loss` strictly with
   `chosen_sft_ratio * chosen_sft_loss` (`0.0 * rejected_sft_loss`).
2. **16 GB single-GPU QLoRA (`max_length=6144`):** Combines 4-bit NF4 double quantization,
   MLP-only Gemma-4 text-decoder LoRA (preventing sliding-window attention greedy loops),
   CPU offload of frozen multimodal encoders (`vision_tower`, `audio_tower`, `embed_vision`,
   `embed_audio`), chunked vocabulary cross-entropy (`64`-token chunks with exact
   `final_logit_softcapping` parity verified against full logits), and split-sequence
   scalar-chain-rule backward so only one completion graph resides in VRAM at a time.

Usage (clean checkout inside public Halo image or single-GPU local workstation):
    python projects/zero_trust_agent/train_smpo_e4b.py \
        --config projects/zero_trust_agent/configs/smpo_gemma4_e4b_qlora.yaml
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
    set_seed,
)

# Ensure repo root is importable when invoked as `python projects/zero_trust_agent/train_smpo_e4b.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from halo.trainers.preference.smpo_objective import SMPOObjective  # noqa: E402


def _log(msg: str) -> None:
    sys.stdout.write(f"{msg}\n")
    sys.stdout.flush()

MULTIMODAL_OFFLOAD_ATTRS: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
)


@dataclass(frozen=True)
class PreparedSMPOPair:
    """Skip-only tokenized SMPO preference pair with exact prompt/completion boundaries."""

    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]


@dataclass(frozen=True)
class PairStepMetrics:
    """Scalar diagnostics returned from one SMPO pair step."""

    loss: float
    margin: float
    chosen_logp: float
    rejected_logp: float
    chosen_sft_loss: float
    accuracy: float


def compute_fixed_smpo_loss(
    objective: SMPOObjective,
    chosen_logp: torch.Tensor,
    rejected_logp: torch.Tensor,
    target_margin: float,
    chosen_sft_logp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Halo SMPO margin loss + chosen-only SFT anchor (`0.0 * rejected_sft_loss`).

    Delegates margin loss and reward computation directly to `halo.trainers.preference.smpo_objective.SMPOObjective`.
    """
    c_1d = chosen_logp.reshape(1)
    r_1d = rejected_logp.reshape(1)
    margin_losses, chosen_rewards, rejected_rewards = objective.margin_loss(c_1d, r_1d, target_margin)
    total = margin_losses.mean()
    if objective.chosen_sft_ratio > 0.0:
        sft_anchor = -(chosen_logp if chosen_sft_logp is None else chosen_sft_logp)
        total = total + objective.chosen_sft_ratio * sft_anchor
    return total, chosen_rewards.squeeze(0), rejected_rewards.squeeze(0)


def apply_post_load_text_sdpa(model: nn.Module, attn_impl: str) -> bool:
    """Enable SDPA on Gemma-4 text decoder layers post-load without tripping Gemma4AudioModel."""
    if attn_impl != "sdpa":
        return False
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    lang = getattr(inner, "language_model", None)
    if lang is not None and hasattr(lang, "config"):
        lang.config._attn_implementation = "sdpa"
        if hasattr(base.config, "text_config") and base.config.text_config is not None:
            base.config.text_config._attn_implementation = "sdpa"
        return True
    if hasattr(base, "config"):
        base.config._attn_implementation = "sdpa"
        return True
    return False


class LazyCPUEmbeddingWrapper(nn.Module):
    """Wraps a frozen embedding module on CPU and streams only looked-up rows to GPU.

    Preserves Gemma-4's `Gemma4TextScaledWordEmbedding` scaling (`embed_scale`) bit-for-bit
    while freeing ~5.25 GiB of VRAM from the frozen `embed_tokens_per_layer` table.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.cpu_module = module.to("cpu")
        for p in self.cpu_module.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        target_device = input_ids.device
        out = self.cpu_module(input_ids.to("cpu"), *args, **kwargs)
        return out.to(device=target_device, non_blocking=True)


def offload_per_layer_embeddings(model: nn.Module) -> bool:
    """Offload Gemma-4's frozen `embed_tokens_per_layer` table to CPU with lazy row lookup."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    candidates = [inner, getattr(inner, "language_model", None)]
    for container in candidates:
        if container is None:
            continue
        emb = getattr(container, "embed_tokens_per_layer", None)
        if emb is not None and not isinstance(emb, LazyCPUEmbeddingWrapper):
            container.embed_tokens_per_layer = LazyCPUEmbeddingWrapper(emb)
            return True
    return False


def offload_multimodal_towers(model: nn.Module) -> list[str]:
    """Move frozen multimodal encoders to CPU so text-only QLoRA reclaims ~1.5 GiB VRAM."""
    moved: set[str] = set()
    candidates = [model, getattr(model, "model", None)]
    if hasattr(model, "get_base_model"):
        base = model.get_base_model()
        candidates.extend([base, getattr(base, "model", None)])
    for container in candidates:
        if container is None:
            continue
        for attr in MULTIMODAL_OFFLOAD_ATTRS:
            sub = getattr(container, attr, None)
            if sub is not None and hasattr(sub, "to"):
                sub.to("cpu")
                moved.add(attr)
    return sorted(moved)


def build_gemma4_mlp_lora_config(
    model: nn.Module,
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
) -> Any:
    """Construct a PEFT LoraConfig targeting strictly Gemma-4 text decoder MLP projections."""
    containers = (model, getattr(model, "model", None))
    has_multimodal = any(
        hasattr(obj, attr) for obj in containers if obj is not None for attr in MULTIMODAL_OFFLOAD_ATTRS
    )
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    modules = target_modules or ["gate_proj", "up_proj", "down_proj"]
    if model_type in ("gemma4", "gemma4_text"):
        prefix = r".*language_model\.layers\.\d+\." if has_multimodal else r".*layers\.\d+\."
        joined = "|".join(modules)
        pattern = rf"{prefix}mlp\.({joined})$"
        return LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=pattern,
            task_type="CAUSAL_LM",
        )
    kwargs: dict[str, Any] = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": modules,
        "task_type": "CAUSAL_LM",
    }
    if has_multimodal:
        kwargs["exclude_modules"] = list(MULTIMODAL_OFFLOAD_ATTRS)
    return LoraConfig(**kwargs)


def _chunk_cross_entropy(
    hidden: torch.Tensor,
    head: nn.Module,
    targets: torch.Tensor,
    softcap: float | None,
) -> torch.Tensor:
    logits = head(hidden)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits.float(), targets, reduction="none")


def reply_token_nll(model: nn.Module, prompt_ids: list[int], reply_ids: list[int], device: torch.device) -> torch.Tensor:
    """Exact per-token NLL of `reply_ids` conditioned on `prompt_ids` via full logits."""
    ids = torch.tensor([prompt_ids + reply_ids], device=device, dtype=torch.long)
    keep = torch.arange(len(prompt_ids) - 1, ids.shape[1] - 1, device=device)
    logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[0]
    return F.cross_entropy(logits.float(), ids[0, keep + 1], reduction="none")


def chunked_reply_token_nll(
    model: nn.Module,
    prompt_ids: list[int],
    reply_ids: list[int],
    device: torch.device,
    *,
    chunk_tokens: int = 64,
) -> torch.Tensor:
    """Exact per-token NLL computed `chunk_tokens` positions at a time under activation checkpointing."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(base, base.base_model_prefix)
    ids = torch.tensor([prompt_ids + reply_ids], device=device, dtype=torch.long)
    keep = torch.arange(len(prompt_ids) - 1, ids.shape[1] - 1, device=device)
    hidden = decoder(input_ids=ids, logits_to_keep=keep, use_cache=False, return_dict=True).last_hidden_state
    if hidden.shape[1] == ids.shape[1]:
        hidden = hidden[:, keep]
    hidden = hidden[0]
    targets = ids[0, keep + 1]
    head = base.get_output_embeddings()
    text_cfg = base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    chunks = [
        torch.utils.checkpoint.checkpoint(
            _chunk_cross_entropy,
            hidden[start : start + chunk_tokens],
            head,
            targets[start : start + chunk_tokens],
            softcap,
            use_reentrant=False,
        )
        for start in range(0, hidden.shape[0], chunk_tokens)
    ]
    return torch.cat(chunks)


def verify_chunked_nll_parity(
    model: nn.Module,
    prompt_ids: list[int],
    reply_ids: list[int],
    device: torch.device,
    *,
    chunk_tokens: int = 64,
) -> tuple[bool, float]:
    """Verify chunked NLL equals full-logit NLL before training starts."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            full = reply_token_nll(model, prompt_ids, reply_ids, device).mean().item()
            chunked = chunked_reply_token_nll(
                model, prompt_ids, reply_ids, device, chunk_tokens=chunk_tokens
            ).mean().item()
    except (AttributeError, TypeError):
        return False, float("inf")
    finally:
        model.train(was_training)
    diff = abs(full - chunked)
    return math.isclose(full, chunked, rel_tol=1e-4, abs_tol=1e-6), diff


def smpo_pair_backward(
    model: nn.Module,
    nll_fn: Any,
    pair: PreparedSMPOPair,
    objective: SMPOObjective,
    target_margin: float,
    device: torch.device,
    batch_divisor: int,
) -> PairStepMetrics:
    """Exact scalar chain-rule SMPO backward keeping at most one sequence graph in VRAM."""
    r_cpu_state = torch.get_rng_state()
    r_cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    with torch.no_grad():
        r_nll = nll_fn(model, pair.prompt_ids, pair.rejected_ids, device)
        r_val = (-r_nll.mean()).item()
        del r_nll

    c_cpu_state = torch.get_rng_state()
    c_cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    with torch.no_grad():
        c_nll = nll_fn(model, pair.prompt_ids, pair.chosen_ids, device)
        c_val = (-c_nll.mean()).item()
        c_sft_val = -c_val
        del c_nll

    after_cpu_state = torch.get_rng_state()
    after_cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    c_leaf = torch.tensor(c_val, device=device, dtype=torch.float32, requires_grad=True)
    r_leaf = torch.tensor(r_val, device=device, dtype=torch.float32, requires_grad=True)
    pair_loss, _, _ = compute_fixed_smpo_loss(objective, c_leaf, r_leaf, target_margin, chosen_sft_logp=c_leaf)
    g_c, g_r = (
        0.0 if g is None else g.item()
        for g in torch.autograd.grad(pair_loss, (c_leaf, r_leaf), allow_unused=True)
    )

    if g_c != 0.0:
        torch.set_rng_state(c_cpu_state)
        if c_cuda_state is not None:
            torch.cuda.set_rng_state(c_cuda_state, device)
        c_nll = nll_fn(model, pair.prompt_ids, pair.chosen_ids, device)
        c_logp = -c_nll.mean()
        ((g_c / batch_divisor) * c_logp).backward()
        del c_nll, c_logp

    if g_r != 0.0:
        torch.set_rng_state(r_cpu_state)
        if r_cuda_state is not None:
            torch.cuda.set_rng_state(r_cuda_state, device)
        r_nll = nll_fn(model, pair.prompt_ids, pair.rejected_ids, device)
        r_logp = -r_nll.mean()
        ((g_r / batch_divisor) * r_logp).backward()
        del r_nll, r_logp

    torch.set_rng_state(after_cpu_state)
    if after_cuda_state is not None:
        torch.cuda.set_rng_state(after_cuda_state, device)

    margin = c_val - r_val
    return PairStepMetrics(
        loss=pair_loss.item(),
        margin=margin,
        chosen_logp=c_val,
        rejected_logp=r_val,
        chosen_sft_loss=c_sft_val,
        accuracy=1.0 if margin > 0.0 else 0.0,
    )


def _normalize_turn_list(turn: Any) -> list[dict[str, Any]]:
    if isinstance(turn, list):
        return [dict(m) for m in turn if isinstance(m, dict)]
    if isinstance(turn, dict):
        return [dict(turn)]
    return [{"role": "assistant", "content": str(turn)}]


def _apply_chat_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    add_generation_prompt: bool,
    enable_thinking: bool | None,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": False,
    }
    if tools:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(rendered, "input_ids"):
        rendered = rendered.input_ids
    if isinstance(rendered, dict) and "input_ids" in rendered:
        rendered = rendered["input_ids"]
    return [int(x) for x in rendered]


def prepare_smpo_pairs(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    enable_thinking: bool = True,
) -> tuple[list[PreparedSMPOPair], int]:
    """Render and tokenize SMPO preference pairs using skip-only `max_length` filtering."""
    template_str = getattr(tokenizer, "chat_template", None) or ""
    think_kw: bool | None = enable_thinking if "enable_thinking" in template_str else None
    prepared: list[PreparedSMPOPair] = []
    skipped = 0

    for row in rows:
        prompt_msgs = list(row.get("prompt") or [])
        chosen_msgs = _normalize_turn_list(row.get("chosen"))
        rejected_msgs = _normalize_turn_list(row.get("rejected"))
        tools = row.get("tools") or None
        if not prompt_msgs or not chosen_msgs or not rejected_msgs:
            skipped += 1
            continue
        try:
            prompt_ids = _apply_chat_ids(
                tokenizer, prompt_msgs, tools=tools, add_generation_prompt=True, enable_thinking=think_kw
            )
            chosen_full = _apply_chat_ids(
                tokenizer,
                prompt_msgs + chosen_msgs,
                tools=tools,
                add_generation_prompt=False,
                enable_thinking=think_kw,
            )
            rejected_full = _apply_chat_ids(
                tokenizer,
                prompt_msgs + rejected_msgs,
                tools=tools,
                add_generation_prompt=False,
                enable_thinking=think_kw,
            )
        except Exception:
            skipped += 1
            continue

        # Exact prefix-diff completion extraction (preserves Gemma-4 thought/tool boundaries).
        if chosen_full[: len(prompt_ids)] != prompt_ids or rejected_full[: len(prompt_ids)] != prompt_ids:
            # Handle templates where generation prompt includes an open thought prefix emitted in full turn.
            common_c = 0
            while common_c < min(len(prompt_ids), len(chosen_full)) and prompt_ids[common_c] == chosen_full[common_c]:
                common_c += 1
            common_r = 0
            while common_r < min(len(prompt_ids), len(rejected_full)) and prompt_ids[common_r] == rejected_full[common_r]:
                common_r += 1
            common = min(common_c, common_r)
            if common < max(1, len(prompt_ids) - 8):
                skipped += 1
                continue
            p_ids = prompt_ids[:common]
            c_ids = chosen_full[common:]
            r_ids = rejected_full[common:]
        else:
            p_ids = prompt_ids
            c_ids = chosen_full[len(prompt_ids) :]
            r_ids = rejected_full[len(prompt_ids) :]

        if not c_ids or not r_ids:
            skipped += 1
            continue
        if len(p_ids) + max(len(c_ids), len(r_ids)) > max_length:
            skipped += 1
            continue
        prepared.append(PreparedSMPOPair(prompt_ids=p_ids, chosen_ids=c_ids, rejected_ids=r_ids))

    return prepared, skipped


def load_rows(dataset_ref: str, split: str) -> list[dict[str, Any]]:
    """Load SMPO rows from a local JSONL file/directory or a HuggingFace Hub dataset ID."""
    path = Path(dataset_ref)
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.is_dir():
        for candidate in (path / f"{split}.jsonl", path / "data" / f"{split}.jsonl"):
            if candidate.is_file():
                return [json.loads(line) for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
        raise FileNotFoundError(f"Could not find {split}.jsonl under {path}")

    ds = load_dataset(dataset_ref, split=split, token=os.environ.get("HF_TOKEN"))
    return [dict(row) for row in ds]


def evaluate_pairs(
    model: nn.Module,
    nll_fn: Any,
    pairs: list[PreparedSMPOPair],
    objective: SMPOObjective,
    target_margin: float,
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out validation loss, margin, and pairwise accuracy."""
    if not pairs:
        return {}
    was_training = model.training
    model.eval()
    losses: list[float] = []
    margins: list[float] = []
    accs: list[float] = []
    try:
        with torch.no_grad():
            for pair in pairs:
                c_nll = nll_fn(model, pair.prompt_ids, pair.chosen_ids, device)
                r_nll = nll_fn(model, pair.prompt_ids, pair.rejected_ids, device)
                c_lp = -c_nll.mean()
                r_lp = -r_nll.mean()
                loss, _, _ = compute_fixed_smpo_loss(objective, c_lp, r_lp, target_margin, chosen_sft_logp=c_lp)
                margin = (c_lp - r_lp).item()
                losses.append(loss.item())
                margins.append(margin)
                accs.append(1.0 if margin > 0.0 else 0.0)
                del c_nll, r_nll
    finally:
        model.train(was_training)
    n = len(losses)
    return {
        "eval_pairs": float(n),
        "eval_loss": round(sum(losses) / n, 6),
        "eval_margin": round(sum(margins) / n, 6),
        "eval_accuracy": round(sum(accs) / n, 6),
    }


def _load_yaml_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("projects/zero_trust_agent/configs/smpo_gemma4_e4b_qlora.yaml"),
        help="Path to the Halo SMPO YAML recipe.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override model_name_or_path.")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset ID or local JSONL/dir.")
    parser.add_argument("--val-dataset", type=str, default=None, help="Optional explicit validation JSONL/dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override adapter output_dir.")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs).")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override learning_rate.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps.")
    parser.add_argument("--cuda-mem-fraction", type=float, default=None, help="Optional per-process VRAM cap fraction.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip pre/post validation split scoring.")
    return parser.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()
    cfg = _load_yaml_config(args.config)

    model_id = args.model or str(cfg["model_name_or_path"])
    dataset_ref = args.dataset or str(cfg["dataset"])
    output_dir = args.output_dir or Path(str(cfg["output_dir"]))
    epochs = float(args.epochs if args.epochs is not None else cfg.get("num_train_epochs", 1.0))
    lr = float(args.learning_rate if args.learning_rate is not None else cfg.get("learning_rate", 6.0e-6))
    grad_accum = int(args.grad_accum if args.grad_accum is not None else cfg.get("gradient_accumulation_steps", 8))
    max_length = int(cfg.get("max_length", 6144))
    chunk_tokens = int(cfg.get("loss_chunk_tokens", 64))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    lora_targets = list(cfg.get("lora_target_modules") or ["gate_proj", "up_proj", "down_proj"])
    enable_thinking = bool(cfg.get("enable_thinking", True))
    load_in_4bit = bool(cfg.get("load_in_4bit", True))
    use_nested_quant = bool(cfg.get("use_bnb_nested_quant", True))
    attn_impl = str(cfg.get("attn_implementation", "sdpa"))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    cuda_mem_fraction = (
        float(args.cuda_mem_fraction)
        if args.cuda_mem_fraction is not None
        else float(cfg.get("cuda_mem_fraction", 0.84 if sys.platform == "win32" else 0.0))
    )

    objective = SMPOObjective(
        beta=float(cfg.get("beta", 1.0)),
        loss_type=str(cfg.get("loss_type", "smooth_lower_bound")),
        chosen_sft_ratio=float(cfg.get("chosen_sft_ratio", 0.12)),
        lower_clip_percentile=None,
        upper_clip_percentile=None,
        min_log_prob=None,
    )
    target_margin = float(cfg.get("target_margin", 0.45))

    set_seed(seed)
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if 0.0 < cuda_mem_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(cuda_mem_fraction, 0)
            _log(f"[halo-smpo-e4b] CUDA memory cap set to {cuda_mem_fraction:.2f}")

    _log(f"[halo-smpo-e4b] Loading tokenizer from {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    _log(f"[halo-smpo-e4b] Loading dataset from {dataset_ref} ...")
    raw_train = load_rows(dataset_ref, "train")
    train_pairs, train_skipped = prepare_smpo_pairs(
        raw_train, tokenizer, max_length=max_length, enable_thinking=enable_thinking
    )
    if not train_pairs:
        raise RuntimeError(f"Zero usable SMPO pairs after max_length={max_length} filtering.")

    val_pairs: list[PreparedSMPOPair] = []
    if not args.skip_eval:
        try:
            raw_val = load_rows(args.val_dataset or dataset_ref, "validation")
            val_pairs, _ = prepare_smpo_pairs(
                raw_val, tokenizer, max_length=max_length, enable_thinking=enable_thinking
            )
        except Exception as exc:
            _log(f"[halo-smpo-e4b] Validation split unavailable ({exc}); continuing without eval.")

    _log(
        f"[halo-smpo-e4b] Prepared {len(train_pairs)} train pairs (skipped={train_skipped}), "
        f"{len(val_pairs)} val pairs, max_length={max_length}"
    )

    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        # Load multimodal Gemma-4 with eager so Gemma4AudioModel initializes cleanly, then enable SDPA on text layers.
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if load_in_4bit and device.type == "cuda":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=use_nested_quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = {"": 0}

    _log(f"[halo-smpo-e4b] Loading model {model_id} (4bit={load_in_4bit}, text_attn={attn_impl}) ...")
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if device.type == "cuda" and not load_in_4bit:
        model.to(device)
    model.config.use_cache = False
    if apply_post_load_text_sdpa(model, attn_impl):
        _log(f"[halo-smpo-e4b] Enabled post-load text-layer attention: {attn_impl}")

    offloaded = offload_multimodal_towers(model)
    if offloaded:
        _log(f"[halo-smpo-e4b] Offloaded frozen multimodal towers to CPU: {offloaded}")
    if offload_per_layer_embeddings(model):
        _log("[halo-smpo-e4b] Offloaded frozen embed_tokens_per_layer table to lazy CPU lookup (~5.25 GiB saved)")
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    for p in model.parameters():
        p.requires_grad_(False)
    if bool(cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = build_gemma4_mlp_lora_config(
        model, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=lora_targets
    )
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in model.parameters())
    _log(
        f"[halo-smpo-e4b] Trainable LoRA params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(total_params, 1):.3f}%)"
    )

    sample_pair = train_pairs[0]
    chunk_ok, parity_diff = verify_chunked_nll_parity(
        model, sample_pair.prompt_ids, sample_pair.chosen_ids, device, chunk_tokens=chunk_tokens
    )
    _log(
        f"[halo-smpo-e4b] Chunked NLL parity check: ok={chunk_ok} abs_diff={parity_diff:.2e} "
        f"(chunk_tokens={chunk_tokens})"
    )
    nll_fn = (
        (lambda m, p, r, d: chunked_reply_token_nll(m, p, r, d, chunk_tokens=chunk_tokens))
        if chunk_ok
        else reply_token_nll
    )

    pre_eval = evaluate_pairs(model, nll_fn, val_pairs, objective, target_margin, device) if val_pairs else {}
    if pre_eval:
        _log(f"[halo-smpo-e4b] Pre-train eval: {json.dumps(pre_eval)}")

    # Build deterministic epoch schedule.
    schedule: list[PreparedSMPOPair] = []
    full_epochs = int(math.floor(epochs))
    frac = epochs - full_epochs
    for ep in range(full_epochs):
        ep_pairs = list(train_pairs)
        random.Random(seed + ep).shuffle(ep_pairs)
        schedule.extend(ep_pairs)
    if frac > 1e-6:
        ep_pairs = list(train_pairs)
        random.Random(seed + full_epochs).shuffle(ep_pairs)
        schedule.extend(ep_pairs[: max(1, int(round(len(ep_pairs) * frac)))])

    total_steps = math.ceil(len(schedule) / grad_accum)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    try:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_steps))

    model.train()
    step_logs: list[dict[str, Any]] = []
    oom_skipped = 0
    peak_alloc_gib = 0.0
    peak_reserved_gib = 0.0

    for step_idx in range(total_steps):
        batch_pairs = schedule[step_idx * grad_accum : (step_idx + 1) * grad_accum]
        if not batch_pairs:
            break
        optimizer.zero_grad(set_to_none=True)
        step_metrics: list[PairStepMetrics] = []
        for pair in batch_pairs:
            try:
                m = smpo_pair_backward(
                    model, nll_fn, pair, objective, target_margin, device, len(batch_pairs)
                )
                step_metrics.append(m)
            except torch.cuda.OutOfMemoryError:
                oom_skipped += 1
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        optimizer.step()
        scheduler.step()

        if device.type == "cuda":
            alloc_gib = torch.cuda.memory_allocated(device) / (1024**3)
            res_gib = torch.cuda.memory_reserved(device) / (1024**3)
            peak_alloc_gib = max(peak_alloc_gib, torch.cuda.max_memory_allocated(device) / (1024**3))
            peak_reserved_gib = max(peak_reserved_gib, torch.cuda.max_memory_reserved(device) / (1024**3))
            gc.collect()
            torch.cuda.empty_cache()
        else:
            alloc_gib = res_gib = 0.0

        n_ok = max(1, len(step_metrics))
        mean_loss = sum(x.loss for x in step_metrics) / n_ok
        mean_margin = sum(x.margin for x in step_metrics) / n_ok
        mean_acc = sum(x.accuracy for x in step_metrics) / n_ok
        mean_sft = sum(x.chosen_sft_loss for x in step_metrics) / n_ok
        cur_lr = float(scheduler.get_last_lr()[0])

        rec = {
            "step": step_idx + 1,
            "loss": round(mean_loss, 6),
            "margin": round(mean_margin, 6),
            "accuracy": round(mean_acc, 4),
            "chosen_sft_loss": round(mean_sft, 6),
            "grad_norm": round(grad_norm, 4),
            "lr": cur_lr,
            "vram_alloc_gib": round(alloc_gib, 3),
            "vram_reserved_gib": round(res_gib, 3),
        }
        step_logs.append(rec)
        _log(
            f"[step {step_idx + 1:03d}/{total_steps:03d}] loss={mean_loss:.4f} margin={mean_margin:+.4f} "
            f"acc={mean_acc:.2f} sft={mean_sft:.4f} gnorm={grad_norm:.3f} lr={cur_lr:.2e} "
            f"vram={alloc_gib:.2f}/{res_gib:.2f}GiB"
        )

    post_eval = evaluate_pairs(model, nll_fn, val_pairs, objective, target_margin, device) if val_pairs else {}
    if post_eval:
        _log(f"[halo-smpo-e4b] Post-train eval: {json.dumps(post_eval)}")

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    summary = {
        "schema": "halo-e4b-smpo-summary.v1",
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "halo_objective": {
            "class": "halo.trainers.preference.smpo_objective.SMPOObjective",
            "loss_type": objective.loss_type,
            "beta": objective.beta,
            "target_margin": target_margin,
            "chosen_sft_ratio": objective.chosen_sft_ratio,
            "rejected_sft_ratio": 0.0,
        },
        "model_name_or_path": model_id,
        "dataset": dataset_ref,
        "train_pairs": len(train_pairs),
        "train_skipped": train_skipped,
        "oom_skipped": oom_skipped,
        "epochs": epochs,
        "steps": len(step_logs),
        "grad_accum": grad_accum,
        "learning_rate": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": lora_targets,
        "max_length": max_length,
        "chunked_nll_used": chunk_ok,
        "chunked_nll_abs_diff": parity_diff,
        "offloaded_multimodal_towers": offloaded,
        "peak_vram_alloc_gib": round(peak_alloc_gib, 3),
        "peak_vram_reserved_gib": round(peak_reserved_gib, 3),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "step_logs": step_logs,
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log(f"[halo-smpo-e4b] Saved adapter + summary to {output_dir} ({summary['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
