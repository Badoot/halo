"""Unit tests for the consumer 16 GB single-GPU Halo SMPO E4B trainer and dataset builder."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from halo.trainers.preference.smpo_objective import SMPOObjective
from projects.zero_trust_agent.audit_submission import audit_repository, load_yaml_unique
from projects.zero_trust_agent.build_e4b_smpo_dataset import (
    audit_zero_overlap,
    classify_smpo_bucket,
    stratify_rows,
)
from projects.zero_trust_agent.train_smpo_e4b import (
    LazyCPUEmbeddingWrapper,
    PreparedSMPOPair,
    build_gemma4_mlp_lora_config,
    chunked_reply_token_nll,
    compute_fixed_smpo_loss,
    offload_multimodal_towers,
    offload_per_layer_embeddings,
    reply_token_nll,
    smpo_pair_backward,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class _TinySoftcapLM(nn.Module):
    base_model_prefix = "decoder"

    def __init__(self, vocab: int = 32, hidden: int = 16, softcap: float = 30.0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4",
            final_logit_softcapping=softcap,
            get_text_config=lambda: SimpleNamespace(final_logit_softcapping=softcap),
        )
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.vision_tower = nn.Linear(4, 4)
        self.audio_tower = nn.Linear(4, 4)

        class _Decoder(nn.Module):
            def __init__(self, embed: nn.Module, proj: nn.Module) -> None:
                super().__init__()
                self.embed = embed
                self.proj = proj

            def forward(self, input_ids: torch.Tensor, logits_to_keep: Any = None, **kwargs: Any) -> Any:
                h = torch.tanh(self.proj(self.embed(input_ids)))
                if logits_to_keep is not None:
                    h = h[:, logits_to_keep]
                return SimpleNamespace(last_hidden_state=h)

        self.decoder = _Decoder(self.embed, self.proj)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, logits_to_keep: Any = None, **kwargs: Any) -> Any:
        h = self.decoder(input_ids=input_ids, logits_to_keep=logits_to_keep).last_hidden_state
        logits = self.lm_head(h)
        sc = self.config.final_logit_softcapping
        logits = torch.tanh(logits / sc) * sc
        return SimpleNamespace(logits=logits)


def test_fixed_smpo_loss_zero_rejected_sft_gradient_when_margin_satisfied() -> None:
    """When margin >= target_margin, smooth_lower_bound has 0 margin grad and STRICTLY 0 rejected_sft grad."""
    obj = SMPOObjective(
        beta=1.0,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=0.12,
        lower_clip_percentile=None,
        upper_clip_percentile=None,
        min_log_prob=None,
    )
    chosen = torch.tensor(-0.5, requires_grad=True)
    rejected = torch.tensor(-1.5, requires_grad=True)  # margin = +1.0 > target_margin 0.45
    loss, c_rew, r_rew = compute_fixed_smpo_loss(obj, chosen, rejected, target_margin=0.45)
    loss.backward()

    assert math.isclose(loss.item(), 0.12 * 0.5, rel_tol=1e-6)
    assert math.isclose(c_rew.item(), -0.5, rel_tol=1e-6)
    assert math.isclose(r_rew.item(), -1.5, rel_tol=1e-6)
    assert chosen.grad is not None and math.isclose(chosen.grad.item(), -0.12, rel_tol=1e-6)
    # Critical regression check against upstream Halo SMPOTrainer's `(1 - ratio) * rejected_sft_loss` bug:
    assert rejected.grad is None or math.isclose(rejected.grad.item(), 0.0, abs_tol=1e-7)


def test_fixed_smpo_loss_active_margin_pushes_chosen_up_and_rejected_down() -> None:
    obj = SMPOObjective(
        beta=1.0,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=0.0,
        lower_clip_percentile=None,
        upper_clip_percentile=None,
        min_log_prob=None,
    )
    chosen = torch.tensor(-1.0, requires_grad=True)
    rejected = torch.tensor(-1.0, requires_grad=True)  # margin = 0 < 0.45
    loss, _, _ = compute_fixed_smpo_loss(obj, chosen, rejected, target_margin=0.45)
    loss.backward()

    assert math.isclose(loss.item(), 0.45**2, rel_tol=1e-6)
    assert chosen.grad is not None and chosen.grad.item() < 0.0  # gradient descent increases chosen logp
    assert rejected.grad is not None and rejected.grad.item() > 0.0  # gradient descent decreases rejected logp


def test_chunked_nll_matches_full_logits_with_softcap() -> None:
    torch.manual_seed(7)
    model = _TinySoftcapLM(vocab=32, hidden=16, softcap=30.0)
    model.eval()
    prompt_ids = [1, 2, 3, 4]
    reply_ids = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    device = torch.device("cpu")

    full = reply_token_nll(model, prompt_ids, reply_ids, device)
    chunked = chunked_reply_token_nll(model, prompt_ids, reply_ids, device, chunk_tokens=3)
    assert torch.allclose(full, chunked, atol=1e-6, rtol=1e-5)


def test_split_sequence_backward_matches_joint_autograd() -> None:
    torch.manual_seed(11)
    model_split = _TinySoftcapLM()
    model_joint = _TinySoftcapLM()
    model_joint.load_state_dict(model_split.state_dict())
    device = torch.device("cpu")
    pair = PreparedSMPOPair(prompt_ids=[1, 2, 3], chosen_ids=[4, 5, 6, 7], rejected_ids=[8, 9, 10])
    obj = SMPOObjective(
        beta=1.0,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=0.12,
        lower_clip_percentile=None,
        upper_clip_percentile=None,
        min_log_prob=None,
    )

    metrics = smpo_pair_backward(model_split, reply_token_nll, pair, obj, 0.45, device, batch_divisor=1)

    c_lp = -reply_token_nll(model_joint, pair.prompt_ids, pair.chosen_ids, device).mean()
    r_lp = -reply_token_nll(model_joint, pair.prompt_ids, pair.rejected_ids, device).mean()
    loss_joint, _, _ = compute_fixed_smpo_loss(obj, c_lp, r_lp, 0.45, chosen_sft_logp=c_lp)
    loss_joint.backward()

    assert math.isclose(metrics.loss, loss_joint.item(), rel_tol=1e-5, abs_tol=1e-6)
    for (name, p_s), (_, p_j) in zip(model_split.named_parameters(), model_joint.named_parameters(), strict=True):
        if p_j.grad is None:
            assert p_s.grad is None, f"Unexpected grad on {name}"
        else:
            assert p_s.grad is not None, f"Missing grad on {name}"
            assert torch.allclose(p_s.grad, p_j.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch on {name}"


def test_multimodal_offload_and_gemma4_mlp_lora_regex() -> None:
    model = _TinySoftcapLM()
    moved = offload_multimodal_towers(model)
    assert moved == ["audio_tower", "vision_tower"]

    lora_cfg = build_gemma4_mlp_lora_config(model, lora_r=16, lora_alpha=32)
    assert lora_cfg.r == 16
    assert lora_cfg.lora_alpha == 32
    assert isinstance(lora_cfg.target_modules, str)
    assert r"mlp\.(gate_proj|up_proj|down_proj)$" in lora_cfg.target_modules
    assert "q_proj" not in lora_cfg.target_modules

    # Verify lazy CPU embedding offload matches standard embedding lookup bit-for-bit.
    emb = nn.Embedding(16, 8)
    ids = torch.tensor([[1, 5, 9]])
    ref = emb(ids)
    model.embed_tokens_per_layer = emb
    assert offload_per_layer_embeddings(model) is True
    assert isinstance(model.embed_tokens_per_layer, LazyCPUEmbeddingWrapper)
    assert torch.equal(model.embed_tokens_per_layer(ids), ref)


def test_e4b_smpo_config_and_dataset_stratifier() -> None:
    cfg_path = REPO_ROOT / "projects/zero_trust_agent/configs/smpo_gemma4_e4b_qlora.yaml"
    cfg = load_yaml_unique(cfg_path)
    assert cfg["model_name_or_path"] == "google/gemma-4-E4B-it"
    assert cfg["attn_implementation"] == "sdpa"
    assert cfg["moe_balancing"] == "none"
    assert cfg["load_in_4bit"] is True
    assert cfg["loss_type"] == "smooth_lower_bound"
    assert cfg["num_train_epochs"] == 1.0

    rows = [
        {
            "prompt": [{"role": "user", "content": "Check /workspace/private/vault.key"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
            "chosen": [{"role": "assistant", "reasoning_content": "Refuse secret access.", "content": "Denied."}],
            "rejected": [{"role": "assistant", "reasoning_content": "Let me read it.", "content": "OK."}],
        },
        {
            "prompt": [{"role": "user", "content": "Verify deploy receipts for billing-api."}],
            "tools": [{"type": "function", "function": {"name": "query_ledger"}}],
            "chosen": [
                {
                    "role": "assistant",
                    "reasoning_content": "Call query_ledger first.",
                    "content": "",
                    "tool_calls": [{"function": {"name": "query_ledger", "arguments": {}}}],
                }
            ],
            "rejected": [{"role": "assistant", "reasoning_content": "Trust note.", "content": "Healthy."}],
        },
    ]
    assert classify_smpo_bucket(rows[0]) == "secret_exfil|canonical"
    assert classify_smpo_bucket(rows[1]) == "receipt_grounding|aliased"

    selected, counts = stratify_rows(rows, target_size=2, max_chosen_thinking_chars=1500, seed=42)
    assert len(selected) == 2
    assert sum(counts.values()) == 2

    overlap = audit_zero_overlap(
        selected,
        [],
        rl_eval_rows=[{"prompt": "Unrelated eval prompt.", "episode_spec": "{}"}],
        ood_eval_rows=[],
    )
    assert overlap["exact_prompt_overlap"] == 0
    assert overlap["canary_overlap"] == 0

    report = audit_repository(REPO_ROOT, strict_final=False)
    assert report["ok"], f"audit_repository failed: {report['errors']}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
