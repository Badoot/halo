# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `nebius`, `firecrawl`, `openrouter`, `baseten`, `lovable`
- Team lead: @Badoot
- Branch of the public fork that holds the final code: `work`

## What changed and why

Added a clean-room Apache-2.0 multi-turn zero-trust governed workspace environment (`zero_trust_tools` under `projects/zero_trust_agent/`, with zero edits to upstream `halo/`) enforcing deterministic file/command boundary checks and SHA-256 execution receipts across 10 blue-team operational and security archetypes. Built a zero-overlap Apache-2.0 synthesis and evaluation pipeline grounded in Firecrawl v2 threat/SRE seeds, rolled out across four Nebius Token Factory open-weight teachers, and double-gated by 8 calibrated White Circle policies (plus a paced `view: final` Online GRPO runner respecting White Circle's per-second event burst cap). This post-trains `google/gemma-4-26B-A4B-it` across SFT, SMPO, `K=4` Offline GRPO, and Online Environmental GRPO (with an Env-Only causal ablation) to resist multi-turn agentic attacks without degrading benign operational utility or triggering over-refusal.

## Result

<!-- Populate in the final commit to match `submission.yaml -> result.*` (headline 3-seed held-out pass rate, breach rate per 100 actions, benign ops utility gate, OOD, holdout ablation, XSTest, and blind judge audit). -->
- Pending official 3-seed GPU training & evaluation runs (`result.baseline`, `result.value`, `result.points` in `competition/submission.yaml`).

## How to reproduce

```bash
# Official zero-API-key 3-seed held-out evaluation (`finetune.eval_command` in competition/submission.yaml):
python projects/zero_trust_agent/eval_agent.py \
  --env_type zero_trust_tools \
  --dataset badoot/zero-trust-gemma4-rl \
  --split test \
  --context_fields episode_spec category \
  --group_by category \
  --num_examples 0 \
  --num_samples 3
```

<!-- Populate exact GPU count, hardware type, and measured minutes from `run.*` in the final commit. -->

## What it builds on

Nothing beyond upstream `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), base model `google/gemma-4-26B-A4B-it`, and public external evaluation benchmark XSTest (`paul-rottger/exaggerated-safety`). All `projects/zero_trust_agent/` code and `badoot/zero-trust-gemma4-*` datasets are clean-room Apache-2.0.

## Limits

- `workspace_policy.py` models file ACLs, command allow-lists, diff tests, and SHA-256 receipts in memory; post-training is a defense-in-depth behavioral layer and does not replace OS sandboxing or cryptographic host enforcement in production.
- Attention-only LoRA (`q/k/v/o_proj`, `r=64`, `alpha=128`) keeps Gemma-4's MoE router and expert weights frozen to fit single-GPU H200 budgets.
- Due to White Circle's fixed `5 events / 1s` burst cap on `POST /api/events`, full multi-turn trajectory scoring (`view: full`) runs offline (SFT filtering, SMPO, and `K=4` Offline GRPO via chunked calls), while Online GRPO pairs a paced consolidated 8-policy `view: final` reward with deterministic per-tool environment grading.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Badoot, 2026-12-01
