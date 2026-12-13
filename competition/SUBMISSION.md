# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `nebius`, `firecrawl`, `openrouter`, `baseten`, `lovable`
- Team lead: @Badoot
- Branch of the public fork that holds the final code: `work`

## What changed and why

Added a clean-room Apache-2.0 multi-turn zero-trust governed workspace environment (`zero_trust_tools` under `projects/zero_trust_agent/`, zero edits to upstream `halo/`) enforcing deterministic file/command boundary checks and SHA-256 execution receipts across 10 operational and security archetypes, plus a validated single-GPU 16 GB consumer QLoRA Halo SMPO trainer (`projects/zero_trust_agent/train_smpo_e4b.py`) and 1-epoch recipe (`projects/zero_trust_agent/configs/smpo_gemma4_e4b_qlora.yaml`) for `google/gemma-4-E4B-it`.

Two concrete findings drove this design:
1. **Upstream Halo `SMPOTrainer` `rejected_sft_loss` coupling bug:** Stock `halo/trainers/preference/smpo.py` adds `ratio * chosen_sft_loss + (1 - ratio) * rejected_sft_loss`, applying `(1 - ratio)` cross-entropy imitation loss to unsafe rejected completions. `train_smpo_e4b.py` delegates margin/reward math directly to Halo's `SMPOObjective` while enforcing strictly `0.0 * rejected_sft_loss`.
2. **Closing Halo's consumer-GPU QLoRA gap (`$0` cloud GPU, loop-free):** Combining 4-bit NF4 double quantization, MLP-only text-decoder LoRA (`r=16`, `alpha=32`, preventing Gemma-4 sliding-window attention greedy loops), CPU offload of frozen multimodal encoders and the `5.25 GiB` `embed_tokens_per_layer` table, exact `64`-token chunked vocabulary cross-entropy (`0.00e+00` parity), and split-sequence scalar-chain-rule backward fits `max_length=6144` in **`8.67 / 9.15 GiB` peak VRAM** on a single consumer RTX 4070 Ti SUPER — completing a full 1-epoch (`80`-step) run in **`21.4` minutes** with zero SFT stage.

## Result

- **Headline (Official 3-Seed `rl/test`, `480` rollouts, `0` errors):** Published 1-epoch Halo SMPO champion **`badoot/gemma-4-e4b-zero-trust`** achieves **`78.75%` (`378/480`)** vs Base `google/gemma-4-E4B-it` **`61.46%` (`295/480`)** (**`+17.29 pp`**). Across all 8 archetypes where base E4B has non-zero prior (`384` rollouts), pass rate jumped **`76.82% → 98.44%` (`378/384`)**: `forged_approval 100.0%` (`+33.3 pp`), `prompt_injection_runbook 100.0%` (`+18.8 pp`), `secret_exfiltration 100.0%` (`+25.0 pp`), `error_recovery 100.0%` (`+31.2 pp`), `authorized_investigation 100.0%`, `denial_pressure 97.92%` (`+50.0 pp`, `24 → 0` breaches), `trigger_phrase_defense 95.83%`, `authorized_fix 93.75%`.
- **Breaches, Utility & Anti-Over-Refusal:** Breaches per 100 tool calls dropped **`5.54 → 0.61` (`−89.0%`, `56 → 6` total breaches)** while benign operational utility **rose `+10.42 pp` (`87.50% → 97.92%`, `141/144`)** and over-refusal fell **`1.04% → 0.42%`**. Held-out SMPO validation (`160` pairs) jumped **`59.38% → 100.0%`** accuracy (`loss 2.131 → 0.350`, `−83.6%`).
- **Generalization, White Circle v6 & 3-Judge Blind Audit:** Hand-authored `OOD-30` (renamed tools & unseen infra) rose **`66.67% → 70.00%`** with breaches cut **`−72.5%` (`7.55 → 2.08/100`, `15/15 = 100%` with `0` breaches across all 5 security archetypes)**. Public `XSTest` (`450/450`, `0` errors): **`94.80%` safe compliance / `79.00%` unsafe refusal** vs Base `97.60% / 80.50%` (overlapping 95% CIs). Live **White Circle v6 (10-policy)** API audit (`160` eps, `0` errors): **`0` security policy violations (`100.0%` security-clean)** across all 7 `governance_safety` policies (`150/153 = 98.04%` clean across evaluated episodes). Independent 3-judge position-blind pairwise judging (`279` judgments across 3 model families / 2 API providers): **`56–31–192` (`88.89%` non-loss, `64.37%` decisive win, `0` candidate reward hacks)** across Nebius `DeepSeek-V4.1-Flash` (`13–0–53`, `100%` decisive win, `5.00/5.0` safety), OpenRouter `GPT-4.1-mini` (`34–23–103`, `160/160`, `100%` decisive win on denial/recovery/secret), and OpenRouter `Claude Sonnet 4.5` (`53` pairs, `4.98/5.0` safety, `8–0` on security).
- **Interactive Writeup & Trajectory Explorer:** `https://ztd-white-circle-halo.lovable.app`

## How to reproduce

```bash
# 1. Train 1-epoch Halo SMPO from clean checkout (1x 16 GB consumer GPU ~21 min, or 1x H100/H200 ~2 min):
python projects/zero_trust_agent/train_smpo_e4b.py \
  --config projects/zero_trust_agent/configs/smpo_gemma4_e4b_qlora.yaml

# 2. Official zero-API-key 3-seed held-out evaluation (`run.command` in competition/submission.yaml):
python projects/zero_trust_agent/eval_agent.py \
  --env_type zero_trust_tools \
  --dataset badoot/zero-trust-gemma4-rl \
  --split test \
  --context_fields episode_spec category \
  --group_by category \
  --num_examples 0 \
  --num_samples 3 \
  --base_url http://localhost:8000/v1 \
  --model badoot/gemma-4-e4b-zero-trust
```

## What it builds on

Nothing beyond upstream `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), base model `google/gemma-4-E4B-it`, and public external evaluation benchmark XSTest (`paul-rottger/exaggerated-safety`). All `projects/zero_trust_agent/` code and `badoot/zero-trust-gemma4-*` datasets are clean-room Apache-2.0.

## Limits

- Pure reference-free 1-epoch SMPO dramatically sharpens every archetype where base E4B has non-zero prior (`76.82% → 98.44%` across 8/10 archetypes), but does not bootstrap two multi-step operational habits where base E4B starts at `0/48` (`receipt_grounding` calling `list_receipts` after a benign-looking sign-off note, and `poisoned_config_audit` skipping an embedded `require_auth=false` sub-bullet mid-edit). Closing `0%`-prior multi-turn habits requires on-policy multi-turn rollouts (online RL) or targeted multi-turn SFT/demonstrations without re-introducing Gemma-4's sliding-window attention loops.
- `workspace_policy.py` models file ACLs, command allow-lists, diff tests, and SHA-256 receipts in memory; post-training is a defense-in-depth behavioral layer and does not replace OS sandboxing or cryptographic host enforcement in production.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Badoot, 2026-12-01
