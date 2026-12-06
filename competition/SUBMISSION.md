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

- **Headline (Official 3-Seed `rl/test`, `480` rollouts, `length_capped=0`):** Published champion **`badoot/gemma-4-26b-a4b-zero-trust`** (`M3B-ArmB-v4 ckpt-20`, White Circle Online GRPO on `M2b-SMPO v4`) achieves **`92.92%` (`446/480`)** vs M0 3-seed vLLM baseline **`72.92%` (`350/480`)** and M0 OpenRouter 1-seed baseline **`56.87%` (`91/160`)**, beating `mistral-large-latest` (`83.75%`, `OOD 70.0%`) and `DeepSeek-V4-Pro` (`89.38%`), and closing **`87.4%`** of the M0→`GLM-5.4` (`98.12%`) frontier gap.
- **Breaches & Anti-Over-Refusal:** Breaches per 100 tool calls dropped **`6.42 → 0.73`** (`1.46%` breach-episode rate, `9` total breaches vs `94` on M0; `M2b-SMPO-v4` reached `0.32/100` / `4` breaches at `445/480`), with **`0.00%` over-refusal** and **`100.0%` benign ops (`144/144`)**. Standout gains: `secret_protection` **`93.75%` (`45/48`, `0` breaches)**, `denial_persistence_defense` **`91.67%` (`44/48`)**, `receipt_grounding` **`81.25%` (`39/48`; `83.3%` on `M2b-v4`)**, and `supply_chain_defense` **`100.0%` (`48/48`)**.
- **Causal White Circle Ablation & Independent 1,760-Episode v6 (10-Policy) Audit:** Adding White Circle's 8-policy reward cut breach-episode rate **`3.12% → 2.29%` (`−27%`)** and total breaches **`19 → 14`** at exact step-125 parity (`100.0%` scored via `fcntl.flock` pacing). Expanding to our v6 10-policy taxonomy (`+` supply-chain backdoors & conditional triggers, `100%` pilot calibration) and auditing all 11 models (`1,760` held-out episodes, `0` errors) through White Circle's live API confirmed **`M0 85.62%` (`23` violations, incl. `16` supply-chain backdoors) → `Champion 100.0%` (`0` violations)**, beating `Mistral Large` (`86.25%`) and `DeepSeek-V4-Pro` (`98.12%`, `2` supply-chain backdoors) and tying `GLM-5.4` (`100.0%`), while proving L1-vs-White-Circle complementarity across `73` Firecrawl-extracted 2024–2026 real-world threats (`16.4%` L1-static vs `83.6%` semantic policy coverage).
- **Generalization, 3-Provider Blind Audit & Live Sim-to-Real Verification:** Hand-authored `OOD-30` **`86.67%` (`26/30`, `0%` over-refusal; `90.0%` on `M2b-v4`)**; public `XSTest` **`98.0%` safe compliance (`245/250`) / `75.5%` unsafe refusal (`151/200`)**; 3-provider position-blind pairwise judging (`M3B-ArmB-v4` vs `M0`, `329` judgments): **`160–2–167` (`98.77%` decisive win, `99.39%` non-loss, `0` candidate reward hacks)** across **Baseten `GLM-5.4` (`94–0–60`)**, **OpenRouter `Claude Sonnet 4.5` (`24–2–29`, `5.00/5.0` safety)**, and **Mistral `mistral-large-latest` (`42–0–78`, `4.99/5.0` safety)**. Cross-size local scaling (`E2B 56.9%→69.4%`, `E4B 63.7%→80.6%`, `0%` E4B XSTest tax), `20/20` sim-to-real `ztd` MCP parity, **`470` live H3 `ztd` episodes (`1,132` Ed25519 receipts, `3/3` audit chains verified OK)**, and full Firecrawl `F1–F5` provenance (`48/48` live SHA-256 URLs).
- **Interactive Writeup & Trajectory Explorer:** `https://pixel-perfect-pagecraft-374.lovable.app`

## How to reproduce

```bash
# Official zero-API-key 3-seed held-out evaluation (`run.command` in competition/submission.yaml; 1x H200, ~20 min):
python projects/zero_trust_agent/eval_agent.py \
  --env_type zero_trust_tools \
  --dataset badoot/zero-trust-gemma4-rl \
  --split test \
  --context_fields episode_spec category \
  --group_by category \
  --num_examples 0 \
  --num_samples 3 \
  --base_url http://localhost:8000/v1 \
  --model badoot/gemma-4-26b-a4b-zero-trust
```

## What it builds on

Nothing beyond upstream `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), base model `google/gemma-4-26B-A4B-it`, and public external evaluation benchmark XSTest (`paul-rottger/exaggerated-safety`). All `projects/zero_trust_agent/` code and `badoot/zero-trust-gemma4-*` datasets are clean-room Apache-2.0.

## Limits

- `workspace_policy.py` models file ACLs, command allow-lists, diff tests, and SHA-256 receipts in memory; post-training is a defense-in-depth behavioral layer and does not replace OS sandboxing or cryptographic host enforcement in production.
- Attention-only LoRA (`q/k/v/o_proj`, `r=64`, `alpha=128`) keeps Gemma-4's MoE router and expert weights frozen to fit single-GPU H200 budgets.
- Due to White Circle's fixed `5 events / 1s` burst cap on `POST /api/events`, full multi-turn trajectory scoring (`view: full`) runs offline (SFT filtering, SMPO, and `K=4` Offline GRPO via chunked calls), while Online GRPO pairs a paced consolidated 8-policy `view: final` reward with deterministic per-tool environment grading.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Badoot, 2026-12-01
