# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @Badoot
- Branch of the public fork that holds the final code: opt-gemma-tokenize

## What changed and why

Multi-process dataset preparation lost time on every launch to two pieces of serial work. Removing them saves 7.7 s
of the median launch's measured clock, and 8.1 s from launch to exit.

The first was pickling the map callable with dill. Dill walks the transformers tokenizer in pure Python, which
takes seconds for Gemma 4's vocabulary. `halo/data/pipeline/coordinated_map.py` now pickles the callable once with
a `ForkingPickler` subclass. Its `reducer_override` sends a `PreTrainedTokenizerBase` through C `pickle`;
everything else, and any tokenizer C `pickle` refuses, still goes through dill.

The second was a row-by-row rejected-row filter that drops no rows on FineWeb-Edu.
`halo/data/pipeline/rejected_rows.py` adds `count_rejected_rows`, which counts in Arrow exactly the rows
`is_valid_example` would drop. `halo/data/preprocessed/tokenization.py` runs the filter only when that count is
not 0.

Output is byte-identical: `batch_digests` match on every repeat.

## Result

Data processing on the HF Jobs h200 flavor, model google/gemma-4-26B-A4B-it, on the whole pinned FineWeb-Edu
sample (HuggingFaceFW/fineweb-edu, sample-10BT):

- Base: 3,406.8 rows/s.
- With this change: 4,607.4 rows/s.
- Speedup: 1.352× (+35.2%), outside noise.

Conditions:

- CPU only, 16 map workers on CPUs 0–15.
- 3 interleaved repeats per side, after one discarded warm-up launch per side.
- No seed: a data-processing row has none.
- Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

Points:

- whole sample: 3,406.8 → 4,607.4 rows/s.

The same head, in the same job, also passes `gemma4-26b-a4b-tokenization-cpu16` at 1.294×. Token IDs are
bit-for-bit identical, and that row's `result.json` is committed alongside this one. No line of the change names a
model, so it applies to every track's tokenizer.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

It needs 1 GPU slot and no GPU work: the row is CPU only. Measured on an H200 node. It takes about 3 minutes from
an empty cache.

## What it builds on

Nothing.

## Limits

- **Where it helps:** only multi-process preparation (num_proc > 1).
- **The pickling saving:** grows with vocabulary size, not dataset size.
- **The filter skip:** pays off only when a split has no rejected rows. When a split has rejected rows, the Arrow
  count adds one columnar pass over `input_ids` and `attention_mask` before the same filter runs.
- **Fallback:** a tokenizer C `pickle` cannot handle falls back to dill at the old cost.
- **Not tested:** image and video row pipelines, and tokenizers other than Gemma 4.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
