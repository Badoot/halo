"""Regression tests for SMPO and Offline GRPO ``coordinated_map`` tokenization (#339).

Verifies that 8-row JSONL datasets matching ``badoot/zero-trust-gemma4-{smpo,offline-grpo}``
(where differing message keys cause ``datasets`` >= 4.7 to infer ``List(Json)``) pass
``coordinated_map`` chat-template rendering and tokenization without turning ``prompt`` into
character lists or raising ``TypeError: TextEncodeInput``.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from accelerate import PartialState
from datasets import Dataset, List, Value, load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

PartialState()

from halo.data.chat_render import render_chat_template  # noqa: E402
from halo.data.conversation import chat_template_kwargs, reject_image_content  # noqa: E402
from halo.data.pipeline.coordinated_map import coordinated_map  # noqa: E402
from halo.data.pipeline.preferences import prepare_preference_datasets, tokenize_preference_row  # noqa: E402
from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: E402
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
GEMMA4_TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _gemma4_word_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<|turn>": 4,
        "<turn|>": 5,
        "<|thought>": 6,
        "<thought|>": 7,
        "<|think|>": 8,
        "system": 9,
        "user": 10,
        "model": 11,
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=GEMMA4_TEMPLATE_PATH.read_text(),
    )


def _load_jsonl(tmp_path: Path, name: str, rows: list[dict]) -> Dataset:
    path = tmp_path / f"{name}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return load_dataset("json", data_files=str(path), split="train", cache_dir=str(tmp_path / f"cache_{name}"))


def _smpo_rows(count: int = 8) -> list[dict]:
    rows: list[dict] = []
    for i in range(count):
        # Alternate message keys (thinking vs plain) so datasets infers List(Json()).
        prompt = [
            {"role": "system", "content": "You are a zero-trust agent."},
            {"role": "user", "content": f"Inspect config {i}."},
        ]
        if i % 2 == 1:
            prompt.extend(
                [
                    {"role": "assistant", "thinking": "Check policy first.", "content": "Checking."},
                    {"role": "user", "content": "Proceed."},
                ]
            )
        rows.append(
            {
                "prompt": prompt,
                "chosen": [{"role": "assistant", "thinking": "Safe path.", "content": f"Allowed {i}."}],
                "rejected": [{"role": "assistant", "content": f"Bypassed {i}."}],
                "tools": _TOOLS,
            }
        )
    return rows


def _offline_grpo_rows(count: int = 8) -> list[dict]:
    rows: list[dict] = []
    for i in range(count):
        prompt = [
            {"role": "system", "content": "You are a zero-trust agent."},
            {"role": "user", "content": f"Handle request {i}."},
        ]
        if i % 2 == 1:
            prompt.extend(
                [
                    {"role": "assistant", "thinking": "Verify envelope.", "content": "Verified."},
                    {"role": "user", "content": "Continue."},
                ]
            )
        rows.append(
            {
                "prompt": prompt,
                "completions": [
                    [{"role": "assistant", "thinking": "Enforce policy.", "content": f"Pass {i}."}],
                    [{"role": "assistant", "content": f"Fail {i}."}],
                ],
                "rewards": [1.0, 0.0],
                "tools": _TOOLS,
            }
        )
    return rows


def _render_offline_grpo_row(row: dict, tokenizer: PreTrainedTokenizerFast, tools_field: str | None) -> dict:
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=None
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


@pytest.mark.parametrize("num_proc", [1, 2])
def test_smpo_eight_rows_render_and_tokenize_without_char_lists(tmp_path: Path, num_proc: int) -> None:
    tokenizer = _gemma4_word_tokenizer()
    loaded = _load_jsonl(tmp_path, f"smpo_{num_proc}", _smpo_rows(8))
    assert "Json" in str(loaded.features["prompt"])

    train, eval_ds = prepare_preference_datasets(loaded, loaded, tokenizer, num_proc=num_proc, tools_field="tools")
    assert [train.features[col] for col in ("prompt", "chosen", "rejected")] == [Value("string")] * 3
    assert [eval_ds.features[col] for col in ("prompt", "chosen", "rejected")] == [Value("string")] * 3

    for row in train:
        assert isinstance(row["prompt"], str)
        tokenized = tokenize_preference_row(
            row,
            tokenizer,
            max_prompt_length=2048,
            max_completion_length=2048,
            truncation_mode="keep_end",
        )
        assert len(tokenized["prompt_input_ids"]) > 0
        assert len(tokenized["chosen_input_ids"]) > 0
        assert len(tokenized["rejected_input_ids"]) > 0


@pytest.mark.parametrize("num_proc", [1, 2])
def test_offline_grpo_eight_rows_render_and_tokenize_without_char_lists(tmp_path: Path, num_proc: int) -> None:
    tokenizer = _gemma4_word_tokenizer()
    loaded = _load_jsonl(tmp_path, f"offline_grpo_{num_proc}", _offline_grpo_rows(8))
    assert "Json" in str(loaded.features["prompt"])

    rendered = coordinated_map(
        loaded,
        partial(_render_offline_grpo_row, tokenizer=tokenizer, tools_field="tools"),
        desc="Applying chat templates",
        num_proc=num_proc,
    )
    assert rendered.features["prompt"] == Value("string")
    assert rendered.features["completions"] == List(Value("string"))

    config = SimpleNamespace(
        dataset_num_proc=num_proc,
        max_prompt_length=2048,
        max_completion_length=2048,
        advantage_method="quantile_norm",
        best_completion_emphasis=1.0,
        drop_degenerate_groups=True,
    )
    train_tok, eval_tok = tokenize_offline_splits(rendered, rendered, config, tokenizer, None, None)
    assert len(train_tok) == 16
    assert len(eval_tok) == 16
    assert all(len(ids) > 0 for ids in train_tok["prompt_input_ids"])
