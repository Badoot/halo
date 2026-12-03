#!/usr/bin/env python
""":func:`count_rejected_rows` counts in Arrow the rows :func:`is_valid_example` drops, so a tokenized split with none
skips the row-by-row filter, and counts nothing it cannot judge exactly."""

import pytest
from datasets import Dataset, concatenate_datasets

import halo.data.preprocessed.tokenization as tokenization
from halo.data.pipeline.rejected_rows import count_rejected_rows, is_valid_example
from halo.data.preprocessed.metadata import PreprocessingConfig

# Each way a row is kept or dropped: empty or null ids, a mask empty, all zero, with a nonzero past a zero, or null.
_ROWS = {
    "input_ids": [[5, 6], [], None, [7], [8, 9], [3], [4], [1, 2, 0], [6]],
    "attention_mask": [[1, 1], [1], [1], [0], [0, 1], None, [], [1, 1, 0], [0, 0, 0]],
}


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _dropped_by_the_predicate(dataset: Dataset) -> int:
    return sum(not is_valid_example(row) for row in dataset)


_ROWS_DATASET = Dataset.from_dict(_ROWS)


@pytest.mark.parametrize(
    "dataset",
    [
        _ROWS_DATASET,
        _ROWS_DATASET.select([8, 0, 3, 3, 6]),
        _ROWS_DATASET.shuffle(seed=1),
        _ROWS_DATASET.select(range(2, 7)),
        concatenate_datasets([_ROWS_DATASET] * 700),
        _ROWS_DATASET.remove_columns("attention_mask"),
        Dataset.from_dict({"input_ids": [[1], [2, 3]], "attention_mask": [[1], [1, 1]]}),
    ],
    ids=["rows", "selection", "shuffle", "slice", "many-batches", "no-mask", "none-dropped"],
)
def test_the_count_is_the_predicates(dataset):
    assert count_rejected_rows(dataset) == _dropped_by_the_predicate(dataset)


@pytest.mark.parametrize(
    "dataset",
    [
        Dataset.from_dict({"input_ids": ["a", ""]}),
        Dataset.from_dict({"input_ids": [[1]], "attention_mask": [[True]]}),
        Dataset.from_dict({"text": [[1]]}),
    ],
    ids=["string-ids", "bool-mask", "no-ids"],
)
def test_a_column_it_cannot_judge_is_left_to_the_predicate(dataset):
    assert count_rejected_rows(dataset) is None


def _drop(dataset: Dataset) -> Dataset:
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    return tokenization._drop_rejected_rows(dataset, config, "train", stage="tokenization", cause="c", context="t")


def test_a_split_with_no_rejected_row_skips_the_filter(monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise AssertionError("filtered a split with no rejected row")

    monkeypatch.setattr(tokenization, "coordinated_filter", refuse)
    clean = _ROWS_DATASET.filter(is_valid_example)
    with caplog.at_level("INFO"):
        kept = _drop(clean)
    assert kept.to_dict() == clean.to_dict()
    assert f"Filtered out 0/{len(clean)} examples" in caplog.text


def test_a_split_with_rejected_rows_is_filtered():
    kept = _drop(_ROWS_DATASET)
    assert kept.to_dict() == _ROWS_DATASET.filter(is_valid_example).to_dict()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
