"""Dataset loading, tokenization with prompt masking, and batch collation.

Loss is computed on response tokens only: prompt tokens get label -100.
The same tokenization is reused by the KD trainer in week 2, so SFT and KD see identical inputs.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from src.common import DATA_DIR, build_prompt, read_jsonl

IGNORE_INDEX = -100


def load_split(name: str) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.prepare_data` first.")
    return read_jsonl(path)


def take_fraction(rows: list[dict], fraction: float) -> list[dict]:
    """train.jsonl is already shuffled with a fixed seed, so prefixes give *nested* subsets
    (10% ⊂ 25% ⊂ 50% ⊂ 100%) — needed for the data-budget experiment (RQ2)."""
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {fraction}")
    n = max(1, round(len(rows) * fraction))
    return rows[:n]


def tokenize_example(example: dict, tokenizer, max_len: int) -> dict:
    prompt_ids = tokenizer(build_prompt(example), add_special_tokens=True)["input_ids"]
    response_ids = tokenizer(example["response"].strip(), add_special_tokens=False)["input_ids"]
    response_ids = response_ids + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + response_ids)[:max_len]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + response_ids)[:max_len]
    return {"input_ids": input_ids, "labels": labels}


class SFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items = [tokenize_example(r, tokenizer, max_len) for r in rows]
        # Examples whose response was fully truncated would contribute no loss; drop them.
        self.items = [x for x in self.items if any(l != IGNORE_INDEX for l in x["labels"])]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


class PadCollator:
    """Right-pads a batch. Padded positions get attention 0 and label -100."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.multiple = pad_to_multiple_of

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        longest = max(len(x["input_ids"]) for x in batch)
        if self.multiple:
            longest = ((longest + self.multiple - 1) // self.multiple) * self.multiple
        input_ids, attention, labels = [], [], []
        for x in batch:
            pad = longest - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * pad)
            attention.append([1] * len(x["input_ids"]) + [0] * pad)
            labels.append(x["labels"] + [IGNORE_INDEX] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
