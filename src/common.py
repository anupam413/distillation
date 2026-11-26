"""Shared helpers: paths, config loading, prompt template, model/tokenizer loading, run metadata.

Every script imports from here so that teacher, student, and evaluation all use the
*same* prompt format and loading logic (a requirement for fair comparisons).
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def output_root() -> Path:
    """Large artifacts (checkpoints, final models) go here. Set KD_OUTPUT_DIR to scratch on the HPC."""
    return Path(os.environ.get("KD_OUTPUT_DIR", REPO_ROOT / "outputs"))


# --------------------------------------------------------------------------------------
# Prompt template (Alpaca-style; also used by MiniLLM / DistiLLM for Dolly).
# Base (non-instruct) models have no chat template, so we use one plain-text format everywhere.
# --------------------------------------------------------------------------------------
_PROMPT_WITH_CONTEXT = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{context}\n\n### Response:\n"
)
_PROMPT_NO_CONTEXT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def build_prompt(example: dict) -> str:
    context = (example.get("context") or "").strip()
    instruction = example["instruction"].strip()
    if context:
        return _PROMPT_WITH_CONTEXT.format(instruction=instruction, context=context)
    return _PROMPT_NO_CONTEXT.format(instruction=instruction)


def clean_generation(text: str) -> str:
    """Base models often keep going with a new '### Instruction:' block. Cut at the first '###'.
    Applied identically to every model so the comparison stays fair."""
    cut = text.find("###")
    if cut != -1:
        text = text[:cut]
    return text.strip()


# --------------------------------------------------------------------------------------
# Config: flat YAML + `--set key=value` overrides from the command line.
# --------------------------------------------------------------------------------------
def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        key, value = item.split("=", 1)
        cfg[key.strip()] = yaml.safe_load(value)
    cfg["_config_path"] = str(path)
    return cfg


# --------------------------------------------------------------------------------------
# Precision / model / tokenizer
# --------------------------------------------------------------------------------------
def half_dtype() -> torch.dtype:
    """bf16 on Ampere+ (A100/H100/L40/RTX 30xx+), fp16 on older GPUs (V100/T4), fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(name_or_path: str, padding_side: str = "right"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        # Llama 3.x ships a reserved pad token; fall back to EOS for other tokenizers.
        reserved = "<|finetune_right_pad_id|>"
        tok.pad_token = reserved if reserved in tok.get_vocab() else tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_causal_lm(name_or_path: str, dtype: torch.dtype):
    import transformers
    from packaging import version
    from transformers import AutoModelForCausalLM

    # transformers renamed `torch_dtype` -> `dtype`; use whichever this version expects.
    new_api = version.parse(transformers.__version__) >= version.parse("4.57.0")
    dtype_kwarg = {"dtype": dtype} if new_api else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(
        name_or_path, attn_implementation="sdpa", **dtype_kwarg
    )
    actual = next(model.parameters()).dtype
    if actual != dtype:
        print(f"[warn] requested dtype {dtype} but model loaded as {actual}")
    return model


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------------------
# Run metadata (reproducibility: which code, which config, which hardware)
# --------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    try:
        return (
            subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return ""


def run_metadata(cfg: dict | None = None) -> dict[str, Any]:
    import transformers

    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "git_commit": _git("rev-parse", "HEAD") or "not-a-git-repo",
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        import peft

        meta["peft"] = peft.__version__
    except ImportError:
        pass
    if cfg is not None:
        meta["config"] = cfg
    return meta


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
