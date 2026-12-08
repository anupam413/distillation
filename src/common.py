"""Shared helpers: paths, config loading, prompt template, model/tokenizer loading, run metadata.

Every script imports from here so that teacher, student, and evaluation all use the
*same* prompt format and loading logic (a requirement for fair comparisons).
"""
from __future__ import annotations

import hashlib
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
# Overridable so tests can run against a scratch folder without touching the real data/results.
DATA_DIR = Path(os.environ.get("KD_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("KD_RESULTS_DIR", REPO_ROOT / "results"))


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
def _read_yaml_with_base(path: Path, seen: tuple = ()) -> dict[str, Any]:
    """A config may start from another one (`base_config: configs/student_sft.yaml`) and change a
    few keys. The KD configs do this, so they share every setting with SFT except the loss."""
    if path.resolve() in seen:
        raise ValueError(f"base_config loop: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base_config", None)
    if base is None:
        return cfg
    base_path = Path(base) if Path(base).is_absolute() else REPO_ROOT / base
    merged = _read_yaml_with_base(base_path, seen + (path.resolve(),))
    merged.update(cfg)
    merged.setdefault("_base_configs", []).append(str(base))
    return merged


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = _read_yaml_with_base(Path(path))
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
def native_bf16() -> bool:
    """True only if the GPU computes bf16 in hardware (compute capability 8.0+: A100/H100/L40/RTX 30xx+).

    torch.cuda.is_bf16_supported() also returns True on V100/T4 because bf16 can be *emulated*
    there, which is several times slower than fp16, so it can't be used to choose the precision.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def half_dtype() -> torch.dtype:
    """bf16 on Ampere+ (A100/H100/L40/RTX 30xx+), fp16 on older GPUs (V100/T4), fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if native_bf16() else torch.float16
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
    """Load a model from a hub id or folder. A folder holding only a LoRA adapter
    (adapter_config.json) is loaded onto its base model and merged in memory."""
    import transformers
    from packaging import version
    from transformers import AutoModelForCausalLM

    # transformers renamed `torch_dtype` -> `dtype`; use whichever this version expects.
    new_api = version.parse(transformers.__version__) >= version.parse("4.57.0")
    dtype_kwarg = {"dtype": dtype} if new_api else {"torch_dtype": dtype}

    adapter_cfg = Path(name_or_path) / "adapter_config.json"
    if adapter_cfg.exists():
        from peft import PeftModel

        base = json.loads(adapter_cfg.read_text(encoding="utf-8"))["base_model_name_or_path"]
        print(f"[load] LoRA adapter {name_or_path} on base {base} (merged in memory)")
        model = AutoModelForCausalLM.from_pretrained(base, attn_implementation="sdpa", **dtype_kwarg)
        model = PeftModel.from_pretrained(model, name_or_path).merge_and_unload()
    else:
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


def code_hash() -> str:
    """Fingerprint of the code + configs, so results stay traceable without git on the cluster."""
    h = hashlib.sha256()
    for path in sorted([*REPO_ROOT.glob("src/*.py"), *REPO_ROOT.glob("configs/*.yaml")]):
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run_metadata(cfg: dict | None = None) -> dict[str, Any]:
    import transformers

    meta: dict[str, Any] = {
        "code_hash": code_hash(),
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
