"""End-to-end check on a GPU node before submitting real jobs (~2 minutes).

Checks: GPU + precision, offline model loading from the HF cache, data files, one greedy generation,
and one training forward/backward pass with prompt masking.

    python -m src.smoke_test [--model meta-llama/Llama-3.2-1B]
"""
from __future__ import annotations

import argparse
import os

import torch

from transformers import GenerationConfig

from src.common import build_prompt, half_dtype, load_causal_lm, load_tokenizer, native_bf16
from src.data import IGNORE_INDEX, PadCollator, SFTDataset, load_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    args = ap.parse_args()

    print("=== environment ===")
    print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | {props.total_memory / 1e9:.1f} GB | native bf16: {native_bf16()}")
        arch = f"sm_{props.major}{props.minor}"
        built_for = torch.cuda.get_arch_list()
        print(f"GPU architecture {arch} | this torch build supports {built_for}")
        if arch not in built_for:
            raise SystemExit(
                f"ERROR: this PyTorch build has no kernels for {arch}. "
                "Set TORCH_SPEC / TORCH_INDEX_URL in hpc/cluster.env to an older build and rerun setup_env.sh."
            )
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        print("fp16 matmul on GPU OK:", bool(torch.isfinite(x @ x).all()))
    else:
        print("WARNING: no GPU visible. Training on CPU is not feasible — check --gres / torch CUDA build.")
    print("training precision:", half_dtype())
    for var in ["HF_HOME", "HF_HUB_OFFLINE", "KD_OUTPUT_DIR", "SLURM_JOB_ID"]:
        print(f"{var}={os.environ.get(var)}")

    print("\n=== data ===")
    splits = {name: load_split(name) for name in ["train", "val", "test"]}
    print({name: len(rows) for name, rows in splits.items()})

    print("\n=== model load + greedy generation ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(args.model, padding_side="left")
    model = load_causal_lm(args.model, half_dtype()).to(device)
    print(f"pad token: {tok.pad_token!r} (id {tok.pad_token_id}) | eos: {tok.eos_token!r} (id {tok.eos_token_id})")
    example = splits["val"][0]
    enc = tok(build_prompt(example), return_tensors="pt").to(device)
    # Same greedy settings as src/generation.py (use_model_defaults=False: see the comment there).
    gen_cfg = GenerationConfig(
        max_new_tokens=64, do_sample=False, num_beams=1,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
    )
    with torch.inference_mode():
        out = model.generate(**enc, generation_config=gen_cfg, use_model_defaults=False)
    print("PROMPT:\n" + build_prompt(example))
    print("GENERATION:\n" + tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True))

    print("\n=== one training step (loss on response tokens only) ===")
    tok.padding_side = "right"
    ds = SFTDataset(splits["train"][:4], tok, max_len=512)
    batch = PadCollator(tok.pad_token_id)([ds[i] for i in range(len(ds))])
    n_resp = int((batch["labels"] != IGNORE_INDEX).sum())
    print(f"batch shape {tuple(batch['input_ids'].shape)} | response tokens with loss: {n_resp}")
    assert 0 < n_resp < batch["attention_mask"].sum(), "prompt masking looks wrong"
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
    loss.backward()
    print(f"loss = {loss.item():.3f}  (a base model on Dolly is typically ~1.5-3)")
    if not torch.isfinite(loss):
        raise SystemExit("ERROR: loss is NaN/inf — fp16 overflow. Send this log to fix the precision setup.")
    if torch.cuda.is_available():
        print(f"peak GPU memory for this step: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
