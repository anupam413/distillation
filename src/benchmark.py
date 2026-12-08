"""Inference cost of the student vs the teacher on this GPU: weight memory, single-request speed,
batched throughput and peak memory.

    python -m src.benchmark                    # student 1B and teacher 3B+LoRA, writes results/benchmark.json

A trained student has exactly the architecture and size of Llama-3.2-1B, and the teacher's LoRA adapter
is merged into Llama-3.2-3B for inference (src/common.load_causal_lm). So their speed is that of the two
base models, and no student checkpoint is needed. Every model generates exactly --new_tokens tokens per
prompt (end-of-sequence is suppressed), so speed doesn't depend on how long a model's answers are.
Prompts are the first validation prompts, in the evaluation's prompt format, greedy decoding.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
from transformers import GenerationConfig

from src.common import RESULTS_DIR, build_prompt, count_params, half_dtype, load_causal_lm, load_tokenizer, save_json
from src.data import load_split


def default_models() -> list[str]:
    teacher = os.path.join(os.environ.get("KD_OUTPUT_DIR", "outputs"), "T1v2_teacher_lora_3b", "final")
    return [f"student_1b=meta-llama/Llama-3.2-1B", f"teacher_3b_lora={teacher}"]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def bench_model(path: str, prompts: list[str], batch_sizes: list[int], n_batches: int, new_tokens: int) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    tok = load_tokenizer(path, padding_side="left")
    model = load_causal_lm(path, half_dtype()).to(device).eval()
    sync()
    weights_gb = round(torch.cuda.memory_allocated() / 1e9, 2) if device == "cuda" else None
    cfg = GenerationConfig(
        max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, num_beams=1, use_cache=True,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
    )

    def run(batch: list[str]) -> tuple[float, int]:
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        sync()
        t0 = time.perf_counter()
        # use_model_defaults=False: see src/generation.py (otherwise the model's sampling defaults apply)
        out = model.generate(**enc, generation_config=cfg, use_model_defaults=False)
        sync()
        return time.perf_counter() - t0, (out.shape[1] - enc["input_ids"].shape[1]) * len(batch)

    result = {"model": path, "n_params": count_params(model), "dtype": str(half_dtype()),
              "weights_gb": weights_gb, "new_tokens_per_prompt": new_tokens, "by_batch_size": {}}
    for b in batch_sizes:
        need = b * (n_batches + 1)
        if need > len(prompts):
            raise SystemExit(f"batch size {b} x {n_batches + 1} batches needs {need} prompts; got {len(prompts)}")
        batches = [prompts[i * b : (i + 1) * b] for i in range(n_batches + 1)]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        run(batches[0])  # warm-up (CUDA kernels, allocator), not timed
        times, tokens = [], 0
        for batch in batches[1:]:
            dt, n = run(batch)
            times.append(dt)
            tokens += n
        result["by_batch_size"][str(b)] = {
            "batches_timed": n_batches,
            "tokens_per_sec": round(tokens / sum(times), 1),
            "ms_per_token_per_sequence": round(1000 * statistics.median(times) / new_tokens, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        }
        print(f"[bench] {path}  batch {b}: {result['by_batch_size'][str(b)]}", flush=True)
    del model
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="name=path pairs (default: student 1B, teacher 3B+LoRA)")
    ap.add_argument("--batch_sizes", default="1,32", help="comma-separated; 32 is the evaluation batch size")
    ap.add_argument("--batches", type=int, default=8, help="timed batches per batch size (plus one warm-up)")
    ap.add_argument("--new_tokens", type=int, default=128)
    ap.add_argument("--out", default=str(RESULTS_DIR / "benchmark.json"))
    args = ap.parse_args()

    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]
    n_prompts = max(batch_sizes) * (args.batches + 1)
    rows = load_split("val")
    prompts = [build_prompt(r) for r in (rows * (n_prompts // len(rows) + 1))[:n_prompts]]

    out = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "models": {}}
    for item in args.models or default_models():
        name, path = item.split("=", 1)
        out["models"][name] = bench_model(path, prompts, batch_sizes, args.batches, args.new_tokens)
        save_json(out, args.out)  # after every model, so a crash keeps what finished
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
