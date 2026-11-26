"""Fine-tune a causal LM on the Dolly training split.

  * peft: lora  -> LoRA fine-tuning (the 3B teacher, T1). The adapter is merged into the base model at the end.
  * peft: none  -> full fine-tuning (the 1B student baseline, S1).

    python -m src.train --config configs/teacher_lora.yaml
    python -m src.train --config configs/student_sft.yaml --set learning_rate=1.0e-5 --set run_name=S1_test

Re-running is safe: a finished run is skipped, an interrupted run resumes from its last checkpoint
(useful when a SLURM job hits its time limit — just resubmit).

Outputs:
  $KD_OUTPUT_DIR/<run_name>/final/        merged model + tokenizer (what evaluate.py loads)
  $KD_OUTPUT_DIR/<run_name>/adapter/      LoRA adapter only (LoRA runs)
  results/<run_name>/run_info.json        config, git commit, hardware, timing, peak memory
  results/<run_name>/train_log.json       loss curves (train + val) for the paper
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys

import torch
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from src.common import (
    RESULTS_DIR,
    count_params,
    half_dtype,
    load_causal_lm,
    load_config,
    load_tokenizer,
    output_root,
    run_metadata,
    save_json,
)
from src.data import PadCollator, SFTDataset, load_split, take_fraction


def build_model(cfg: dict):
    use_lora = cfg.get("peft", "none") == "lora"
    half = half_dtype()
    # LoRA: the frozen base can live in half precision. Full fine-tuning: keep fp32 master
    # weights and let the Trainer autocast to bf16/fp16 (more stable optimizer updates).
    model = load_causal_lm(cfg["model_name"], half if use_lora else torch.float32)
    model.config.use_cache = False

    if use_lora:
        from peft import LoraConfig, get_peft_model

        if cfg.get("gradient_checkpointing", True):
            model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]),
            target_modules=list(cfg["lora_target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    return model, use_lora, half


def build_training_args(cfg: dict, out_dir, n_train: int, half: torch.dtype) -> TrainingArguments:
    bs = int(cfg["per_device_train_batch_size"])
    ga = int(cfg["gradient_accumulation_steps"])
    world = int(os.environ.get("WORLD_SIZE", "1"))
    total_steps = math.ceil(n_train / (bs * ga * world)) * int(cfg["epochs"])
    if int(cfg.get("max_steps", -1)) > 0:
        total_steps = int(cfg["max_steps"])
    warmup_steps = int(float(cfg.get("warmup_ratio", 0.0)) * total_steps)
    eval_steps = int(cfg.get("eval_every_steps", 100))
    select_best = bool(cfg.get("select_best", False))

    return TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=float(cfg["epochs"]),
        max_steps=int(cfg.get("max_steps", -1)),
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_steps=warmup_steps,
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", bs)),
        gradient_accumulation_steps=ga,
        bf16=half == torch.bfloat16,
        fp16=half == torch.float16,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2 if select_best else 1,
        load_best_model_at_end=select_best,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=int(cfg.get("logging_steps", 10)),
        report_to=cfg.get("report_to", "none"),
        seed=int(cfg["seed"]),
        data_seed=int(cfg["seed"]),
        remove_unused_columns=False,
        dataloader_num_workers=int(cfg.get("num_workers", 2)),
        # In SLURM logs, progress bars become thousands of lines; print plain log dicts instead.
        disable_tqdm=not sys.stdout.isatty(),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true", help="retrain even if a final model exists")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    if cfg.get("method", "sft") != "sft":
        raise NotImplementedError(f"method={cfg['method']!r} is added in week 2 (distillation).")

    run_name = cfg["run_name"]
    out_dir = output_root() / run_name
    final_dir = out_dir / "final"
    if (final_dir / "config.json").exists() and not args.force:
        print(f"[skip] {final_dir} already exists (use --force to retrain).")
        return

    set_seed(int(cfg["seed"]))
    tok = load_tokenizer(cfg["model_name"], padding_side="right")
    max_len = int(cfg["max_len"])
    train_rows = take_fraction(load_split("train"), float(cfg.get("train_fraction", 1.0)))
    train_ds = SFTDataset(train_rows, tok, max_len)
    val_ds = SFTDataset(load_split("val"), tok, max_len)
    print(f"[data] train={len(train_ds)} (fraction={cfg.get('train_fraction', 1.0)}) val={len(val_ds)}")

    model, use_lora, half = build_model(cfg)
    targs = build_training_args(cfg, out_dir, len(train_ds), half)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tok.pad_token_id),
    )

    last_ckpt = get_last_checkpoint(targs.output_dir) if os.path.isdir(targs.output_dir) else None
    if last_ckpt:
        print(f"[resume] continuing from {last_ckpt}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=last_ckpt)

    if not trainer.is_world_process_zero():
        return

    final_model = trainer.model
    trainable = sum(p.numel() for p in final_model.parameters() if p.requires_grad)
    if use_lora:
        final_model.save_pretrained(out_dir / "adapter")
        final_model = final_model.merge_and_unload()
    elif half != torch.float32:
        final_model = final_model.to(half)  # halve disk size; evaluation runs in half precision anyway
    final_model.config.use_cache = True
    final_model.save_pretrained(final_dir, safe_serialization=True)
    tok.save_pretrained(final_dir)

    info = run_metadata(cfg)
    info.update(
        {
            "run_name": run_name,
            "n_train_examples": len(train_ds),
            "n_val_examples": len(val_ds),
            "total_params": count_params(final_model),
            "trainable_params": trainable,
            "train_metrics": train_result.metrics,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric,
            "global_steps": trainer.state.global_step,
            "peak_gpu_mem_gb": (
                round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
            ),
            "final_model_dir": str(final_dir),
        }
    )
    save_json(info, RESULTS_DIR / run_name / "run_info.json")
    save_json(info, final_dir / "kd_run_info.json")
    save_json(trainer.state.log_history, RESULTS_DIR / run_name / "train_log.json")

    if not cfg.get("keep_checkpoints", False):
        shutil.rmtree(targs.output_dir, ignore_errors=True)
    print(f"[done] saved {final_dir}")


if __name__ == "__main__":
    main()
