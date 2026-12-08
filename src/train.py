"""Fine-tune a causal LM on Dolly, with or without knowledge distillation.

  method: sft   cross-entropy on the reference answers (teacher T1 with peft: lora; student S1)
  method: kd    word-level KD: loss = (1 - a) * CE + a * T^2 * KL(teacher_T || student_T)
                computed on answer tokens only. kd_top_k > 0 uses only the teacher's top-k tokens
                (RQ3). Sequence-level KD is `method: sft` on the teacher's answers
                (train_split: train_seqkd, see src/make_seqkd_data.py).

Every method goes through the same trainer (DistillTrainer) and the same loss code; SFT is just
the case without a teacher. So SFT and KD runs differ only in the loss term.

    python -m src.train --config configs/student_sft.yaml --set train_fraction=0.25 --set seed=43
    python -m src.train --config configs/student_kd.yaml --set run_name=S2_test --set max_steps=10

Model selection (`select_by`):
  val_rouge  at the end of every epoch, generate answers for the validation split and keep the
             epoch with the best ROUGE-L (the protocol of MiniLLM/DistiLLM). Default from week 2.
  eval_loss  keep the checkpoint with the lowest validation loss (week-1 teacher).
  last       the final weights.

Re-running is safe: a finished run is skipped.

Outputs:
  $KD_OUTPUT_DIR/<run_name>/final/   model + tokenizer, or only the LoRA adapter (merged on load)
  results/<run_name>/run_info.json   config, hardware, timing, memory, per-epoch validation ROUGE-L
  results/<run_name>/train_log.json  loss curves (train CE/KL, validation loss and ROUGE-L)
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import math
import os
import shutil
import sys
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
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
from src.data import IGNORE_INDEX, PadCollator, SFTDataset, load_split, take_fraction
from src.generation import generate_answers, rouge_l

METHODS = ("sft", "kd")


def autocast_ctx(dtype: torch.dtype | None, device: torch.device):
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------
def chunk_losses(h_s, h_t, targets, *, s_head, t_head, temperature, top_k, amp_dtype):
    """Summed CE and KL for one chunk of answer positions.

    h_s / h_t: final hidden states of student / teacher at positions whose next token is an answer
    token (N x d). Logits are only ever built for these N positions, never for the whole batch.
    Returns (ce_sum, kl_sum, topk_mass_sum); the last is the teacher probability covered by top-k.
    """
    with autocast_ctx(amp_dtype, h_s.device):
        s_logits = s_head(h_s)
    s_logits = s_logits.float()
    ce = F.cross_entropy(s_logits, targets, reduction="sum")
    if h_t is None:
        zero = s_logits.new_zeros(())
        return ce, zero, zero

    with torch.no_grad():
        with autocast_ctx(amp_dtype, h_t.device):
            t_logits = t_head(h_t)
        t_logits = t_logits.float() / temperature
    s_logp = F.log_softmax(s_logits / temperature, dim=-1)
    if top_k and top_k < t_logits.shape[-1]:
        t_top, idx = t_logits.topk(top_k, dim=-1)
        t_logp = F.log_softmax(t_top, dim=-1)  # teacher renormalised over its top-k tokens
        s_logp = s_logp.gather(-1, idx)  # student log-probs (full softmax) at those tokens
        mass = torch.exp(torch.logsumexp(t_top, -1) - torch.logsumexp(t_logits, -1)).sum()
    else:
        t_logp = F.log_softmax(t_logits, dim=-1)
        mass = t_logits.new_tensor(float(targets.numel()))
    kl = (t_logp.exp() * (t_logp - s_logp)).sum()
    return ce, kl, mass.detach()


class DistillTrainer(Trainer):
    """HF Trainer whose loss is (1 - a) * CE + a * T^2 * KL on answer tokens.

    With no teacher (or a = 0) this is exactly the standard SFT loss: summed token CE divided by
    the number of answer tokens in the whole (gradient-accumulated) batch, like HF's own loss.
    Validation loss is always the plain CE, so it is comparable across methods.
    """

    def __init__(self, *args, teacher=None, kd_alpha=0.0, kd_temperature=1.0, kd_top_k=0,
                 chunk_tokens=256, amp_dtype=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher
        self.kd_alpha = float(kd_alpha)
        self.kd_temperature = float(kd_temperature)
        self.kd_top_k = int(kd_top_k or 0)
        self.chunk_tokens = int(chunk_tokens)
        self.amp_dtype = amp_dtype
        # We divide by num_items_in_batch ourselves; this makes the Trainer count it and not
        # additionally divide by the number of accumulation steps.
        self.model_accepts_loss_kwargs = True
        self._acc = {"ce": 0.0, "kl": 0.0, "mass": 0.0, "tokens": 0}

    def _final_hidden(self, model, inputs):
        out = model.get_decoder()(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False
        )
        return out.last_hidden_state

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        device = labels.device
        next_tokens = labels[:, 1:]
        mask = next_tokens != IGNORE_INDEX  # position t predicts answer token t+1
        targets = next_tokens[mask]
        n_tok = targets.numel()
        use_kd = self.teacher is not None and self.kd_alpha > 0 and model.training

        with autocast_ctx(self.amp_dtype, device):
            h_s = self._final_hidden(model, inputs)[:, :-1][mask]
        h_t = None
        if use_kd:
            with torch.no_grad(), autocast_ctx(self.amp_dtype, device):
                h_t = self._final_hidden(self.teacher, inputs)[:, :-1][mask]

        fn = functools.partial(
            chunk_losses,
            s_head=model.get_output_embeddings(),
            t_head=self.teacher.get_output_embeddings() if use_kd else None,
            temperature=self.kd_temperature,
            top_k=self.kd_top_k,
            amp_dtype=self.amp_dtype,
        )
        recompute = torch.is_grad_enabled()  # training: recompute each chunk in backward, store nothing
        ce_sum = kl_sum = mass_sum = h_s.new_zeros((), dtype=torch.float32)
        for start in range(0, n_tok, self.chunk_tokens):
            sl = slice(start, start + self.chunk_tokens)
            args = (h_s[sl], h_t[sl] if h_t is not None else None, targets[sl])
            ce, kl, mass = checkpoint(fn, *args, use_reentrant=False) if recompute else fn(*args)
            ce_sum, kl_sum, mass_sum = ce_sum + ce, kl_sum + kl, mass_sum + mass

        denom = num_items_in_batch if num_items_in_batch is not None else max(n_tok, 1)
        if use_kd:
            a, T = self.kd_alpha, self.kd_temperature
            loss = ((1 - a) * ce_sum + a * T * T * kl_sum) / denom
        else:
            loss = ce_sum / denom
        if n_tok == 0:
            loss = loss + 0.0 * h_s.sum()  # keep the graph connected
        if self.args.average_tokens_across_devices and num_items_in_batch is not None:
            loss = loss * (self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu)

        if model.training:
            self._acc["ce"] += ce_sum.detach()
            self._acc["kl"] += kl_sum.detach()
            self._acc["mass"] += mass_sum.detach()
            self._acc["tokens"] += n_tok
        return (loss, {}) if return_outputs else loss

    def log(self, logs, start_time=None):
        # Add per-answer-token CE / KL (and top-k mass) for the steps since the last log line.
        if "loss" in logs and self._acc["tokens"] > 0:
            tok = self._acc["tokens"]
            logs["ce"] = round(float(self._acc["ce"]) / tok, 4)
            if self.teacher is not None:
                logs["kl"] = round(float(self._acc["kl"]) / tok, 4)
                if self.kd_top_k:
                    logs["topk_mass"] = round(float(self._acc["mass"]) / tok, 4)
            self._acc = {"ce": 0.0, "kl": 0.0, "mass": 0.0, "tokens": 0}
        if start_time is None:
            super().log(logs)
        else:
            super().log(logs, start_time)


# --------------------------------------------------------------------------------------
# Per-epoch validation ROUGE-L (model selection)
# --------------------------------------------------------------------------------------
class EpochValRouge(TrainerCallback):
    """End of every epoch: greedy answers for the validation split, ROUGE-L, keep the best epoch."""

    def __init__(self, tok, rows, save_fn, batch_size, max_new_tokens, amp_dtype):
        self.tok, self.rows, self.save_fn = tok, rows, save_fn
        self.batch_size, self.max_new_tokens, self.amp_dtype = batch_size, max_new_tokens, amp_dtype
        self.history: list[dict] = []
        self.best = -1.0
        self.best_epoch = None

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        was_training = model.training
        model.eval()
        t0 = time.perf_counter()
        preds, _ = generate_answers(
            model, self.tok, self.rows, self.batch_size, self.max_new_tokens,
            autocast_dtype=self.amp_dtype, progress=False,
        )
        score = mean(rouge_l(r["response"], p) for r, p in zip(self.rows, preds))
        entry = {
            "epoch": round(state.epoch or 0, 2),
            "step": state.global_step,
            "val_rougeL": round(score, 3),
            "val_gen_seconds": round(time.perf_counter() - t0, 1),
            "val_avg_pred_words": round(mean(len(p.split()) for p in preds), 1),
        }
        improved = score > self.best
        if improved:
            self.best, self.best_epoch = score, entry["epoch"]
            self.save_fn(model)
        entry["best_so_far"] = improved
        self.history.append(entry)
        state.log_history.append(dict(entry))
        print(
            f"[val-rouge] epoch {entry['epoch']}: ROUGE-L {score:.2f} "
            f"({entry['val_gen_seconds']}s){'  <- best, saved' if improved else ''}",
            flush=True,
        )
        if was_training:
            model.train()


def save_weights(model, dst: Path, half: torch.dtype, use_lora: bool) -> None:
    """Save a half-precision copy (or just the LoRA adapter) without touching the training weights.
    The previous best is deleted first, so a run never holds two 2.5 GB copies (home quota)."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(dst, ignore_errors=True)
    use_cache = model.config.use_cache
    model.config.use_cache = True  # saved config is for inference
    try:
        if use_lora:
            model.save_pretrained(tmp)
        else:
            sd = {
                k: (v.detach().to("cpu", dtype=half) if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            if getattr(model.config, "tie_word_embeddings", False):
                sd.pop("lm_head.weight", None)  # tied to the input embeddings; re-tied on load
            model.save_pretrained(tmp, state_dict=sd, safe_serialization=True)
    finally:
        model.config.use_cache = use_cache
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)


# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------
def build_model(cfg: dict):
    use_lora = cfg.get("peft", "none") == "lora"
    half = half_dtype()
    # LoRA: the frozen base can live in half precision. Full fine-tuning: keep fp32 master
    # weights and autocast to bf16/fp16 (more stable optimizer updates).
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
        # fp16 loss scaling refuses fp16 trainable weights, so keep the (small) adapter in fp32.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
    return model, use_lora, half


def load_teacher(cfg: dict, student, half: torch.dtype, device: torch.device):
    path = os.path.expandvars(str(cfg.get("teacher_model") or ""))
    if not path or "$" in path:
        raise ValueError(f"method=kd needs teacher_model (a saved model folder); got {path!r}")
    teacher = load_causal_lm(path, half).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    v_t = teacher.get_output_embeddings().weight.shape[0]
    v_s = student.get_output_embeddings().weight.shape[0]
    if v_t != v_s:
        raise ValueError(f"teacher vocab {v_t} != student vocab {v_s}: logit KD needs a shared tokenizer")
    return teacher, path


def selection_mode(cfg: dict) -> str:
    mode = cfg.get("select_by") or ("eval_loss" if cfg.get("select_best") else "last")
    if mode not in ("val_rouge", "eval_loss", "last"):
        raise ValueError(f"select_by must be val_rouge | eval_loss | last, got {mode!r}")
    return mode


def build_training_args(cfg: dict, out_dir, n_train: int, half: torch.dtype, select_by: str) -> TrainingArguments:
    bs = int(cfg["per_device_train_batch_size"])
    ga = int(cfg["gradient_accumulation_steps"])
    world = int(os.environ.get("WORLD_SIZE", "1"))
    total_steps = math.ceil(n_train / (bs * ga * world)) * int(cfg["epochs"])
    if int(cfg.get("max_steps", -1)) > 0:
        total_steps = int(cfg["max_steps"])
    warmup_steps = int(float(cfg.get("warmup_ratio", 0.0)) * total_steps)
    eval_steps = int(cfg.get("eval_every_steps", 100))
    by_loss = select_by == "eval_loss"
    # Checkpoints allow resuming after a time-limit kill, but a full-FT checkpoint of a 1B model is
    # ~15 GB (fp32 weights + Adam). save_checkpoints: false trades resumability for disk space.
    save_ckpts = bool(cfg.get("save_checkpoints", True)) or by_loss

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
        save_strategy="steps" if save_ckpts else "no",
        save_steps=eval_steps,
        save_total_limit=2 if by_loss else 1,
        load_best_model_at_end=by_loss,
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
    method = cfg.get("method", "sft")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    select_by = selection_mode(cfg)

    run_name = cfg["run_name"]
    out_dir = output_root() / run_name
    final_dir = out_dir / "final"
    best_dir = out_dir / "best"
    already_saved = (final_dir / "config.json").exists() or (final_dir / "adapter_config.json").exists()
    if already_saved and not args.force:
        print(f"[skip] {final_dir} already exists (use --force to retrain).")
        return

    set_seed(int(cfg["seed"]))
    tok = load_tokenizer(cfg["model_name"], padding_side="right")
    max_len = int(cfg["max_len"])
    train_split = cfg.get("train_split", "train")
    train_rows = take_fraction(load_split(train_split), float(cfg.get("train_fraction", 1.0)))
    train_ds = SFTDataset(train_rows, tok, max_len)
    if int(cfg.get("debug_longest", 0)) > 0:  # smoke tests: worst-case memory
        train_ds.items = sorted(train_ds.items, key=lambda x: len(x["input_ids"]), reverse=True)
        train_ds.items = train_ds.items[: int(cfg["debug_longest"])]
    val_rows = load_split("val")
    val_ds = SFTDataset(val_rows, tok, max_len)
    print(f"[data] {train_split}: {len(train_ds)} (fraction={cfg.get('train_fraction', 1.0)}) val={len(val_ds)}")

    model, use_lora, half = build_model(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = half if device.type == "cuda" else None

    teacher, teacher_path = None, None
    if method == "kd":
        teacher, teacher_path = load_teacher(cfg, model, half, device)
        print(
            f"[kd] teacher {teacher_path} | alpha={cfg['kd_alpha']} T={cfg['kd_temperature']} "
            f"top_k={cfg.get('kd_top_k', 0) or 'full vocabulary'}"
        )

    targs = build_training_args(cfg, out_dir, len(train_ds), half, select_by)
    callbacks = []
    val_cb = None
    if select_by == "val_rouge":
        gen_tok = load_tokenizer(cfg["model_name"], padding_side="left")
        limit = int(cfg.get("val_rouge_limit", 0) or 0)
        val_cb = EpochValRouge(
            gen_tok,
            val_rows[:limit] if limit else val_rows,
            save_fn=lambda m: save_weights(m, best_dir, half, use_lora),
            batch_size=int(cfg.get("val_rouge_batch_size", 32)),
            max_new_tokens=int(cfg.get("val_rouge_max_new_tokens", 256)),
            amp_dtype=amp_dtype,
        )
        callbacks.append(val_cb)

    trainer = DistillTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tok.pad_token_id),
        callbacks=callbacks,
        teacher=teacher,
        kd_alpha=cfg.get("kd_alpha", 0.0) if method == "kd" else 0.0,
        kd_temperature=cfg.get("kd_temperature", 1.0),
        kd_top_k=cfg.get("kd_top_k", 0),
        chunk_tokens=cfg.get("kd_chunk_tokens", 256),
        amp_dtype=amp_dtype,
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
    total_params = count_params(final_model)
    if select_by == "val_rouge":
        if not best_dir.exists():
            raise RuntimeError("no validation ROUGE-L checkpoint was saved")
        shutil.rmtree(final_dir, ignore_errors=True)
        best_dir.rename(final_dir)
    elif use_lora and not cfg.get("save_merged", True):
        # Adapter only (~100 MB instead of a 6.4 GB merged copy). load_causal_lm() merges it on load.
        final_model.save_pretrained(final_dir)
    else:
        if use_lora:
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
            "method": method,
            "train_split": train_split,
            "teacher_model": teacher_path,
            "select_by": select_by,
            "n_train_examples": len(train_ds),
            "n_val_examples": len(val_ds),
            "total_params": total_params,
            "trainable_params": trainable,
            "train_metrics": train_result.metrics,
            "val_rouge_by_epoch": val_cb.history if val_cb else None,
            "selected_epoch": val_cb.best_epoch if val_cb else None,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric,
            "global_steps": trainer.state.global_step,
            "peak_gpu_mem_gb": (
                round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
            ),
            # what the allocator actually held (allocated + fragmentation); this is what must fit
            "peak_gpu_mem_reserved_gb": (
                round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else None
            ),
            "final_model_dir": str(final_dir),
        }
    )
    save_json(info, RESULTS_DIR / run_name / "run_info.json")
    save_json(info, final_dir / "kd_run_info.json")
    save_json(trainer.state.log_history, RESULTS_DIR / run_name / "train_log.json")

    if not cfg.get("keep_checkpoints", False):
        shutil.rmtree(targs.output_dir, ignore_errors=True)
    print(f"[done] saved {final_dir}" + (f" (epoch {val_cb.best_epoch}, val ROUGE-L {val_cb.best:.2f})" if val_cb else ""))


if __name__ == "__main__":
    main()
