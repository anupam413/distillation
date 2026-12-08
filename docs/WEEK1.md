# Week 1 runbook

**Goal by the end of the week:**
- the data split is fixed
- validation scores exist for the base models (S0, T0)
- the teacher (T1) is trained and scored
- the student's learning rate (S1) is chosen
- Related Work and Method are drafted

Time estimates below are rough guesses for one V100 (32 GB), the GPU on this cluster.

---

## 0. Hugging Face access (do this first; approval can take a few hours)

1. Log in at huggingface.co, open <https://huggingface.co/meta-llama/Llama-3.2-1B> and accept the license form. One approval covers the Llama 3.2 collection, including 3B. Check that <https://huggingface.co/meta-llama/Llama-3.2-3B> shows access granted too.
2. Go to **Settings → Access Tokens** and create a **Read** token.

## 1. Copy the code to the cluster with scp

On the cluster, create the folder once: `mkdir -p ~/distillation`

On your laptop (PowerShell), copy the project into it. Run the same command again whenever the code changes; it overwrites the code but leaves `data/`, `results/` and `logs/` on the cluster alone.
```powershell
cd C:\Users\anupa\Desktop\MS\algo\final
scp -r src configs hpc slurm docs paper requirements.txt requirements-eval.txt README.md <you>@<cluster>:~/distillation/
```
Use the same `<you>@<cluster>` you normally use with scp. Then, on the cluster, make sure the scripts have Unix line endings:
```bash
cd ~/distillation && sed -i 's/\r$//' hpc/*.sh hpc/*.env slurm/*
```

## 2. Free space in your home directory (about 20 GB needed)

`hpc/cluster.env` is already filled in for this cluster and keeps everything in your home directory:
- the Python environment in `~/kd/env`
- models in the Hugging Face cache, `~/.cache/huggingface`
- outputs in `~/kd/outputs`

The project is set up to stay around 20 GB at peak:
- the teacher is saved as a LoRA adapter only
- students write no mid-run checkpoints
- learning-rate sweep models are deleted once they're scored

`setup_env.sh` refuses to start with less than 20 GB free. Check what can go:
```bash
df -h ~                                          # free space
du -sh ~/.cache/* 2>/dev/null | sort -h          # caches
ls ~/.cache/huggingface/hub 2>/dev/null          # models already downloaded (reused if Llama-3.2 is there)
conda clean --all --dry-run | tail -5            # what conda's cleanup would remove
```
These are always safe to remove, because they are only download caches:
```bash
conda clean --all -y          # cached conda packages; your environments are not touched
rm -rf ~/.cache/pip           # cached pip downloads
```
Anything else, such as old models in `~/.cache/huggingface` or `~/model`, belongs to your other projects, so that's your call.

## 3. Create the Python environment (login node, ~10 min)
```bash
bash hpc/setup_env.sh
```

## 4. Log in to Hugging Face, download models and build the data split (login node, ~10 min, ~9 GB)
```bash
source hpc/activate.sh
hf auth login                 # paste the Read token (older versions: huggingface-cli login)
bash hpc/download_assets.sh
```
The script prints the split statistics. Expect roughly 13–14k training examples, 500 validation and 500 test, spread across 8 categories. They are saved to `data/split_stats.json`, which you'll quote in the paper.

## 5. Smoke test (one GPU, ~10–15 min plus queue time)
```bash
bash slurm/submit.sh slurm/smoke_test.sbatch
squeue -u $USER                      # wait for it to finish
cat logs/kd-smoke-*.out
```
Part 1 checks the environment. Look for:
- `native bf16: False` and `training precision: torch.float16`. The V100 has no hardware bf16, so fp16 is correct here.
- a loss of about 1.5–3
- `SMOKE TEST PASSED`

The generated text in part 1 is expected to be poor. A base model doesn't follow instructions yet and often just repeats the prompt. Evaluation cuts each output at the first `###`, so this repetition is what the S0/T0 baselines measure.

Part 2 runs the real training code for 4 steps on both setups (the 3B LoRA teacher and the 1B full fine-tune), then deletes what it saved. Look for:
- loss values that are numbers, not `nan`. In the first 1–2 steps, `grad_norm` may show `nan`/`inf` and you may see a warning about `lr_scheduler.step()`. That is the fp16 loss scaler calibrating, not an error.
- a ROUGE-L line from the 16-example evaluation of the teacher adapter
- the summary's peak GPU memory for `smoke_sft`, which should be clearly under 32 GB (expect ~20–28 GB)
- **`ALL SMOKE CHECKS PASSED`**

## 6. Submit the week-1 jobs (they can all run at the same time)
```bash
bash slurm/submit.sh slurm/eval_base.sbatch       # S0 (1B base) + T0 (3B base); ~10–20 min each
bash slurm/submit.sh slurm/train_teacher.sbatch   # T1 teacher: LoRA, evaluate; ~2–2.5 h (measured 4.8 s/step x 1,206 steps)
bash slurm/submit.sh slurm/sft_lr_sweep.sbatch    # S1 at 4 learning rates, 2 at a time; ~1–1.25 h each (2.3 s/step)
```
Monitor with:
- `squeue -u $USER` to see what's running
- `tail -f logs/<file>.out` to follow a job's log
- `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` to see how a job ended

If a job hits its time limit, **resubmit the same command**. Runs that already finished are skipped. The teacher resumes from its last checkpoint; a student run starts over, because student checkpoints are turned off to save disk space.

## 7. Read the results
```bash
python -m src.collect_results                         # every run, validation split
python -m src.collect_results --filter S1_ --sort rougeL
```
- Put the best S1 learning rate into `configs/student_sft.yaml` (`learning_rate:`). Week 2 reuses it.
- If the best learning rate is at either end of the sweep (5e-6 or 5e-5), extend the sweep in that direction before settling on it.

**Sanity checks:**
- Fine-tuning helps: T1 beats T0 and S1 beats S0 by a clear margin.
- The teacher beats the student: T1 > S1. If it doesn't, there is nothing to distill, so stop and investigate.
- Scores are in a plausible range. Published work reports fine-tuned models in roughly the mid-20s ROUGE-L on Dolly. Base models score lower and tend to give long, rambling answers (compare `avg_pred_words` with `avg_ref_words`).
- Answers look sensible. Open `results/<run>/predictions_val.jsonl` and read about 10 answers per model.
- Training behaved. In `results/<run>/train_log.json`, validation loss (`eval_loss`) should fall. If it rises sharply in epoch 3, the model is overfitting.

## 8. Copy the results back to your laptop
`results/` holds small JSON files: scores, per-example predictions and training curves. Copy them, plus the split statistics, into the project folder on your laptop (PowerShell). That way they're backed up, and Claude can read them directly:
```powershell
cd C:\Users\anupa\Desktop\MS\algo\final
scp -r <you>@<cluster>:~/distillation/results .
mkdir data -Force; scp <you>@<cluster>:~/distillation/data/split_stats.json data/
```

## 9. Paper work while jobs run
- [ ] Read and take notes on: Hinton 2015, Kim & Rush 2016, MiniLLM, GKD, DistiLLM, Stanton et al. 2021, Busbridge et al. 2025, LoRA. Write one paragraph each: what they did, what they found, and how it relates to RQ1–RQ3.
- [ ] Draft **Section II, Related Work**, in `paper/main.tex`. Outline comments are already in place.
- [ ] Draft **Section III, Method**. The equations are in place; add the prose around them.
- [ ] Check each `paper/refs.bib` entry against Google Scholar, DBLP or the ACL Anthology, especially those marked VERIFY.
- [ ] Sketch Figure 1, the pipeline diagram.

## End-of-week checklist
- [ ] `data/split_stats.json` exists
- [ ] Validation ROUGE-L for S0, T0 and T1
- [ ] S1 learning rate chosen and written into `configs/student_sft.yaml`
- [ ] Related Work and Method drafted
- [ ] GPU type, memory and GPU-hours used noted down (for the paper's compute section)

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `cuda available: False` | Either the job didn't get a GPU (check `SLURM_GPU_ARGS`) or the torch build is too new for the driver. In `nvidia-smi`, if "CUDA Version" is below 12, set `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118` and rerun `setup_env.sh`. |
| `CUDA out of memory` | Halve `per_device_train_batch_size` and double `gradient_accumulation_steps` in the config. The effective batch stays at 32. Make the same change in both configs so the runs stay comparable. |
| 401 / 403 / "gated repo" | The license isn't approved yet, or you aren't logged in (`hf auth login`) on that machine. |
| A compute node can't find the model (offline error) | The model isn't in the cache, or `HF_HOME` differs between the login node and the job. Run `source hpc/activate.sh && echo $HF_HOME` (it should print `~/.cache/huggingface`), then rerun `bash hpc/download_assets.sh`. |
| Job killed at the time limit | Resubmit the same command. Training resumes automatically. |
| `$'\r': command not found` | The scripts have Windows line endings. Fix with `sed -i 's/\r$//' hpc/*.sh hpc/*.env slurm/*` |
| Disk quota exceeded | Run `du -sh ~/kd/* ~/.cache/*` to see what grew. Sweep models are deleted automatically, but a crashed job can leave one in `~/kd/outputs/<run>`; delete those by hand. |
| Warnings about an "incorrect regex pattern / `fix_mistral_regex`", or "missing keys ... `lm_head.weight`" | Both are harmless. The first is a false alarm in recent transformers versions; I checked that the saved tokenizer gives identical tokens on all 500 validation examples. The second appears because Llama 3.2 shares its input and output embedding weights, so `lm_head.weight` is never stored separately. |
| V100 or a GPU with less than 40 GB | The code uses fp16 automatically on GPUs without hardware bf16 (compute capability below 8.0). The configs already use batch 4 × accumulation 8, which fits a 32 GB V100. If `smoke_sft` reports out-of-memory, set `per_device_train_batch_size: 2` and `gradient_accumulation_steps: 16` in both configs, so the effective batch stays 32. On a 16 GB GPU, the student needs LoRA instead. |
