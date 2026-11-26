# Week 1 runbook

**Goal by the end of the week:**
- the data split is fixed
- validation scores exist for the base models (S0, T0)
- the teacher (T1) is trained and scored
- the student's learning rate (S1) is chosen
- Related Work and Method are drafted

Time estimates below are rough guesses for one A100. Your GPU may be faster or slower.

---

## 0. Hugging Face access (do this first; approval can take a few hours)

1. Log in at huggingface.co, open <https://huggingface.co/meta-llama/Llama-3.2-1B> and accept the license form. One approval covers the Llama 3.2 collection, including 3B. Check that <https://huggingface.co/meta-llama/Llama-3.2-3B> shows access granted too.
2. Go to **Settings → Access Tokens** and create a **Read** token.

## 1. Put the code on the cluster

**Option A (recommended).** Use git. Every result then records the exact code version it came from.
```bash
# on your laptop, in this folder
git init -b main
git add .
git commit -m "Week 1 scaffold"
# create an empty PRIVATE repository on GitHub, then:
git remote add origin <your-repo-url>
git push -u origin main

# on the HPC login node
git clone <your-repo-url> ~/kd-llama && cd ~/kd-llama
```
**Option B.** Copy the folder directly: `scp -r final <user>@<cluster>:~/kd-llama`

## 2. Fill in `hpc/cluster.env` (on the cluster)

This is the only file with cluster-specific settings. The comments at its top list the commands that tell you what to put:
- `sinfo -o "%P %G %l"` shows partitions, GPU types and time limits
- `module avail` shows the conda and CUDA module names
- `df -h /scratch` shows where you have space

Point `KD_SCRATCH` at scratch or project storage, not `$HOME`. You'll need about 100 GB at peak.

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

## 5. Smoke test (one GPU, ~5 min plus queue time)
```bash
bash slurm/submit.sh slurm/smoke_test.sbatch
squeue -u $USER                      # wait for it to finish
cat logs/kd-smoke-*.out
```
Check the output for:
- the GPU name and `bf16: True`
- a sensible generated answer
- a loss of about 1.5–3
- the line **`SMOKE TEST PASSED`**

Also note the GPU memory. If it is under 40 GB, read the troubleshooting table at the end first.

## 6. Submit the week-1 jobs (they can all run at the same time)
```bash
bash slurm/submit.sh slurm/eval_base.sbatch       # S0 (1B base) + T0 (3B base); ~10–20 min each
bash slurm/submit.sh slurm/train_teacher.sbatch   # T1 teacher: LoRA, merge, evaluate; ~1–3 h
bash slurm/submit.sh slurm/sft_lr_sweep.sbatch    # S1 at 4 learning rates; ~1–2 h each
```
Monitor with:
- `squeue -u $USER` to see what's running
- `tail -f logs/<file>.out` to follow a job's log
- `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` to see how a job ended

If a job hits its time limit, **resubmit the same command**. Training picks up from the last checkpoint, and runs that already finished are skipped.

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

## 8. Save the results
`results/` holds small JSON files. Commit them from the cluster:
```bash
git add results data/split_stats.json configs
git commit -m "Week 1 results"
git push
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
| A compute node can't find the model (offline error) | The model isn't in the cache, or `HF_HOME` differs between the login node and the job. Rerun `bash hpc/download_assets.sh` and confirm `HF_HOME` points to scratch. |
| Job killed at the time limit | Resubmit the same command. Training resumes automatically. |
| `$'\r': command not found` | The scripts have Windows line endings. Fix with `sed -i 's/\r$//' hpc/*.sh hpc/*.env slurm/*` |
| Disk quota exceeded | Check that `KD_SCRATCH` and `HF_HOME` point to scratch. Use `du -sh ~/.cache ~/.conda` to find large folders in your home directory. |
| Warnings about an "incorrect regex pattern / `fix_mistral_regex`", or "missing keys ... `lm_head.weight`" | Both are harmless. The first is a false alarm in recent transformers versions; I checked that the saved tokenizer gives identical tokens on all 500 validation examples. The second appears because Llama 3.2 shares its input and output embedding weights, so `lm_head.weight` is never stored separately. |
| V100 or a GPU with less than 40 GB | The code switches to fp16 automatically on GPUs without bf16. Fully fine-tuning the 1B student needs about 30 GB at batch size 8, so use batch size 4 on a 32 GB GPU. On a 16 GB GPU, the student needs LoRA instead. |
