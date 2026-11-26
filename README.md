This is the final project for my course Advanced Artificial Intelligence and I am trying to do a knowledge distillation models along with the comparison with the Teacher Model for LLMs. 

I am planning to take a foundational model such as Llama 3 1B from huggingface, train in some data using PEFT and LORA. Then use that model as a teacher model to train a student model and compare the both using standarized metrics.

## Setup
- Teacher: Llama-3.2-3B + LoRA, fine-tuned on databricks-dolly-15k
- Student: Llama-3.2-1B, trained with plain fine-tuning (baseline) or distillation from the teacher
- Research questions: does distillation beat fine-tuning, how does that change with less data, and how much of the teacher's output the student needs (top-k)

**Start here:** [docs/WEEK1.md](docs/WEEK1.md)

## Repository layout
```
configs/   experiment settings (one YAML per run type)
src/       prepare_data, train, evaluate, smoke_test, collect_results
hpc/       cluster.env (edit this), setup_env.sh, download_assets.sh, activate.sh
slurm/     submit.sh + one .sbatch per job
results/   small JSON results per run (commit these)
paper/     IEEE paper skeleton (main.tex, refs.bib)
docs/      weekly runbooks
```