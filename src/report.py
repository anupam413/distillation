"""Final numbers, LaTeX tables and figures for the paper, from results/ (run on the laptop).

    python -m src.report                # test split: paper/numbers_test.md, paper/tables/*.tex, paper/figures/*.pdf
    python -m src.report --split val    # validation only: paper/numbers_val.md (to compare with the week-2 notes)

Needs only numpy and matplotlib, no torch, so any Python on the laptop runs it. The statistics are those
of src/significance.py, so the numbers agree:
- each example's ROUGE-L is averaged over the seeds of a group;
- a paired bootstrap over the 500 examples (10,000 resamples, seed 0) gives the 95% interval and a
  two-sided p;
- Holm's correction is applied within each family of related tests (the family is named in the output).
If results/benchmark.json (from slurm/benchmark.sbatch) exists, its speed and memory fill the main table.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("KD_RESULTS_DIR", REPO / "results"))
PAPER = Path(os.environ.get("KD_PAPER_DIR", REPO / "paper"))
N_BOOT = 10_000
N_TRAIN = 12_860
VOCAB = 128_256  # Llama-3 vocabulary
FRACTIONS = ["0.1", "0.25", "0.5", "1.0"]
METHODS = [("sft", "SFT", "S1_sft_f{f}_s*"), ("kd", "KD", "S2_kd_f{f}_s*"), ("seqkd", "SeqKD", "S3_seqkd_f{f}_s*")]
LABEL = {k: lab for k, lab, _ in METHODS}
PATTERN = {k: pat for k, _, pat in METHODS}
TEACHER, TEACHER_BASE, STUDENT_BASE = "T1v2_teacher_lora_3b", "T0_base_3b", "S0_base_1b"
SFT25 = "S1_sft_f0.25_s*"
TOPK = {  # RQ3, all at 25 % data: (label, T, k, run pattern); k = 0 means the full distribution
    "full_T2": ("full", 2, 0, "S2_kd_f0.25_s*"),
    "k100_T2": ("top-100", 2, 100, "S4_kdtop100_f0.25_s*"),
    "k10_T2": ("top-10", 2, 10, "S4_kdtop10_f0.25_s*"),
    "k1_T2": ("top-1", 2, 1, "S4_kdtop1_f0.25_s*"),
    "full_T1": ("full", 1, 0, "S2_kd_T1.0_f0.25_s*"),
    "k10_T1": ("top-10", 1, 10, "S4_kdtop10_T1.0_f0.25_s*"),
}
EP10 = {"sft": "S1_sft_f0.1_ep10_s*", "kd": "S2_kd_f0.1_ep10_s*", "seqkd": "S3_seqkd_f0.1_ep10_s*"}
CATEGORY_NAMES = {
    "brainstorming": "Brainstorming", "classification": "Classification", "closed_qa": "Closed QA",
    "creative_writing": "Creative writing", "general_qa": "General QA",
    "information_extraction": "Info.\\ extraction", "open_qa": "Open QA", "summarization": "Summarization",
}
# Figures: slots 1-3 of the reference categorical palette (validated for every pair, so the three can
# sit anywhere relative to each other), text inks for all text, a recessive grid. Markers double the
# colour, so the figures still read in grayscale print.
COLORS = {"sft": "#257de0", "kd": "#f47230", "seqkd": "#00b894"}
MARKERS = {"sft": "o", "kd": "s", "seqkd": "^"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Results and statistics
# --------------------------------------------------------------------------------------
class Data:
    def __init__(self, split: str):
        self.split = split
        self._scores: dict[str, dict] = {}

    def runs(self, pattern: str, need: str | None = None) -> list[str]:
        need = need or f"predictions_{self.split}.jsonl"
        return sorted(p.name for p in RESULTS.iterdir()
                      if p.is_dir() and fnmatch.fnmatchcase(p.name, pattern) and (p / need).exists())

    def group(self, pattern: str, split: str | None = None) -> dict | None:
        """Mean and SD over the runs (seeds) matching `pattern`, from their eval_<split>.json."""
        split = split or self.split
        ev = [read_json(RESULTS / r / f"eval_{split}.json") for r in self.runs(pattern, f"eval_{split}.json")]
        if not ev:
            return None
        rouge = [e["rougeL"] for e in ev]
        return {
            "runs": [e["name"] for e in ev], "n": len(ev), "mean": mean(rouge),
            "sd": stdev(rouge) if len(rouge) > 1 else None,
            "words": mean(e["avg_pred_words"] for e in ev), "ref_words": ev[0]["avg_ref_words"],
            "unfinished": (mean(100 * e["hit_max_new_tokens"] / e["n"] for e in ev)
                           if all("hit_max_new_tokens" in e for e in ev) else None),
            "cats": {c: mean(e["rougeL_by_category"][c] for e in ev) for c in ev[0]["rougeL_by_category"]},
            "n_by_cat": ev[0]["n_by_category"], "n_params": ev[0]["n_params"],
        }

    def scores(self, pattern: str) -> dict:
        """example id -> (ROUGE-L averaged over the matching runs, category); as in src/significance.py."""
        if pattern not in self._scores:
            runs = self.runs(pattern)
            if not runs:
                raise LookupError(pattern)
            per_run = [{r["id"]: (r["rougeL"], r["category"])
                        for r in read_jsonl(RESULTS / run / f"predictions_{self.split}.jsonl")} for run in runs]
            shared = set.intersection(*(set(d) for d in per_run))
            self._scores[pattern] = {i: (float(np.mean([d[i][0] for d in per_run])), per_run[0][i][1])
                                     for i in shared}
        return self._scores[pattern]


def bootstrap(diff: np.ndarray) -> tuple[float, float, float]:
    """95% CI and two-sided p for the mean of `diff`; identical to src/significance.paired_bootstrap."""
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high), float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


class Tests:
    """Paired comparisons, grouped into families for Holm's correction."""

    def __init__(self, data: Data):
        self.data = data
        self.rows: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.missing: list[str] = []

    def _add(self, family, tid, label, diff, a_mean, b_mean):
        low, high, p = bootstrap(diff)
        row = {"family": family, "id": tid, "label": label, "n": len(diff), "a": a_mean, "b": b_mean,
               "diff": float(diff.mean()), "low": low, "high": high, "p": p}
        self.rows.append(row)
        self.by_id[tid] = row

    def pair(self, family, tid, label, a, b, category=None):
        """A - B per example."""
        try:
            sa, sb = self.data.scores(a), self.data.scores(b)
        except LookupError as e:
            self.missing.append(f"{label}: no runs match {e}")
            return
        ids = sorted(set(sa) & set(sb), key=str)
        if category:
            ids = [i for i in ids if sa[i][1] == category]
        xa, xb = np.array([sa[i][0] for i in ids]), np.array([sb[i][0] for i in ids])
        self._add(family, tid, label, xa - xb, xa.mean(), xb.mean())

    def interaction(self, family, tid, label, a, b, c, d):
        """(A - B) - (C - D) per example: does a gap differ between two settings?"""
        try:
            s = [self.data.scores(p) for p in (a, b, c, d)]
        except LookupError as e:
            self.missing.append(f"{label}: no runs match {e}")
            return
        ids = sorted(set.intersection(*(set(x) for x in s)), key=str)
        g1 = np.array([s[0][i][0] - s[1][i][0] for i in ids])
        g2 = np.array([s[2][i][0] - s[3][i][0] for i in ids])
        self._add(family, tid, label, g1 - g2, g1.mean(), g2.mean())

    def finish(self):
        for fam in dict.fromkeys(r["family"] for r in self.rows):
            members = [r for r in self.rows if r["family"] == fam]
            for r, ph in zip(members, holm([r["p"] for r in members])):
                r["p_holm"], r["sig"] = ph, ph < 0.05

    def get(self, tid) -> dict | None:
        return self.by_id.get(tid)


def run_tests(data: Data) -> Tests:
    t = Tests(data)
    f100 = {k: PATTERN[k].format(f="1.0") for k in PATTERN}
    fam = "RQ1: methods at 100% data"
    t.pair(fam, "rq1_kd_sft", "KD vs SFT", f100["kd"], f100["sft"])
    t.pair(fam, "rq1_seqkd_sft", "SeqKD vs SFT", f100["seqkd"], f100["sft"])
    t.pair(fam, "rq1_kd_seqkd", "KD vs SeqKD", f100["kd"], f100["seqkd"])
    fam = "RQ1: teacher vs students (100% data)"
    for k in PATTERN:
        t.pair(fam, f"rq1_teacher_{k}", f"Teacher vs {LABEL[k]}", TEACHER, f100[k])
    fam = "RQ1: KD vs SFT per category (100% data; small n per category)"
    g = data.group(f100["kd"])
    for c in (g["cats"] if g else []):
        t.pair(fam, f"cat_{c}", f"KD vs SFT, {c}", f100["kd"], f100["sft"], category=c)

    for k in ("kd", "seqkd"):
        fam = f"RQ2: {LABEL[k]} vs SFT at each data budget"
        for f in FRACTIONS:
            t.pair(fam, f"rq2_{k}_{f}", f"{LABEL[k]} vs SFT, {float(f):.0%} data",
                   PATTERN[k].format(f=f), PATTERN["sft"].format(f=f))
    fam = "RQ2: KD vs SeqKD at each data budget"
    for f in FRACTIONS:
        t.pair(fam, f"rq2_kd_seqkd_{f}", f"KD vs SeqKD, {float(f):.0%} data",
               PATTERN["kd"].format(f=f), PATTERN["seqkd"].format(f=f))
    fam = "RQ2: does the gain over SFT change with data? (gain at 100% minus gain at 10%)"
    for k in ("kd", "seqkd"):
        t.interaction(fam, f"rq2_trend_{k}", f"{LABEL[k]}: gain at 100% - gain at 10%",
                      PATTERN[k].format(f="1.0"), PATTERN["sft"].format(f="1.0"),
                      PATTERN[k].format(f="0.1"), PATTERN["sft"].format(f="0.1"))
    fam = "RQ2: distilled student with less data vs SFT with all data"
    for k in ("kd", "seqkd"):
        for f in ("0.25", "0.5"):
            t.pair(fam, f"rq2_equiv_{k}_{f}", f"{LABEL[k]} {float(f):.0%} vs SFT 100%",
                   PATTERN[k].format(f=f), f100["sft"])

    fam = "RQ3: top-k vs full KD (25% data, T=2)"
    for key in ("k1_T2", "k10_T2", "k100_T2"):
        t.pair(fam, f"rq3_{key}_full", f"{TOPK[key][0]} vs full KD, T=2", TOPK[key][3], TOPK["full_T2"][3])
    fam = "RQ3: top-k vs SFT (25% data)"
    for key in ("k1_T2", "k10_T2", "k100_T2", "k10_T1", "full_T2", "full_T1"):
        lab, temp = TOPK[key][0], TOPK[key][1]
        t.pair(fam, f"rq3_{key}_sft", f"{lab} KD (T={temp}) vs SFT", TOPK[key][3], SFT25)
    fam = "RQ3: temperature control (25% data)"
    t.pair(fam, "rq3_k10_T1_full", "top-10 vs full KD, T=1", TOPK["k10_T1"][3], TOPK["full_T1"][3])
    t.interaction(fam, "rq3_interaction", "top-10 gap at T=1 minus gap at T=2",
                  TOPK["k10_T1"][3], TOPK["full_T1"][3], TOPK["k10_T2"][3], TOPK["full_T2"][3])
    t.pair(fam, "rq3_full_T1_T2", "full KD, T=1 vs T=2", TOPK["full_T1"][3], TOPK["full_T2"][3])

    ep3 = {k: PATTERN[k].format(f="0.1") for k in PATTERN}
    fam = "Control (10% data): 10 epochs, same schedule for all"
    for k in ("kd", "seqkd"):
        t.pair(fam, f"ep10_{k}_sft", f"{LABEL[k]} vs SFT, both 10 epochs", EP10[k], EP10["sft"])
    fam = "Control (10% data): 10 vs 3 epochs, same method"
    for k in PATTERN:
        t.pair(fam, f"ep10_vs_ep3_{k}", f"{LABEL[k]}: 10 vs 3 epochs", EP10[k], ep3[k])
    fam = "Control (10% data): each method at its best length (10 epochs vs SFT's 3)"
    for k in ("kd", "seqkd"):
        t.pair(fam, f"ep10_{k}_best", f"{LABEL[k]} 10 epochs vs SFT 3 epochs", EP10[k], ep3["sft"])
    t.finish()
    return t


def topk_mass(pattern: str) -> float | None:
    """Mean share of the (temperature-softened) teacher probability kept by top-k, from the training logs."""
    per_run = []
    for run in Data("val").runs(pattern, "train_log.json"):
        vals = [e["topk_mass"] for e in read_json(RESULTS / run / "train_log.json") if "topk_mass" in e]
        if vals:
            per_run.append(mean(vals))
    return mean(per_run) if per_run else None


def train_cost(pattern: str) -> dict | None:
    """Training wall-clock without the per-epoch validation generation (that is model selection, not training)."""
    infos = [read_json(RESULTS / r / "run_info.json") for r in Data("val").runs(pattern, "run_info.json")]
    infos = [i for i in infos if "train_metrics" in i]
    if not infos:
        return None
    secs = [i["train_metrics"]["train_runtime"] - sum(e.get("val_gen_seconds", 0) for e in i.get("val_rouge_by_epoch", []))
            for i in infos]
    steps = infos[0]["global_steps"]
    return {"n": len(infos), "steps": steps, "minutes": mean(secs) / 60, "sec_per_step": mean(secs) / steps}


def epoch_curves(pattern: str) -> np.ndarray | None:
    infos = [read_json(RESULTS / r / "run_info.json") for r in Data("val").runs(pattern, "run_info.json")]
    curves = [[e["val_rougeL"] for e in i["val_rouge_by_epoch"]] for i in infos if i.get("val_rouge_by_epoch")]
    return np.array(curves) if curves else None


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------
def fp(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ms(g: dict | None, tex: bool = False) -> str:
    if g is None:
        return "--" if tex else "missing"
    if g["sd"] is None:
        return f"{g['mean']:.2f}"
    return f"{g['mean']:.2f}{{\\scriptsize$\\pm${g['sd']:.2f}}}" if tex else f"{g['mean']:.2f} ± {g['sd']:.2f}"


def delta_tex(r: dict | None, digits: int = 2) -> str:
    if r is None:
        return "--"
    star = "$^{*}$" if r["sig"] else ""
    return f"${r['diff']:+.{digits}f}${star} {{\\scriptsize$[{r['low']:+.1f}, {r['high']:+.1f}]$}}"


def md_table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def bytes_per_token(k: int) -> str:
    """Storage of the teacher signal per answer token, if precomputed: fp16 probabilities (+ int32 ids for top-k)."""
    b = VOCAB * 2 if k == 0 else k * 6
    return f"{b / 1024:.0f} KB" if b >= 10_000 else f"{b} B"


def gb_per_million_tokens(k: int) -> float:
    return (VOCAB * 2 if k == 0 else k * 6) * 1e6 / 1e9


# --------------------------------------------------------------------------------------
# Markdown report (every number, both for writing and for checking)
# --------------------------------------------------------------------------------------
def write_markdown(data: Data, tests: Tests, bench: dict | None, path: Path) -> None:
    sp = data.split
    L = [f"# Results on the {sp} split", "",
         f"Generated by `python -m src.report --split {sp}` on {time.strftime('%Y-%m-%d %H:%M')} from `{RESULTS}`.",
         "ROUGE-L is mean ± SD over seeds. Tests: paired bootstrap over examples (10,000 resamples) on "
         "per-example scores averaged over seeds; p_Holm is corrected within each family; * = p_Holm < 0.05.", ""]

    L += ["## Groups", ""]
    rows = []
    groups = [("Teacher (3B + LoRA)", TEACHER), ("3B base", TEACHER_BASE), ("1B base", STUDENT_BASE)]
    groups += [(f"{LABEL[k]} {float(f):.0%}", PATTERN[k].format(f=f)) for f in FRACTIONS for k in PATTERN]
    groups += [(f"KD {v[0]} T={v[1]} 25%", v[3]) for v in TOPK.values() if v[2] or v[1] == 1]
    groups += [(f"{LABEL[k]} 10% ×10 epochs", EP10[k]) for k in EP10]
    for name, pat in groups:
        g = data.group(pat)
        if g is None:
            rows.append([name, pat, 0, "missing", "", "", ""])
            continue
        unf = f"{g['unfinished']:.1f}" if g["unfinished"] is not None else ""
        rows.append([name, pat, g["n"], ms(g), f"{g['words']:.1f}", unf, " ".join(f"{s:.2f}" for s in
                     [read_json(RESULTS / r / f"eval_{sp}.json")["rougeL"] for r in g["runs"]])])
    L += md_table(["group", "runs", "n", "ROUGE-L", "words", "unfinished %", "per run"], rows)
    if rows:
        L += [f"Reference answers average {data.group(TEACHER)['ref_words']:.1f} words on this split." if data.group(TEACHER) else "", ""]

    teacher, sft, kd = (data.group(TEACHER), data.group(PATTERN["sft"].format(f="1.0")),
                        data.group(PATTERN["kd"].format(f="1.0")))
    if teacher and sft and kd:
        seq = data.group(PATTERN["seqkd"].format(f="1.0"))
        L += [f"Share of the teacher-SFT gap closed at 100% data: KD {100 * (kd['mean'] - sft['mean']) / (teacher['mean'] - sft['mean']):.0f}%"
              + (f", SeqKD {100 * (seq['mean'] - sft['mean']) / (teacher['mean'] - sft['mean']):.0f}%" if seq else "")
              + f" (teacher {teacher['mean']:.2f}, SFT {sft['mean']:.2f}).", ""]

    L += ["## Tests", ""]
    for fam in dict.fromkeys(r["family"] for r in tests.rows):
        L += [f"### {fam}", ""]
        L += md_table(["comparison", "n", "A", "B", "A − B", "95% CI", "p", "p_Holm", ""],
                      [[r["label"], r["n"], f"{r['a']:.2f}", f"{r['b']:.2f}", f"{r['diff']:+.2f}",
                        f"[{r['low']:+.2f}, {r['high']:+.2f}]", fp(r["p"]), fp(r["p_holm"]), "*" if r["sig"] else ""]
                       for r in tests.rows if r["family"] == fam])
    L += ["For an interaction row, A and B are the two gaps being compared.", ""]
    if tests.missing:
        L += ["Skipped (no runs): " + "; ".join(tests.missing), ""]

    L += ["## RQ3: teacher probability kept and storage", ""]
    rows = []
    for key, (lab, temp, k, pat) in TOPK.items():
        g, m = data.group(pat), (1.0 if k == 0 else topk_mass(pat))
        rows.append([f"{lab} T={temp}", f"{m:.3f}" if m is not None else "", bytes_per_token(k),
                     f"{gb_per_million_tokens(k):.3g}", ms(g)])
    L += md_table(["variant", "teacher mass kept", "storage / token", "GB per 1M tokens", "ROUGE-L"], rows)
    L += ["Mass kept is measured during training at the run's temperature. Storage assumes the teacher signal is "
          "precomputed (fp16 probabilities, plus int32 token ids for top-k); our runs computed it online.", ""]

    L += ["## Repetition loops vs KL weight (validation, 25% data, seed 42; tuning runs)", ""]
    rows = []
    for name, run in [("Teacher", TEACHER), ("SFT (α=0)", "S1_sft_f0.25_s42"),
                      ("KD α=0.5 T=1", "K_kd_a0.5_T1.0_f0.25_s42"), ("KD α=0.5 T=2", "K_kd_a0.5_T2.0_f0.25_s42"),
                      ("KD α=1 T=1", "K_kd_a1.0_T1.0_f0.25_s42"), ("KD α=1 T=2", "K_kd_a1.0_T2.0_f0.25_s42"),
                      ("SeqKD", "S3_seqkd_f0.25_s42")]:
        g = data.group(run, split="val")
        rows.append([name, f"{g['mean']:.2f}", f"{g['words']:.1f}", f"{g['unfinished']:.1f}"] if g else [name, "missing", "", ""])
    L += md_table(["model", "ROUGE-L", "words", "unfinished %"], rows)
    rows = []
    for f in FRACTIONS:
        gs = [data.group(PATTERN[k].format(f=f)) for k in PATTERN]
        rows.append([f"{float(f):.0%}"] + [f"{g['unfinished']:.1f}" if g and g["unfinished"] is not None else "" for g in gs])
    L += [f"Unfinished answers (% hitting the 256-token limit), {sp}, mean over seeds:", ""]
    L += md_table(["data"] + [LABEL[k] for k in PATTERN], rows)

    L += ["## Training cost (wall-clock on one V100, without per-epoch validation generation)", ""]
    rows = []
    cost_rows = [("Teacher (LoRA)", TEACHER)] + [(f"{LABEL[k]} {float(f):.0%}", PATTERN[k].format(f=f))
                                                for f in FRACTIONS for k in PATTERN]
    cost_rows += [(f"KD {v[0]} T={v[1]} 25%", v[3]) for v in TOPK.values() if v[2]]
    cost_rows += [(f"{LABEL[k]} 10% ×10 epochs", EP10[k]) for k in EP10]
    for name, pat in cost_rows:
        c = train_cost(pat)
        rows.append([name, c["n"], c["steps"], f"{c['minutes']:.1f}", f"{c['sec_per_step']:.2f}"] if c else [name, 0, "", "", ""])
    L += md_table(["run", "n", "steps", "minutes", "s / step"], rows)

    L += ["## Inference benchmark", ""]
    if bench:
        rows = []
        for name, b in bench["models"].items():
            for bs, v in b["by_batch_size"].items():
                rows.append([name, f"{b['n_params'] / 1e9:.2f}B", b["weights_gb"], bs, v["tokens_per_sec"],
                             v["ms_per_token_per_sequence"], v["peak_gpu_mem_gb"]])
        L += [f"GPU: {bench['gpu']}; each prompt generates exactly {next(iter(bench['models'].values()))['new_tokens_per_prompt']} tokens.", ""]
        L += md_table(["model", "params", "weights GB", "batch", "tokens/s", "ms/token per sequence", "peak GB"], rows)
    else:
        L += ["results/benchmark.json not found: run `bash slurm/submit.sh slurm/benchmark.sbatch` and copy results/ back.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------------------
# LaTeX tables (tabular only; captions and labels live in main.tex so they can be edited freely)
# --------------------------------------------------------------------------------------
def write_tables(data: Data, tests: Tests, bench: dict | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    head = "% Generated by `python -m src.report`; rerunning overwrites this file. Edit captions in main.tex.\n"

    # Main results
    sb = bench["models"].get("student_1b") if bench else None
    tb = bench["models"].get("teacher_3b_lora") if bench else None

    def speed(b):
        if not b:
            return ["--", "--", "--"]
        one, big = b["by_batch_size"].get("1"), b["by_batch_size"].get("32")
        return [f"{one['tokens_per_sec']:.0f}" if one else "--", f"{big['tokens_per_sec']:.0f}" if big else "--",
                f"{big['peak_gpu_mem_gb']:.1f}" if big else "--"]

    rows = [("3B base", TEACHER_BASE, tb), ("Teacher: 3B + LoRA", TEACHER, tb), ("1B base", STUDENT_BASE, sb)]
    rows += [(f"1B {LABEL[k]}", PATTERN[k].format(f="1.0"), sb) for k in PATTERN]
    lines = [head, "\\begin{tabular}{lcccccc}", "\\toprule",
             "Model & Params & ROUGE-L & Unfin.\\,\\% & Tok/s (b=1) & Tok/s (b=32) & Mem (GB) \\\\", "\\midrule"]
    for i, (name, pat, b) in enumerate(rows):
        g = data.group(pat)
        if i == 3:
            lines.append("\\midrule")
        unf = f"{g['unfinished']:.1f}" if g and g["unfinished"] is not None else "--"
        params = f"{g['n_params'] / 1e9:.2f}B" if g else "--"
        lines.append(" & ".join([name, params, ms(g, tex=True), unf, *speed(b)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # RQ2
    lines = [head, "\\begin{tabular}{lcccccc}", "\\toprule",
             "Data & $n$ & SFT & KD & SeqKD & KD $-$ SFT & SeqKD $-$ SFT \\\\", "\\midrule"]
    for f in FRACTIONS:
        gs = [data.group(PATTERN[k].format(f=f)) for k in PATTERN]
        lines.append(" & ".join([f"{float(f):.0%}".replace("%", "\\%"), f"{round(float(f) * N_TRAIN):,}",
                                 *[ms(g, tex=True) for g in gs],
                                 delta_tex(tests.get(f"rq2_kd_{f}")), delta_tex(tests.get(f"rq2_seqkd_{f}"))]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "rq2_budget.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # RQ3
    sft = data.group(SFT25)
    lines = [head, "\\begin{tabular}{lcccccc}", "\\toprule",
             "Teacher signal & $\\tau$ & Mass kept & Storage/token & ROUGE-L & $\\Delta$ vs SFT & $\\Delta$ vs full KD \\\\",
             "\\midrule", f"SFT (no teacher) & -- & -- & -- & {ms(sft, tex=True)} & -- & -- \\\\", "\\midrule"]
    for key in ("full_T2", "k100_T2", "k10_T2", "k1_T2", "full_T1", "k10_T1"):
        lab, temp, k, pat = TOPK[key]
        if key == "full_T1":
            lines.append("\\midrule")
        g = data.group(pat)
        mass = 1.0 if k == 0 else topk_mass(pat)
        name = "Full distribution" if k == 0 else f"Top-{k}"
        vs_full = "--" if k == 0 else delta_tex(tests.get(f"rq3_{key}_full" if temp == 2 else "rq3_k10_T1_full"))
        lines.append(" & ".join([name, str(temp), f"{100 * mass:.0f}\\%" if mass is not None else "--",
                                 bytes_per_token(k), ms(g, tex=True), delta_tex(tests.get(f"rq3_{key}_sft")),
                                 vs_full]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "rq3_topk.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Per category at 100 %
    gs = {k: data.group(PATTERN[k].format(f="1.0")) for k in PATTERN}
    gt = data.group(TEACHER)
    if gs["kd"] and gs["sft"] and gt:
        lines = [head, "\\begin{tabular}{lccccc}", "\\toprule",
                 "Category ($n$) & SFT & KD & SeqKD & Teacher & KD $-$ SFT \\\\", "\\midrule"]
        for c in gs["kd"]["cats"]:
            vals = [f"{gs[k]['cats'][c]:.1f}" if gs[k] else "--" for k in PATTERN]
            lines.append(" & ".join([f"{CATEGORY_NAMES.get(c, c)} ({gs['kd']['n_by_cat'][c]})", *vals,
                                     f"{gt['cats'][c]:.1f}", delta_tex(tests.get(f"cat_{c}"), 1)]) + " \\\\")
        lines += ["\\midrule", " & ".join(["All (500)", *[f"{gs[k]['mean']:.1f}" for k in PATTERN], f"{gt['mean']:.1f}",
                                         delta_tex(tests.get("rq1_kd_sft"), 1)]) + " \\\\", "\\bottomrule", "\\end{tabular}"]
        (out / "categories.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Hyperparameters, from the configs stored with the runs
    ti = read_json(RESULTS / TEACHER / "run_info.json")
    si = read_json(RESULTS / data.group(PATTERN["kd"].format(f="1.0"))["runs"][0] / "run_info.json")
    tc, sc = ti["config"], si["config"]
    fp16 = "V100" in ti.get("gpu", "")

    def lr(x):
        m, e = f"{float(x):.0e}".split("e")
        return f"${int(m)}\\times10^{{{int(e)}}}$"

    rows = [
        ("Base model", tc["model_name"].split("/")[-1], sc["model_name"].split("/")[-1]),
        ("Fine-tuning", f"LoRA, $r{{=}}{tc['lora_r']}$, scale {tc['lora_alpha']}, dropout {tc['lora_dropout']}", "full"),
        ("LoRA targets", "all attention and MLP projections", "--"),
        ("Trainable params", f"{ti['trainable_params'] / 1e6:.1f}M ({100 * ti['trainable_params'] / ti['total_params']:.2f}\\%)",
         f"{si['trainable_params'] / 1e9:.2f}B (100\\%)"),
        ("Learning rate", lr(tc["learning_rate"]), lr(sc["learning_rate"])),
        ("Schedule", f"{tc['lr_scheduler']}, {100 * tc['warmup_ratio']:.0f}\\% warm-up", f"{sc['lr_scheduler']}, {100 * sc['warmup_ratio']:.0f}\\% warm-up"),
        ("Epochs", str(tc["epochs"]), f"{sc['epochs']} (10 in one control)"),
        ("Batch (per GPU $\\times$ accum.)", f"{tc['per_device_train_batch_size'] * tc['gradient_accumulation_steps']} "
         f"({tc['per_device_train_batch_size']}$\\times${tc['gradient_accumulation_steps']})",
         f"{sc['per_device_train_batch_size'] * sc['gradient_accumulation_steps']} "
         f"({sc['per_device_train_batch_size']}$\\times${sc['gradient_accumulation_steps']})"),
        ("Max sequence length", str(tc["max_len"]), str(sc["max_len"])),
        ("Weight decay", str(tc["weight_decay"]), str(sc["weight_decay"])),
        ("Precision", "fp16 base, fp32 adapter" if fp16 else "bf16 base, fp32 adapter",
         "fp32 weights, fp16 autocast" if fp16 else "fp32 weights, bf16 autocast"),
        ("Epoch kept", "best validation ROUGE-L", "best validation ROUGE-L"),
        ("KD weight $\\alpha$, temperature $\\tau$", "--", f"{sc['kd_alpha']}, {sc['kd_temperature']:g}"),
        ("Seeds", "1", "3 (42, 43, 44)"),
    ]
    lines = [head, "\\begin{tabular}{lll}", "\\toprule", " & Teacher & Students \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    (out / "hyperparams.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Figures (paper: serif, one IEEE column; --slides: sans, wide, on the slide background)
# --------------------------------------------------------------------------------------
SLIDE_BG = "#F7F6F2"  # the presentation's light background, so slide figures blend into the slide
_K = 1.0  # size factor for text and marks: 1 for the paper, 2 for slides


def _k(x: float) -> float:
    return x * _K


def _lw(x: float) -> float:
    return x * _K ** 0.75  # lines grow a little less than text, so they don't look heavy on slides


def _setup_matplotlib(slides: bool = False):
    global _K
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    base = 16 if slides else 8
    _K = base / 8
    bg = SLIDE_BG if slides else "white"
    plt.rcParams.update({
        "font.family": "sans-serif" if slides else "serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "dejavusans" if slides else "stix",
        "font.size": base, "axes.labelsize": base, "xtick.labelsize": base - _K, "ytick.labelsize": base - _K,
        "legend.fontsize": base - _K, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200 if slides else 300,
        "text.color": INK, "axes.labelcolor": INK,
        "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
    })
    return plt


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(_lw(0.6))
    ax.tick_params(colors=INK2, labelcolor=INK, width=_lw(0.6), length=_k(2.5))
    ax.grid(axis="y", color=GRID, lw=_lw(0.5))
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str, slides: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    if not slides:
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02 * _K)


def _budget_axis(ax, x, label=None):
    from matplotlib.ticker import NullLocator

    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(x[0] / 1.25, x[-1] * 1.25)
    ax.set_xlabel(label or f"Student training data (% of {N_TRAIN:,} examples)")


def fig_rq2(data: Data, tests: Tests, out: Path, slides: bool = False):
    plt = _setup_matplotlib(slides)
    x = [float(f) * 100 for f in FRACTIONS]
    if slides:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0),
                                       gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.1), sharex=True,
                                       gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.1})
    for key, label, pat in METHODS:
        gs = [data.group(pat.format(f=f)) for f in FRACTIONS]
        if any(g is None for g in gs):
            continue
        ax1.errorbar(x, [g["mean"] for g in gs], yerr=[g["sd"] or 0 for g in gs], color=COLORS[key],
                     marker=MARKERS[key], ms=_k(5), lw=_lw(1.5), capsize=_k(2), elinewidth=_lw(0.9), mec="white",
                     mew=_lw(0.7), label=label, zorder=3)
    t = data.group(TEACHER)
    if t:
        ax1.axhline(t["mean"], color=INK2, lw=_lw(0.9), ls=(0, (4, 3)), zorder=1)
        ax1.text(x[0] * 1.25, t["mean"] + 0.08, f"Teacher: 3B + LoRA, all data ({t['mean']:.1f})", color=INK2,
                 fontsize=_k(7), va="bottom")
        ax1.set_ylim(top=t["mean"] + 0.55)
    ax1.set_ylabel(f"ROUGE-L ({data.split})")
    ax1.legend(loc="lower right", frameon=False, handlelength=2.2)

    for j, key in enumerate(("kd", "seqkd")):
        for f, xx in zip(FRACTIONS, x):
            r = tests.get(f"rq2_{key}_{f}")
            if r is None:
                continue
            xx = xx * (0.95 if j == 0 else 1.05)
            ax2.errorbar([xx], [r["diff"]], yerr=[[r["diff"] - r["low"]], [r["high"] - r["diff"]]],
                         color=COLORS[key], marker=MARKERS[key], ms=_k(5), capsize=_k(2), elinewidth=_lw(0.9),
                         mew=_lw(1.0), mfc=COLORS[key] if r["sig"] else "white", mec=COLORS[key], zorder=3)
        pts = [(xx * (0.95 if j == 0 else 1.05), tests.get(f"rq2_{key}_{f}")) for f, xx in zip(FRACTIONS, x)]
        ax2.plot([p[0] for p in pts if p[1]], [p[1]["diff"] for p in pts if p[1]], color=COLORS[key], lw=_lw(1.0),
                 alpha=0.6, zorder=2)
    ax2.axhline(0, color=INK2, lw=_lw(0.8), zorder=1)
    if slides:
        ax2.set_ylabel("Gain over SFT (ROUGE-L)")
        ax2.text(0.02, 0.03, "filled: significant after Holm correction", transform=ax2.transAxes,
                 fontsize=_k(6.5), color=INK2)
        _budget_axis(ax1, x, f"Student data (% of {N_TRAIN:,} examples)")
        _budget_axis(ax2, x, "Student data (%)")
    else:
        ax2.set_ylabel("Gain over SFT")
        ax1.text(0.01, 0.98, "(a)", transform=ax1.transAxes, va="top", fontsize=8)
        ax2.text(0.01, 0.98, "(b)", transform=ax2.transAxes, va="top", fontsize=8)
        _budget_axis(ax2, x)
    for ax in (ax1, ax2):
        _style(ax)
    _save(fig, out, "rq2_data_budget", slides)
    plt.close(fig)


def fig_rq3(data: Data, out: Path, slides: bool = False):
    plt = _setup_matplotlib(slides)
    fig, ax = plt.subplots(figsize=(10, 5.0) if slides else (3.5, 2.3))
    layout = [("k1_T2", 0), ("k10_T2", 1), ("k100_T2", 2), ("full_T2", 3), ("k10_T1", 4.6), ("full_T1", 5.6)]
    sft = data.group(SFT25)
    ticks = []
    for key, xx in layout:
        lab, temp, k, pat = TOPK[key]
        g = data.group(pat)
        mass = 1.0 if k == 0 else topk_mass(pat)
        ticks.append(f"{lab}\n{100 * mass:.0f}%" if mass is not None else lab)
        if g is None:
            continue
        ax.errorbar([xx], [g["mean"]], yerr=[g["sd"] or 0], color=COLORS["kd"], marker=MARKERS["kd"], ms=_k(5.5),
                    capsize=_k(2), elinewidth=_lw(0.9), mec="white", mew=_lw(0.7), zorder=3)
    if sft:
        ax.axhline(sft["mean"], color=COLORS["sft"], lw=_lw(1.0), ls=(0, (4, 3)), zorder=1)
        ax.text(3.72, sft["mean"] + 0.03, "SFT", ha="right", va="bottom", fontsize=_k(7), color=INK2)
    ax.axvline(3.8, color=GRID, lw=_lw(0.8))
    ax.set_xticks([p for _, p in layout])
    ax.set_xticklabels(ticks)
    ax.set_xlim(-0.5, 6.1)
    ax.text(-0.55, -0.093, "mass kept", transform=ax.get_xaxis_transform(), ha="right", va="top",
            fontsize=_k(6.5), color=INK2)
    for txt, xx in (("$\\tau = 2$", 1.5), ("$\\tau = 1$", 5.1)):
        ax.text(xx, -0.24 if slides else -0.27, txt, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=_k(8))
    ax.set_ylabel(f"ROUGE-L ({data.split})")
    _style(ax)
    _save(fig, out, "rq3_topk", slides)
    plt.close(fig)


def fig_epochs(out: Path, slides: bool = False):
    plt = _setup_matplotlib(slides)
    fig, ax = plt.subplots(figsize=(10, 5.0) if slides else (3.5, 2.2))
    for key in ("sft", "kd", "seqkd"):
        arr = epoch_curves(EP10[key])
        if arr is None:
            continue
        ep = np.arange(1, arr.shape[1] + 1)
        m = arr.mean(0)
        s = arr.std(0, ddof=1) if len(arr) > 1 else np.zeros_like(m)
        ax.fill_between(ep, m - s, m + s, color=COLORS[key], alpha=0.15, lw=0)
        ax.plot(ep, m, color=COLORS[key], marker=MARKERS[key], ms=_k(4.5), lw=_lw(1.5), mec="white", mew=_lw(0.7),
                label=LABEL[key])
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Epoch (10% data, cosine schedule over 10 epochs)")
    ax.set_ylabel("ROUGE-L (val)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=False)
    _style(ax)
    _save(fig, out, "epochs_10pct", slides)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--slides", action="store_true",
                    help="also draw the figures for the presentation: paper/figures/slides/*.png")
    args = ap.parse_args()

    data = Data(args.split)
    tests = run_tests(data)
    bench_path = RESULTS / "benchmark.json"
    bench = read_json(bench_path) if bench_path.exists() else None

    md = PAPER / f"numbers_{args.split}.md"
    write_markdown(data, tests, bench, md)
    print(f"wrote {md}")
    if args.split == "test":  # the paper reports test; validation is only for checking against earlier notes
        write_tables(data, tests, bench, PAPER / "tables")
        fig_rq2(data, tests, PAPER / "figures")
        fig_rq3(data, PAPER / "figures")
        fig_epochs(PAPER / "figures")
        print(f"wrote {PAPER / 'tables'} and {PAPER / 'figures'}")
        if args.slides:
            out = PAPER / "figures" / "slides"
            fig_rq2(data, tests, out, slides=True)
            fig_rq3(data, out, slides=True)
            fig_epochs(out, slides=True)
            print(f"wrote {out}")
    if tests.missing:
        print("skipped tests (no runs): " + "; ".join(tests.missing))
    if bench is None:
        print("no results/benchmark.json yet: the speed columns of the main table show '--'")


if __name__ == "__main__":
    main()
