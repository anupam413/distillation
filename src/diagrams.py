"""Method diagram for the paper: paper/figures/pipeline.pdf (+ .png to preview).

    python -m src.diagrams

Needs only matplotlib. Colours match the result figures (src/report.py): SFT blue, KD orange, SeqKD aqua,
the teacher in neutral grey. Edit the text in BOXES and rerun; positions are in a 100 x 36 grid.
"""
from __future__ import annotations

import os
from pathlib import Path

from src.report import COLORS, INK, INK2, _setup_matplotlib

PAPER = Path(os.environ.get("KD_PAPER_DIR", Path(__file__).resolve().parent.parent / "paper"))
GREY = "#8a8a8a"
TINT = {"sft": "#e9f2fc", "kd": "#fdeee6", "seqkd": "#e0f6f1", "grey": "#f2f2f2", "white": "#ffffff"}

# Columns: data/teacher | training targets | students | selection/evaluation.
# name: (x0, y0, width, height, edge colour, fill, text)
ROWS = {"sft": (17, 6.0), "kd": (8.25, 7.75), "seq": (0.75, 6.5)}  # (y0, height) of the three method rows
BOXES = {
    "data": (0, 26, 17, 9, GREY, "grey", "Dolly-15k\ntraining set\n12,860 examples"),
    "teacher": (0, 1, 17, 19, GREY, "grey",
                "Teacher\nLlama-3.2-3B\n+ LoRA ($r$ = 16)\ntrained on all data;\nadapter merged,\nthen frozen"),
    "budget": (23, 26, 20, 9, GREY, "white", "Student data budget\nnested subsets\n10 / 25 / 50 / 100%"),
    "init": (49, 26, 20, 9, GREY, "white", "Student initialisation\nLlama-3.2-1B base\n3 seeds per setting"),
    "sig_sft": (23, ROWS["sft"][0], 20, ROWS["sft"][1], COLORS["sft"], "sft", "Reference answers"),
    "sig_kd": (23, ROWS["kd"][0], 20, ROWS["kd"][1], COLORS["kd"], "kd", "Teacher token\ndistributions $p_T^{\\tau}$, online\n(full or top-$k$)"),
    "sig_seq": (23, ROWS["seq"][0], 20, ROWS["seq"][1], COLORS["seqkd"], "seqkd", "Teacher's greedy answers\n(unfinished $\\rightarrow$ reference)"),
    "sft": (49, ROWS["sft"][0], 20, ROWS["sft"][1], COLORS["sft"], "sft", "SFT: CE"),
    "kd": (49, ROWS["kd"][0], 20, ROWS["kd"][1], COLORS["kd"], "kd", "Word-level KD:\n$(1-\\alpha)\\,$CE$\\,+\\,\\alpha\\tau^2\\,$KL"),
    "seq": (49, ROWS["seq"][0], 20, ROWS["seq"][1], COLORS["seqkd"], "seqkd", "SeqKD: CE on\nteacher answers"),
    "select": (75, 14, 25, 10, GREY, "white", "Model selection\nafter every epoch, keep the\nbest validation ROUGE-L"),
    "test": (75, 1, 25, 10, GREY, "white", "Evaluation on test (500)\nROUGE-L, paired bootstrap,\nspeed and memory"),
}
# Dashed groups: the three training targets, and the three students (same data, steps, settings, seeds).
GROUPS = {"targets": (22, 0, 22, 24), "students": (48, 0, 22, 24)}


def mid_y(name):
    return BOXES[name][1] + BOXES[name][3] / 2


# Straight arrows: (start, end, label)
ARROWS = [
    ((8.5, 26), (8.5, 20), "100%"),                     # data -> teacher
    ((17, 30.5), (23, 30.5), ""),                       # data -> student data budget
    ((33, 26), (33, 24), ""),                           # budget -> targets group
    ((59, 26), (59, 24), ""),                           # initialisation -> students group
    ((17, mid_y("sig_kd")), (23, mid_y("sig_kd")), ""),    # teacher -> token distributions
    ((17, mid_y("sig_seq")), (23, mid_y("sig_seq")), ""),  # teacher -> greedy answers
    *[((43, mid_y(s)), (49, mid_y(s)), "") for s in ("sig_sft", "sig_kd", "sig_seq")],
    ((70, 19), (75, 19), ""),                           # students -> model selection
    ((87.5, 14), (87.5, 11), ""),                       # selection -> test
]


def main() -> None:
    plt = _setup_matplotlib()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-0.5, 36.5)
    ax.axis("off")

    def arrow(p, q, label=""):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2,
                                     shrinkA=1, shrinkB=1, connectionstyle="arc3,rad=0"))
        if label:
            ax.text((p[0] + q[0]) / 2 + 0.8, (p[1] + q[1]) / 2, label, fontsize=6.5, color=INK2, va="center")

    for x0, y0, w, h in GROUPS.values():
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="none", ec=INK2, lw=0.6, ls=(0, (3, 2))))
    for x0, y0, w, h, ec, fill, text in BOXES.values():
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=TINT[fill], ec=ec, lw=1.0))
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7, color=INK, linespacing=1.25)
    for p, q, label in ARROWS:
        arrow(p, q, label)

    out = PAPER / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "pipeline.png", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {out / 'pipeline.pdf'}")


if __name__ == "__main__":
    main()
