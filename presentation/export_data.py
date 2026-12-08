"""Chart data for the PowerPoint deck, from results/ (test split), using the same statistics as src/report.py.

    python -m presentation.export_data      # writes presentation/chart_data.json

build_deck.js reads that file, so after any change to results/ rerun this and then `node presentation/build_deck.js`.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.report import (CATEGORY_NAMES, EP10, FRACTIONS, METHODS, SFT25, TEACHER, TOPK, Data, epoch_curves,
                        run_tests, topk_mass)

OUT = Path(__file__).resolve().parent / "chart_data.json"


def test_row(r: dict | None) -> dict | None:
    if r is None:
        return None
    return {k: r[k] for k in ("diff", "low", "high", "p", "p_holm", "sig")}


def main() -> None:
    data = Data("test")
    tests = run_tests(data)
    out: dict = {"fractions": [float(f) * 100 for f in FRACTIONS]}

    out["budget"] = {}
    for key, label, pat in METHODS:
        gs = [data.group(pat.format(f=f)) for f in FRACTIONS]
        out["budget"][key] = {"label": label, "mean": [g["mean"] for g in gs], "sd": [g["sd"] for g in gs]}
    out["teacher"] = data.group(TEACHER)["mean"]
    out["gain"] = {k: [test_row(tests.get(f"rq2_{k}_{f}")) for f in FRACTIONS] for k in ("kd", "seqkd")}
    out["trend"] = {k: test_row(tests.get(f"rq2_trend_{k}")) for k in ("kd", "seqkd")}

    out["topk"] = []
    for key in ("k1_T2", "k10_T2", "k100_T2", "full_T2", "k10_T1", "full_T1"):
        lab, temp, k, pat = TOPK[key]
        g = data.group(pat)
        out["topk"].append({"key": key, "label": lab, "tau": temp, "k": k, "mean": g["mean"], "sd": g["sd"],
                            "mass": 1.0 if k == 0 else topk_mass(pat)})
    out["sft25"] = data.group(SFT25)["mean"]

    out["epochs"] = {}
    for key in ("sft", "kd", "seqkd"):
        arr = epoch_curves(EP10[key])
        out["epochs"][key] = {"mean": arr.mean(0).tolist(), "sd": arr.std(0, ddof=1).tolist()}

    g = data.group(METHODS[0][2].format(f="1.0"))
    cats = []
    for c, name in CATEGORY_NAMES.items():
        r = test_row(tests.get(f"cat_{c}"))
        cats.append({"key": c, "name": name.replace("\\ ", " "), "n": g["n_by_cat"][c], **r})
    out["categories"] = sorted(cats, key=lambda c: -c["diff"])

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
