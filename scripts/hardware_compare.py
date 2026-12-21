"""Old (Modal / Colab) vs new (Kaggle T4) results for the runs replaced in the hardware check.

    uv run --locked python scripts/hardware_compare.py

Reads results/bench_metrics_original_hw.json (runs in results/logs_superseded/) and results/bench_metrics.json; writes
results/tables/tab_hw_rows.tex (appendix table of the paper) and results/hardware_compare.csv.
"""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
OLD = json.loads((RESULTS / "bench_metrics_original_hw.json").read_text())
NEW = json.loads((RESULTS / "bench_metrics.json").read_text())
HW = {"Polyp-PVT": {"old": "original: Modal, one GPU", "new": r"rerun: Kaggle, $2\times$T4"},
      "A4-noampmix": {"old": r"original: Colab, $1\times$T4", "new": r"rerun: Kaggle, $1\times$T4 per seed"}}
GROUPS = {"Polyp-PVT": "Polyp-PVT", "A4-noampmix": "AdaPolyp without amplitude mixing"}
COHORTS = [("Kvasir", "Kvasir"), ("CVC-ClinicDB", "ClinicDB"), ("CVC-ColonDB", "ColonDB"),
           ("ETIS-LaribPolypDB", "ETIS"), ("CVC-300", "CVC-300"), ("PolypGen", "PolypGen"), ("PolypDB", "PolypDB")]
METRICS = ["dice", "bf1", "fail_rate"]
TESTS = ["delta", "p_seed", "p_seed_holm", "p_welch"]


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


rows, tex = [], []
for g, label in GROUPS.items():
    for c, short in COHORTS:
        for m in METRICS:
            for stat in ("mean", "sd"):
                o, n = get(OLD, "groups", g, "cohorts", c, m, stat), get(NEW, "groups", g, "cohorts", c, m, stat)
                rows.append([g, c, f"{m}_{stat}", o, n])
        for t in TESTS:
            rows.append([g, c, f"vs_AdaPolyp_{t}", get(OLD, "tests", g, c, t), get(NEW, "tests", g, c, t)])
    # one LaTeX row per hardware version: mean Dice +- SD per cohort
    for ver, d in (("old", OLD), ("new", NEW)):
        cells = []
        for c, _ in COHORTS:
            m, s = get(d, "groups", g, "cohorts", c, "dice", "mean"), get(d, "groups", g, "cohorts", c, "dice", "sd")
            cells.append("--" if m is None else f"${m:.1f}\\pm{s:.1f}$")
        tex.append(f"{label} & {HW[g][ver]} & " + " & ".join(cells) + r" \\")
        dl = []
        for c, _ in COHORTS:
            t = d["tests"][g][c]
            dl.append(f"${t['delta']:+.1f}$" + ("$^{*}$" if t.get("p_seed_holm", t["p_seed"]) < 0.05 else ""))
        tex.append(r"\quad $\Delta$ & & " + " & ".join(dl) + r" \\")
    tex.append(r"\midrule")
tex = tex[:-1]

out = RESULTS / "hardware_compare.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "cohort", "quantity", "old", "new"])
    w.writerows(rows)
tex_out = RESULTS / "tables" / "tab_hw_rows.tex"
tex_out.write_text("\n".join(tex) + "\n")
assert all(r[4] is not None for r in rows if r[2] == "dice_mean"), "new metrics missing a group/cohort"
print(f"wrote {out} ({len(rows)} rows) and {tex_out}")
