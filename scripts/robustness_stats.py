"""Sensitivity and power analyses for the five-seed AdaPolyp benchmark from raw run logs.

Computes:
  1. Two-level (hierarchical) bootstrap (10,000 replicates): independent seed resampling (5 of 5) per model and
     shared image resampling to preserve frame pairing; 95% percentile CI and P(delta <= 0).
  2. Cluster bootstrap on PolypGen (6 centres) and PolypDB (6 site/modality groups): resample clusters, then images
     within clusters, combined with independent seed resampling (coarse CI with 6 clusters).
  3. Paired t-test power analysis at alpha=0.05 (two-sided), 80% power, n=5 via noncentral t (observed d_z and
     minimum detectable difference from the observed SD of per-seed differences), plus exact sign-flip permutation
     p-value (minimum two-sided p = 2/32 = 0.0625 at n=5).
  4. Shapiro-Wilk normality check on the 5 per-seed differences (descriptive only).
  5. AdaPolyp vs A1-noproto on the primary cohorts: hierarchical bootstrap for Dice and five-seed means of boundary
     F1, HD95 and failure rate (frames with Dice < 50%).

Run:
    uv run --locked python scripts/robustness_stats.py [LOG_DIR]        # after scripts/aggregate_bench.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(Path(__file__).parent))
import aggregate_bench as ab  # noqa: E402

OUT = HERE / "robustness_stats.json"
EVAL_COHORTS = ab.PRIMARY + ["PolypDB"]
CLUSTERED_COHORTS = {"PolypGen", "PolypDB"}
N_BOOT = 10_000
RNG_SEED = 20260401
ALPHA = 0.05
TARGET_POWER = 0.80


def min_detectable_dz(n, alpha=ALPHA, power=TARGET_POWER):
    """Smallest Cohen's d_z detectable by a two-sided paired t-test at (alpha, power) for sample size n."""
    df = n - 1
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df)
    two_sided_power = lambda nc: float(stats.nct.sf(t_crit, df, nc) + stats.nct.cdf(-t_crit, df, nc))
    nc_target = optimize.brentq(lambda nc: two_sided_power(nc) - power, 0.0, 8.0, xtol=1e-12)
    assert abs(two_sided_power(nc_target) - power) < 1e-9
    return float(nc_target / np.sqrt(n))


def exact_sign_flip_p(diffs):
    """Exact two-sided sign-flip permutation p-value over all 2^n sign assignments."""
    d = np.asarray(diffs, dtype=float)
    obs = abs(float(d.sum()))
    tol = 1e-12 * max(1.0, obs)
    ge = sum(abs(float(np.dot(signs, d))) >= obs - tol for signs in itertools.product((-1.0, 1.0), repeat=len(d)))
    return float(ge / (2 ** len(d)))


def hierarchical_bootstrap(D, B, rng, n_boot=N_BOOT, batch=2000):
    """Resample seeds independently per model and images jointly across both models."""
    n_seeds, n_imgs = D.shape
    p_s = np.full(n_seeds, 1.0 / n_seeds)
    p_i = np.full(n_imgs, 1.0 / n_imgs)
    out = np.empty(n_boot, dtype=float)
    for start in range(0, n_boot, batch):
        bs = min(batch, n_boot - start)
        w_d = rng.multinomial(n_seeds, p_s, size=bs) / n_seeds
        w_b = rng.multinomial(n_seeds, p_s, size=bs) / n_seeds
        w_i = rng.multinomial(n_imgs, p_i, size=bs) / n_imgs
        out[start:start + bs] = np.einsum("ij,ij->i", w_d @ D - w_b @ B, w_i)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {
        "n_replicates": n_boot,
        "observed_delta_per_image": float((D - B).mean()),
        "boot_mean": float(out.mean()),
        "boot_sd": float(out.std(ddof=1)),
        "ci95": [float(lo), float(hi)],
        "p_le_zero": float(np.mean(out <= 0.0)),
    }


def cluster_bootstrap(D, B, uids, rng, n_boot=N_BOOT, batch=2000):
    """Two-stage cluster bootstrap (clusters, then frames within clusters) combined with seed resampling."""
    groups = {}
    for j, u in enumerate(uids):
        groups.setdefault(u.split("::")[1], []).append(j)
    names = sorted(groups)
    assert len(names) == 6, f"Expected 6 clusters, got {names}"
    slices = [(nm, np.array(groups[nm], dtype=int)) for nm in names]
    n_seeds = D.shape[0]
    n_cl = len(slices)
    p_s = np.full(n_seeds, 1.0 / n_seeds)
    p_c = np.full(n_cl, 1.0 / n_cl)
    out = np.empty(n_boot, dtype=float)
    for start in range(0, n_boot, batch):
        bs = min(batch, n_boot - start)
        w_d = rng.multinomial(n_seeds, p_s, size=bs) / n_seeds
        w_b = rng.multinomial(n_seeds, p_s, size=bs) / n_seeds
        k_cl = rng.multinomial(n_cl, p_c, size=bs)
        num = np.zeros(bs, dtype=float)
        den = np.zeros(bs, dtype=float)
        for ci, (_, idx) in enumerate(slices):
            n_c = len(idx)
            diff_c = w_d @ D[:, idx] - w_b @ B[:, idx]
            # Sum of k independent Multinomial(n_c, uniform) draws equals Multinomial(k * n_c, uniform).
            counts = rng.multinomial(k_cl[:, ci] * n_c, np.full(n_c, 1.0 / n_c))
            num += np.einsum("ij,ij->i", diff_c, counts)
            den += k_cl[:, ci] * n_c
        out[start:start + bs] = num / den
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {
        "n_replicates": n_boot,
        "n_clusters": n_cl,
        "cluster_sizes": {nm: len(idx) for nm, idx in slices},
        "boot_mean": float(out.mean()),
        "boot_sd": float(out.std(ddof=1)),
        "ci95": [float(lo), float(hi)],
        "p_le_zero": float(np.mean(out <= 0.0)),
        "note": "Only 6 clusters; percentile CI is coarse and sensitive to cluster-size imbalance.",
    }


def analyze_pair(d_data, b_data, cohort, dz_min, rng):
    d_seeds, d_imgs = d_data
    b_seeds, b_imgs = b_data
    common = sorted(s for s in d_seeds if s in b_seeds and cohort in d_seeds[s]["cohorts"] and cohort in b_seeds[s]["cohorts"])
    assert common == [42, 43, 44, 45, 46], f"Unexpected seeds {common} for {cohort}"
    dv = np.array([d_seeds[s]["cohorts"][cohort]["micro"]["dice_native"] for s in common], dtype=float)
    bv = np.array([b_seeds[s]["cohorts"][cohort]["micro"]["dice_native"] for s in common], dtype=float)
    diffs = dv - bv
    sd_diff = float(diffs.std(ddof=1))
    delta = float(diffs.mean())

    uids = sorted(set.intersection(*[set(d_imgs[s][cohort]) & set(b_imgs[s][cohort]) for s in common]))
    D = np.array([[d_imgs[s][cohort][u] for u in uids] for s in common], dtype=float)
    B = np.array([[b_imgs[s][cohort][u] for u in uids] for s in common], dtype=float)

    p_flip = exact_sign_flip_p(diffs)
    p_scipy = stats.permutation_test((dv, bv), lambda x, y: np.mean(x - y),
                                     permutation_type="samples", alternative="two-sided").pvalue
    assert abs(p_flip - p_scipy) < 1e-12, f"Sign-flip mismatch: {p_flip} vs {p_scipy}"

    sw_w, sw_p = stats.shapiro(diffs)
    entry = {
        "seeds": common,
        "n_seeds": len(common),
        "n_images": len(uids),
        "delta": delta,
        "per_seed_diffs": [float(x) for x in diffs],
        "hierarchical_bootstrap": hierarchical_bootstrap(D, B, rng),
        "paired_t_power": {
            "p_paired_t": float(stats.ttest_rel(dv, bv).pvalue),
            "p_welch": float(stats.ttest_ind(dv, bv, equal_var=False).pvalue),
            "sd_diff": sd_diff,
            "d_z": float(delta / sd_diff),
            "alpha": ALPHA,
            "power": TARGET_POWER,
            "min_detectable_d_z_80pct": dz_min,
            "min_detectable_diff_80pct": float(dz_min * sd_diff),
            "exact_sign_flip_p": p_flip,
            "exact_sign_flip_min_p": float(2.0 / (2 ** len(common))),
            "sign_flip_note": "With n=5 paired seeds, exact two-sided sign-flip p >= 2/32 = 0.0625 and cannot reach 0.05.",
        },
        "shapiro_wilk": {
            "w": float(sw_w),
            "p": float(sw_p),
            "note": "Descriptive only; Shapiro-Wilk has very low power at n=5.",
        },
    }
    if cohort in CLUSTERED_COHORTS:
        entry["cluster_bootstrap"] = cluster_bootstrap(D, B, uids, rng)
    return entry


def secondary_summary(model_data, cohort, seeds):
    m_seeds, m_imgs = model_data
    bf1 = [m_seeds[s]["cohorts"][cohort]["micro"]["boundary_f1"] for s in seeds]
    hd95 = [m_seeds[s]["cohorts"][cohort]["micro"]["hd95"] for s in seeds]
    fail = [100.0 * float((np.array(list(m_imgs[s][cohort].values())) < ab.FAIL).mean()) for s in seeds]
    return {"bf1": ab.describe(bf1), "hd95": ab.describe(hd95), "fail_rate": ab.describe(fail)}


def verify_against_bench_metrics(out):
    bench = json.loads((HERE / "bench_metrics.json").read_text())
    for b in ab.PUBLISHED:
        for c in EVAL_COHORTS:
            r_new = out["comparisons"][b][c]
            r_old = bench["tests"][b][c]
            assert abs(r_new["delta"] - r_old["delta"]) < 1e-12
            assert abs(r_new["paired_t_power"]["p_paired_t"] - r_old["p_seed"]) < 1e-12
    for c in ab.PRIMARY:
        r_new = out["ablation_a1_noproto"][c]
        r_old = bench["tests"]["A1-noproto"][c]
        assert abs(r_new["delta"] - r_old["delta"]) < 1e-12
        for g_key, field in (("DANG", "adapolyp_secondary"), ("A1-noproto", "a1_noproto_secondary")):
            for metric in ("bf1", "hd95", "fail_rate"):
                assert abs(r_new[field][metric]["mean"] - bench["groups"][g_key]["cohorts"][c][metric]["mean"]) < 1e-12


def main():
    rng = np.random.default_rng(RNG_SEED)
    dz_min = min_detectable_dz(5)
    models = ["DANG"] + ab.PUBLISHED + ["A1-noproto"]
    data = {g: ab.load(ab.GROUPS[g]) for g in models}

    out = {
        "log_dir": "results/logs",
        "rng_seed": RNG_SEED,
        "n_bootstrap": N_BOOT,
        "power_spec": {
            "n_seeds": 5,
            "df": 4,
            "alpha_two_sided": ALPHA,
            "target_power": TARGET_POWER,
            "min_detectable_d_z_80pct": dz_min,
            "exact_sign_flip_min_p_n5": 2.0 / 32.0,
            "note": "Exact two-sided sign-flip permutation test at n=5 has minimum p = 2/32 = 0.0625 (> 0.05), motivating parametric paired t-tests supplemented by bootstrap sensitivity analyses.",
        },
        "comparisons": {},
        "ablation_a1_noproto": {},
    }

    for b in ab.PUBLISHED:
        out["comparisons"][b] = {c: analyze_pair(data["DANG"], data[b], c, dz_min, rng) for c in EVAL_COHORTS}

    for c in ab.PRIMARY:
        entry = analyze_pair(data["DANG"], data["A1-noproto"], c, dz_min, rng)
        d_sec = secondary_summary(data["DANG"], c, entry["seeds"])
        a_sec = secondary_summary(data["A1-noproto"], c, entry["seeds"])
        entry["adapolyp_secondary"] = d_sec
        entry["a1_noproto_secondary"] = a_sec
        entry["secondary_delta"] = {m: float(d_sec[m]["mean"] - a_sec[m]["mean"]) for m in ("bf1", "hd95", "fail_rate")}
        out["ablation_a1_noproto"][c] = entry

    verify_against_bench_metrics(out)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Wrote {OUT} (dz_min={dz_min:.4f})")


if __name__ == "__main__":
    main()
