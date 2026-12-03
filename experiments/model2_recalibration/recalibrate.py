"""Post-hoc experiment: fix model 2's short-horizon underprediction using only the saved predictions.

Usage: python experiments/model2_recalibration/recalibrate.py
Not part of the submitted result (final/ is unchanged).

For each fold k, a per-horizon histogram-binning map F_kd -> P(t <= kd) is fit on the other 4 folds'
out-of-fold predictions and applied to fold k. Folds are split by maintenance event, so no event is in both.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
K_DAYS, N_BINS = 5, 20

o = np.load(ROOT / "final/model2_diagnosis/predictions.npz")
pmf, bb, fold = o["pmf"], o["bins"], o["fold"]  # bins: day of maintenance 0-4, 5 = none within 5 days
F = np.cumsum(pmf[:, :K_DAYS], 1)                # P(t <= kd), as in model2_diagnosis.ipynb
Y = np.stack([(bb <= kd) for kd in range(K_DAYS)], 1).astype(float)


def fit_bins(p, y):
    """Histogram binning on quantile edges; returns (edges, per-bin empirical rate)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, N_BINS + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rate = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(len(edges) - 1)])
    rate = np.where(np.isnan(rate), (edges[:-1] + edges[1:]) / 2, rate)
    return edges, np.maximum.accumulate(rate)  # keep the map monotone in p


def apply_bins(p, edges, rate):
    return rate[np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(rate) - 1)]


Fc = np.empty_like(F)
for k in np.unique(fold):
    te = fold == k
    for kd in range(K_DAYS):
        edges, rate = fit_bins(F[~te, kd], Y[~te, kd])
        Fc[te, kd] = apply_bins(F[te, kd], edges, rate)
Fc = np.clip(np.maximum.accumulate(Fc, 1), 0, 1)  # cumulative probabilities must not decrease with horizon

# self-check: result is a valid distribution
pmf_c = np.diff(np.concatenate([np.zeros((len(Fc), 1)), Fc, np.ones((len(Fc), 1))], 1), axis=1)
assert (pmf_c >= -1e-12).all() and np.allclose(pmf_c.sum(1), 1)


def ece(p, y, n=10):
    edges = np.quantile(p, np.linspace(0, 1, n + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(n) if (idx == b).any())


def auc(score, y):  # rank AUC with average ranks for ties (histogram binning creates many ties)
    order = np.argsort(score)
    s = score[order]
    r = np.empty(len(score))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    yb = y.astype(bool)
    n1, n0 = yb.sum(), (~yb).sum()
    return (r[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rps(Fm):  # ranked probability score over the 5 day bins + overflow
    return float(((Fm - Y) ** 2).sum(1).mean())


print(f"{'horizon':<10}{'observed':>9}{'pred before':>13}{'pred after':>12}{'ECE before':>12}{'ECE after':>11}"
      f"{'Brier before':>14}{'Brier after':>13}{'AUC before':>12}{'AUC after':>11}")
for kd in range(K_DAYS):
    y = Y[:, kd]
    print(f"P(t<={kd}d)  {y.mean():>9.3f}{F[:, kd].mean():>13.3f}{Fc[:, kd].mean():>12.3f}"
          f"{ece(F[:, kd], y):>12.3f}{ece(Fc[:, kd], y):>11.3f}"
          f"{((F[:, kd] - y) ** 2).mean():>14.4f}{((Fc[:, kd] - y) ** 2).mean():>13.4f}"
          f"{auc(F[:, kd], y):>12.3f}{auc(Fc[:, kd], y):>11.3f}")
print(f"\nRPS (lower is better): before {rps(F):.4f}, after {rps(Fc):.4f}")
print("Note: the model 2 alert (bin score, threshold, Se/Sp, LR) does not use these probabilities and is unchanged.")
