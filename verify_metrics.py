"""Recompute the headline numbers in README from the saved predictions (no GPU, no raw data).

Usage: python verify_metrics.py
Formulas are copied from the notebooks (model1_rul.ipynb cells 0 and 3, model2_diagnosis.ipynb cell 0).
"""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).parent / "final"
CAP, N_BINS, LEADTIME, C_FAIL, C_EARLY = 50, 26, 5, 9.0, 1.0  # model1_rul.ipynb constants

results = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    results.append(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {got:.4f} (expected {want}, tol {tol})")

# ---------------- Model 1: RUL ----------------
z = np.load(HERE / "model1_rul/predictions.npz")
m1 = json.load(open(HERE / "model1_rul/metrics.json", encoding="utf-8"))
y, U, C, act, mu, fold = z["y"], z["U"], z["C"], z["act"], z["mu"], z["fold"]
deg = ~z["cens"]  # degraded windows only: README's 0.902 / 0.119 are on this subset

cov_deg = float(((y[deg] >= z["lo"][deg]) & (y[deg] <= z["hi"][deg])).mean())
check("M1 90% interval coverage (degraded)", cov_deg, m1["coverage_degraded"], 0.0005)
check("M1 action violation, Tier A fleet calibration", float((act[deg] > y[deg]).mean()),
      m1["action_violation_degraded"], 0.0005)

# Tier B: per-engine conformal calibration across folds (model1_rul.ipynb cell 3)
EDG = (np.arange(N_BINS) + 1.0) / N_BINS * CAP
def pmf_quantile(b, tau):
    F = np.cumsum(b[:, :N_BINS], 1)
    out = np.full(len(b), float(CAP))
    for i in range(len(b)):
        k = np.searchsorted(F[i], tau)
        if k >= N_BINS:
            continue
        F0 = F[i][k - 1] if k else 0.0
        z0 = EDG[k - 1] if k else 0.0
        out[i] = z0 + (tau - F0) / max(F[i][k] - F0, 1e-12) * (EDG[k] - z0)
    return out

a0 = pmf_quantile(z["bins"], 0.1)
sg = np.maximum(z["sig"], 1.0)
s = (a0 - y) / sg
actU = np.empty(len(y))
for k in sorted(set(fold.tolist())):
    te = fold == k
    su = np.sort([np.quantile(s[~te & (U == u)], 0.9) for u in sorted(set(U[~te].tolist()))])
    kq = min(int(np.ceil((len(su) + 1) * 0.9)), len(su))
    actU[te] = a0[te] - float(su[kq - 1]) * sg[te]
actU = np.clip(actU, 0, CAP)
check("M1 action violation, Tier B per-engine calibration", float((actU[deg] > y[deg]).mean()), 0.025, 0.0005)

units = sorted(set(U.tolist()))
def failures(score, thr=float(LEADTIME)):
    """Re-predict every cycle; replace at first score <= thr. Failure if never triggered before y hits 0."""
    n = 0
    for u in units:
        m = U == u
        o = np.argsort(C[m])
        yy, ss = y[m][o], score[m][o]
        t = np.where(ss <= thr)[0]
        n += len(t) == 0 or yy[t[0]] <= 0
    return n

# README: economic point (Tier A) loses 1/34 at thr=5, conservative point (Tier B) loses 0/34
check("M1 policy sim failures, Tier A thr=5 (of 34)", failures(act), 1, 0)
check("M1 policy sim failures, Tier B thr=5 (of 34)", failures(actU), 0, 0)
check("M1 policy sim failures, mean mu (best over thr 3/5/8/10)",
      min(failures(mu, t) for t in (3, 5, 8, 10)), 1, 0)

# ---------------- Model 2: diagnosis ----------------
o = np.load(HERE / "model2_diagnosis/predictions.npz")
m2 = json.load(open(HERE / "model2_diagnosis/metrics.json", encoding="utf-8"))
fi = m2["fusion_interface"]
b = o["b2m"]  # +-2 day benchmark subset
p, thr, yy = o["bin"][b], o["thr"][b], o["b2l"][b] == 1
pr = p >= thr
check("M2 accuracy", float((pr == yy).mean()), m2["benchmark_acc"], 0.0005)
def auc_of(score, y):  # copied from model2_diagnosis.ipynb (no tie handling, same as the reported number)
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
check("M2 AUC", auc_of(p, yy), m2["benchmark_auc"], 0.0005)
Se = float((pr & yy).sum() / yy.sum())
Sp = float((~pr & ~yy).sum() / (~yy).sum())
check("M2 sensitivity", Se, fi["sensitivity"], 0.00005)
check("M2 specificity", Sp, fi["specificity"], 0.00005)
check("Fusion LR+", Se / (1 - Sp), fi["LR_pos"], 0.005)
check("Fusion LR-", (1 - Se) / Sp, fi["LR_neg"], 0.0005)

print(f"\n{sum(results)}/{len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)
