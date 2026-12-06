"""The two baselines every T3 bundle is scored against, and the cell generator
they share with the stub model.

* b0 -- the control cells copied unchanged ("no effect").
* b1 -- retrieval and transfer: the same condition family's measured
  per-gene fold change in OTHER datasets (the nearest time point when both
  sides carry one), applied to this context's control cells and resampled
  as integer counts. This is the bar the preregistration sets.

  Since the 2026 Challenge wrap-up (all three winners were weighted
  reference transfers) the sources are pooled as the winners pooled theirs:
  an inverse-variance, random-effects consensus in which a source also
  weighs by how closely its control cells resemble this context's, and a
  gene is carried only where the consensus is significant. With one source
  this is that source's own estimate. ``transfer: simple`` in the benchmark
  config restores the unweighted geometric mean of the first version.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

FC_CLIP = (1 / 50.0, 50.0)


def fold_change(mean_cpm_group: np.ndarray, mean_cpm_control: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    fc = (mean_cpm_group + eps) / (mean_cpm_control + eps)
    return np.clip(fc, *FC_CLIP)


def combine_fold_changes(fcs: list[np.ndarray]) -> np.ndarray:
    """Geometric mean across sources."""
    stack = np.log(np.vstack(fcs))
    return np.exp(stack.mean(axis=0))


def control_similarity(pb_a: np.ndarray, pb_b: np.ndarray, keep: np.ndarray) -> float:
    """Pearson correlation of two control log profiles over the genes either expresses."""
    a, b = pb_a[keep], pb_b[keep]
    on = (a > 0) | (b > 0)
    if on.sum() < 10:
        return 0.0
    r = np.corrcoef(a[on], b[on])[0, 1]
    return float(max(r, 0.0)) if np.isfinite(r) else 0.0


def weighted_consensus(lfcs: list[np.ndarray], ses: list[np.ndarray], sigs: list[np.ndarray],
                       sims: list[float], sim_power: float = 8.0, fdr: float = 0.05) -> dict:
    """Pool the sources' log2 fold changes gene by gene.

    weight of source s for gene g = sim_s ** sim_power / (se_sg ** 2 + tau2), where tau2 is
    the between-source variance (DerSimonian-Laird per gene, then one number: the median over
    the genes with two or more informative sources, so two or three sources cannot make it
    jump from gene to gene). A gene is carried when its consensus z-test passes BH at `fdr`
    AND at least one source called it significant itself.
    """
    from scipy import stats

    from .metrics import bh

    L = np.vstack(lfcs).astype(float)
    S = np.vstack(ses).astype(float)
    ok = np.isfinite(L) & np.isfinite(S) & (S > 0)
    w_fixed = np.where(ok, 1.0 / np.where(ok, S, 1.0) ** 2, 0.0)
    k = ok.sum(axis=0)
    sw = w_fixed.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_fixed = np.where(sw > 0, (w_fixed * np.where(ok, L, 0.0)).sum(axis=0) / sw, 0.0)
        Q = (w_fixed * np.where(ok, (L - mu_fixed) ** 2, 0.0)).sum(axis=0)
        c = sw - np.where(sw > 0, (w_fixed ** 2).sum(axis=0) / sw, 0.0)
        tau2_g = np.where((k >= 2) & (c > 0), np.maximum(Q - (k - 1), 0.0) / c, np.nan)
    tau2 = float(np.nanmedian(tau2_g)) if np.isfinite(tau2_g).any() else 0.0
    sim = np.asarray(sims, dtype=float)[:, np.newaxis] ** float(sim_power)
    var = np.where(ok, S, 1.0) ** 2 + tau2
    w = np.where(ok, sim / var, 0.0)
    W = w.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.where(W > 0, (w * np.where(ok, L, 0.0)).sum(axis=0) / W, 0.0)
        se = np.where(W > 0, np.sqrt((w ** 2 * var).sum(axis=0)) / W, np.inf)
        z = np.where(np.isfinite(se) & (se > 0), mu / se, 0.0)
    informative = W > 0
    padj = np.ones(L.shape[1])
    padj[informative] = bh(2.0 * stats.norm.sf(np.abs(z[informative])))
    any_sig = np.vstack(sigs).any(axis=0)
    carried = informative & (padj < fdr) & any_sig
    return {"lfc": mu, "se": se, "carried": carried, "tau2": tau2,
            "weights": (w.sum(axis=1) / max(W.sum(), 1e-300)).tolist()}


def apply_fold_change(X_control, fc: np.ndarray, rng: np.random.Generator):
    """Integer counts with the control's own sparsity and depth structure: a
    gene whose fold change is 1 keeps each cell's count exactly; a changed gene
    is Poisson-resampled at count x fold change. Resampling only what changes
    keeps the transfer from paying an expression-error penalty on the genes it
    leaves alone (the sampling step is where the integer-count member is won
    or lost)."""
    X = sp.csr_matrix(X_control, dtype=np.float64)
    out = X.multiply(fc[np.newaxis, :]).tocsr()
    changed = np.isin(out.indices, np.where(fc != 1.0)[0])
    if changed.any():
        out.data[changed] = rng.poisson(out.data[changed])
    out.data = out.data.astype(np.float32)
    out.eliminate_zeros()
    return out


def b0_cells(X_control):
    return sp.csr_matrix(X_control, dtype=np.float32).copy()


def pick_sources(bundle: dict, candidates: list[dict]) -> list[dict]:
    """Other datasets, same family and compartment; the nearest time point when known."""
    same = [c for c in candidates
            if c["dataset"] != bundle["dataset"] and c["family"] == bundle["family"]
            and c["compartment"] == bundle["compartment"]]
    if not same:
        return []
    t = bundle.get("time_h")
    timed = [c for c in same if c.get("time_h") is not None and not np.isnan(c["time_h"])]
    if t is not None and not np.isnan(t) and timed:
        best = min(abs(c["time_h"] - t) for c in timed)
        return [c for c in timed if abs(c["time_h"] - t) == best]
    return same
