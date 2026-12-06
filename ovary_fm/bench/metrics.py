"""The six members of the T3 score and the rescaling, in the `lite` scorer.

Implemented from Dobin et al. 2026, "Model evaluation metrics of Virtual
Cell Challenge 2026" (bioRxiv 10.64898/2026.11.17.767214; the section
numbers below are that preprint's). This is NOT Arc's code;
``ovary-fm score --scorer cell-eval2`` wraps theirs.

What follows the preprint:

* 3.1  excluded genes (here the condition-defining list) leave every member;
* 3.2  s = (u - b) / (r - b), computed on the CONTEXT's values (the mean of a
  member over the context's bundles; the ratio of sums for the expression
  error), not bundle by bundle; the expression error clamped to [0, 1], the
  fold-change error floored at -6, nothing else clipped; r is the mean of
  five half-vs-half splits, each half with its own control half;
* 4    the profile of a group is its summed counts scaled to 5e4 and log1p'd;
* 4.1  ``pds_cosine``: cosine distance of effects, a zero-norm vector at
  distance 1, tied candidates sharing the mean rank;
* 4.2  ``expr_mse``: the squared distance corrected for sampling noise with
  the delete-one jackknife, N = |x_pred - x|^2 - min(C_pred, C) - C over
  D = |x - x_ctrl|^2 - C - C_ctrl, both per gene; a context's error is
  sum(N) / sum(D);
* 5    Wilcoxon rank-sum on per-cell CPM (normal approximation, tie and
  continuity corrections), BH within a bundle, FDR 0.05, log2 fold change on
  arithmetic means with eps 1e-9, genes tested only above 5 CPM in the REAL
  control cells, the measured control on both sides;
* 5.1  ``de_lfc_nmae`` over the reference's significant genes when there are
  at least 10; for the replicate only the fold changes come from the halves,
  the gene set and the denominator from the full reference;
* 5.2  ``de_sig_jaccard`` (an empty union scores 1);
* 5.3  ``de_direction_fidelity`` = k / max(n_pred, n_real), where every gene
  the SUBMISSION calls significant is judged by the sign of its measured
  fold change, whether or not the reference calls it;
* 5.4  ``de_direction_reach``: the reference's significant genes ordered by
  the submission's adjusted p-value, then p-value, then |fold change|; the
  deepest prefix with at least 90 % correct directions, over n_real.

What does NOT follow it, on purpose (docs/preregistration.md, section 4):

* the zero of the scale is b0, the control cells copied, not Arc's mean
  baseline (the mean response over thousands of knockdowns of the line). An
  ovarian context has one to five conditions, so no such mean exists. The
  two agree on the fold-change error (a no-change prediction scores 1 there
  and Arc's mean baseline 0.99-1.12) and nearly on the expression error;
  they differ on direction fidelity, where Arc's mean baseline sits at the
  chance level of 0.5 and b0 at 0, so fidelity scores here read higher than
  they would on Arc's scale;
* the factor rho of 4.2, which caps the noise credit by the variation of the
  predicted profiles across the perturbations of a line, is not applied
  (rho = 1): it needs many perturbations per context and guards against
  adversarial submissions, which this benchmark does not receive. The
  min(C_pred, C) cap is applied;
* cell numbers are capped (``max_cells_per_group``) but not fixed at 400, and
  depth is not thinned to a common median, so r differs between contexts for
  technical reasons as well as biological ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

MEMBERS = ["pds_cosine", "expr_mse", "de_direction_fidelity", "de_direction_reach", "de_sig_jaccard",
           "de_lfc_nmae"]


# --- pseudobulk and DE ------------------------------------------------------------

def pseudobulk_log(X, target_sum: float = 5e4) -> np.ndarray:
    s = np.asarray(sp.csr_matrix(X).sum(axis=0)).ravel().astype(np.float64)
    total = s.sum()
    return np.log1p(s / total * target_sum) if total > 0 else s


def cpm(X, target: float = 1e6):
    X = sp.csr_matrix(X, dtype=np.float64)
    rows = np.asarray(X.sum(axis=1)).ravel()
    rows[rows == 0] = 1.0
    return sp.diags(target / rows).dot(X).tocsr()


def _var_cols(X, mean: np.ndarray) -> np.ndarray:
    """Per-column sample variance of a sparse matrix."""
    n = X.shape[0]
    if n < 2:
        return np.full(X.shape[1], np.nan)
    sq = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    return np.maximum(sq - n * mean ** 2, 0.0) / (n - 1)


def jackknife_noise(X, keep: np.ndarray | None = None, target_sum: float = 5e4, chunk: int = 256) -> float:
    """C of the preprint's section 4.2: the delete-one jackknife estimate of the sampling
    variance of a group's log profile, summed over genes and divided by their number.

        C = (n - 1) / n * sum_g sum_c (v_cg - mean_c v_cg)^2,  v_cg = log1p(TS (P_g - y_cg) / (L - l_c))
    """
    X = sp.csr_matrix(X, dtype=np.float64)
    n, G = X.shape
    if n < 2:
        return np.nan
    P = np.asarray(X.sum(axis=0)).ravel()
    L = P.sum()
    ell = np.asarray(X.sum(axis=1)).ravel()
    cols = np.arange(G) if keep is None else np.where(keep)[0]
    Pk = P[cols]
    s1 = np.zeros(len(cols))
    s2 = np.zeros(len(cols))
    for start in range(0, n, chunk):
        block = X[start:start + chunk][:, cols].toarray()
        rest = np.maximum(L - ell[start:start + chunk], 1.0)
        v = np.log1p(target_sum * (Pk[np.newaxis, :] - block) / rest[:, np.newaxis])
        s1 += v.sum(axis=0)
        s2 += (v * v).sum(axis=0)
    ss = np.maximum(s2 - s1 * s1 / n, 0.0).sum()
    return float((n - 1) / n * ss / max(len(cols), 1))


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def de_table(X_group, X_control, genes, de_cfg: dict, tested_mask: np.ndarray | None = None,
             chunk: int = 2000) -> pd.DataFrame:
    """Wilcoxon rank-sum per gene, group vs control, on CPM; BH within the table."""
    target = float(de_cfg.get("normalise_to", 1e6))
    eps = float(de_cfg.get("lfc_eps", 1e-9))
    fdr = float(de_cfg.get("fdr", 0.05))
    G = cpm(X_group, target)
    C = cpm(X_control, target)
    mean_g = np.asarray(G.mean(axis=0)).ravel()
    mean_c = np.asarray(C.mean(axis=0)).ravel()
    if tested_mask is None:
        tested_mask = mean_c > float(de_cfg.get("min_cpm_control", 5.0))
    idx = np.where(tested_mask)[0]
    pvals = np.ones(len(genes))
    for start in range(0, len(idx), chunk):
        cols = idx[start:start + chunk]
        a = G[:, cols].toarray()
        b = C[:, cols].toarray()
        if a.shape[0] < 2 or b.shape[0] < 2:
            continue
        res = stats.mannwhitneyu(a, b, axis=0, alternative="two-sided", method="asymptotic")
        p = np.asarray(res.pvalue, dtype=float)
        # a gene constant in both groups has no test: p = 1
        constant = (a.max(axis=0) == a.min(axis=0)) & (b.max(axis=0) == b.min(axis=0)) & (a.max(axis=0) == b.max(axis=0))
        p[constant] = 1.0
        pvals[cols] = p
    padj = np.ones(len(genes))
    padj[idx] = bh(pvals[idx])
    lfc = np.log2((mean_g + eps) / (mean_c + eps))
    # the standard error of the log2 ratio of two means (delta method); inf where a mean is 0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (_var_cols(G, mean_g) / (max(G.shape[0], 1) * mean_g ** 2)
               + _var_cols(C, mean_c) / (max(C.shape[0], 1) * mean_c ** 2))
        se = np.sqrt(rel) / np.log(2.0)
    se[~np.isfinite(se)] = np.inf
    frame = pd.DataFrame({"gene": np.asarray(genes, dtype=str), "mean_cpm_group": mean_g, "mean_cpm_control": mean_c,
                          "lfc": lfc, "lfc_se": se, "pval": pvals, "padj": padj, "tested": tested_mask})
    frame["sig"] = frame["tested"] & (frame["padj"] < fdr)
    return frame.set_index("gene")


# --- members ------------------------------------------------------------------------

def _restrict(de: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    return de[keep]


def _sign_agree(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.sign(a) == np.sign(b)) & (a != 0)


def lfc_nmae(pred_lfc: np.ndarray, ref_lfc: np.ndarray, denom_lfc: np.ndarray | None = None) -> float:
    """sum |pred - ref| / sum |denom| over the genes handed in (5.1)."""
    denom = np.abs(ref_lfc if denom_lfc is None else denom_lfc).sum()
    return float(np.abs(pred_lfc - ref_lfc).sum() / denom) if denom > 0 else np.nan


def de_members(pred_de: pd.DataFrame, real_de: pd.DataFrame, keep: np.ndarray, purity: float = 0.9,
               nmae_min_genes: int = 10, full_de: pd.DataFrame | None = None) -> dict:
    """fidelity, reach, jaccard, nmae from two DE tables over the kept genes.

    ``full_de`` is for the replicate only: the full reference's table, whose significant genes
    and fold changes give the gene set and the denominator of the fold-change error (3.2)."""
    p = pred_de[keep]
    r = real_de[keep]
    p_sig, r_sig = p["sig"].to_numpy(), r["sig"].to_numpy()
    p_lfc, r_lfc = p["lfc"].to_numpy(), r["lfc"].to_numpy()
    defined = np.isfinite(r_lfc) & (r_lfc != 0)
    # 5.3: every gene the submission calls, judged by the sign of its measured fold change
    called = p_sig & defined
    n_pred, n_real = int(called.sum()), int(r_sig.sum())
    k = int(_sign_agree(p_lfc[called], r_lfc[called]).sum())
    denom = max(n_pred, n_real)
    fidelity = k / denom if denom else np.nan
    inter, union = int((p_sig & r_sig).sum()), int((p_sig | r_sig).sum())
    jaccard = inter / union if union else 1.0
    reach, nmae = np.nan, np.nan
    if n_real:
        # 5.4: the reference's significant genes in the submission's own order of significance
        idx = np.where(r_sig)[0]
        order = np.lexsort((np.asarray(p.index[idx], dtype=str), -np.abs(p_lfc[idx]),
                            p["pval"].to_numpy()[idx], p["padj"].to_numpy()[idx]))
        idx = idx[order]
        idx = idx[defined[idx]]
        if idx.size:
            agree = _sign_agree(p_lfc[idx], r_lfc[idx]).astype(float)
            cummean = np.cumsum(agree) / (np.arange(idx.size) + 1)
            ok = np.where(cummean >= purity)[0]
            reach = (int(ok.max()) + 1 if ok.size else 0) / n_real
        else:
            reach = 0.0
    # 5.1: the reference's significant genes with a finite fold change
    if full_de is None:
        S = r_sig & np.isfinite(r_lfc)
        if int(S.sum()) >= nmae_min_genes:
            nmae = lfc_nmae(p_lfc[S], r_lfc[S])
    else:
        f = full_de[keep]
        f_lfc = f["lfc"].to_numpy()
        S = f["sig"].to_numpy() & np.isfinite(f_lfc)
        if int(S.sum()) >= nmae_min_genes:
            nmae = lfc_nmae(p_lfc[S], r_lfc[S], f_lfc[S])
    return {"de_direction_fidelity": fidelity, "de_direction_reach": reach, "de_sig_jaccard": jaccard,
            "de_lfc_nmae": nmae, "n_pred_de": int(p_sig.sum()), "n_real_de": n_real, "n_overlap_de": inter}


def expr_error_parts(pb_pred: np.ndarray, pb_real: np.ndarray, pb_ctrl: np.ndarray, keep: np.ndarray,
                     c_pred: float, c_real: float, c_ctrl: float) -> tuple[float, float]:
    """(N, D) of 4.2, per gene: N the corrected squared distance prediction-to-measured,
    D the corrected squared distance measured-to-control. rho is taken as 1."""
    d = pb_pred[keep] - pb_real[keep]
    e = pb_real[keep] - pb_ctrl[keep]
    g = max(int(keep.sum()), 1)
    N = float((d * d).sum() / g - min(c_pred, c_real) - c_real)
    D = float((e * e).sum() / g - c_real - c_ctrl)
    return N, D


def expr_ratio(N: float, D: float) -> float:
    """One bundle's error; undefined when the measured effect does not exceed its noise."""
    if N is None or D is None or np.isnan(N) or np.isnan(D) or D <= 0:
        return np.nan
    return float(N / D)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0                                   # 4.1: a zero-norm vector is at distance 1
    return float(1.0 - np.dot(a, b) / (na * nb))


def pds_cosine(delta_pred: np.ndarray, true_id: str, real_deltas: dict, keep: np.ndarray,
               min_pool: int = 2) -> float:
    """1 - the normalised mid-rank of the true bundle among the pool by cosine distance;
    NaN when the pool is smaller than min_pool (a two-bundle pool can only say 0, 0.5 or 1)."""
    ids = list(real_deltas)
    if len(ids) < max(2, int(min_pool)) or true_id not in real_deltas:
        return np.nan
    dists = {i: cosine_distance(delta_pred[keep], real_deltas[i][keep]) for i in ids}
    d_true = dists[true_id]
    closer = sum(1 for i in ids if i != true_id and dists[i] < d_true)
    tied = sum(1 for i in ids if i != true_id and dists[i] == d_true)
    k = closer + 0.5 * tied
    return 1.0 - k / (len(ids) - 1)


# --- the context-specific part of a response -------------------------------------------------

def specificity(pred_lfc: np.ndarray, real_lfc: np.ndarray, transfer_lfc: np.ndarray, genes_mask: np.ndarray,
                clip: float = 10.0) -> dict:
    """How much of what is particular to this context a prediction recovers.

    Over the genes that respond in the real data, m is the response the other datasets show
    (the transfer consensus), y the measured one and p the predicted one. The slope of
    (p - m) on (y - m) through the origin is 0 for a prediction that only repeats the other
    datasets and about 1 for a replicate; the two cosines say how well the prediction and
    the plain transfer each agree with the measurement. This is the diagnostic of the 2026
    Challenge wrap-up ("the line-specific component of the response"), not a score member."""
    ok = genes_mask & np.isfinite(pred_lfc) & np.isfinite(real_lfc) & np.isfinite(transfer_lfc)
    out = {"spec_n_genes": int(ok.sum()), "spec_slope": np.nan, "spec_cos_pred_real": np.nan,
           "spec_cos_transfer_real": np.nan}
    if ok.sum() < 5:
        return out
    p = np.clip(pred_lfc[ok], -clip, clip)
    y = np.clip(real_lfc[ok], -clip, clip)
    m = np.clip(transfer_lfc[ok], -clip, clip)
    resid = y - m
    ss = float((resid * resid).sum())
    out["spec_slope"] = float(((p - m) * resid).sum() / ss) if ss > 0 else np.nan
    out["spec_cos_pred_real"] = 1.0 - cosine_distance(p, y)
    out["spec_cos_transfer_real"] = 1.0 - cosine_distance(m, y)
    return out


# --- rescaling ------------------------------------------------------------------------

def rescale(member: str, u: float, b: float, r: float, clamp: dict | None = None) -> float:
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (u, b, r)):
        return np.nan
    if r == b:
        return np.nan
    s = (u - b) / (r - b)
    clamp = clamp or {}
    if member == "expr_mse" and "expr_mse" in clamp:
        lo, hi = clamp["expr_mse"]
        s = float(min(max(s, lo), hi))
    if member == "de_lfc_nmae" and "de_lfc_nmae_floor" in clamp:
        s = float(max(s, clamp["de_lfc_nmae_floor"]))
    return float(s)
