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

What does NOT follow it, on purpose (docs/preregistration.md, section 4). The
benchmark serves ovarian biology first; the Challenge's conventions are kept
where they are sound for these data and dropped where they are not:

* the unit of evidence is the animal. The Challenge tests cells against cells
  because all its cells share one pooled library. Here a condition is a set
  of animals, each its own library, and a cell-level test reads every
  animal and batch difference as a condition effect (2,000-10,000 "DE"
  genes per bundle on the first full run, with a replicate that could not
  reproduce them). So the real DE table comes from one pseudobulk per animal
  and a moderated t-test between the groups, and a gene is DE when it passes
  BH at 0.05 AND changes by at least ``min_abs_lfc``. ``de.unit: cell``
  restores the Wilcoxon;
* a gene is tested when it is expressed above ``min_cpm_control`` in the real
  control cells OR in the real treated cells. The Challenge tests on the
  control alone and accepts missing about 1 % of pairs; here that 1 % held
  the genes that define ovulation (Pgr, Ptgs2, Areg, Ereg are off before
  hCG), so they were never tested. Because a gene can now start from zero,
  the fold change carries a prior of ``lfc_eps`` = 0.5 CPM on both means
  instead of 1e-9, which keeps an induced gene's fold change finite;
* a prediction has no animals. It "calls" a gene when the Wilcoxon test over
  its cells against the measured control passes BH at 0.05 (which accounts
  for sampling noise in low-count genes) AND the predicted change reaches
  ``min_abs_lfc`` (which stops a thousand cells from making every small
  shift significant). The halves of the replicate are called the same way;
* direction fidelity is corrected for chance: (right - wrong) / max(n_pred,
  n_real). In the Challenge a submission that calls every gene with random
  directions scores 0.5 and so does its mean baseline, which cancels on the
  scale; with the control copy as zero it would not cancel, and a noise
  model outscored the transfer baseline that way on 2026-12-06;
* the replicate's gene set is the full data's DE set for every DE member, not
  only for the fold-change error: a half holds one or two animals and cannot
  be tested on its own;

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


def _trigamma_inverse(x: np.ndarray) -> np.ndarray:
    from scipy.special import polygamma
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1.0 - tri / x) / polygamma(2, y)
        y = y + dif
        if np.max(-dif / y) < 1e-8:
            break
    return y


def animal_pseudobulks(X, animals, target: float = 1e6) -> tuple[np.ndarray, np.ndarray]:
    """One row per animal: log2(CPM + 1) of its summed counts. Returns (matrix, animal names)."""
    X = sp.csr_matrix(X, dtype=np.float64)
    names, codes = np.unique(np.asarray(animals).astype(str), return_inverse=True)
    onehot = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(names), X.shape[0]))
    sums = np.asarray(onehot.dot(X).todense())
    lib = sums.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    return np.log2(sums / lib * target + 1.0), names


def moderated_t(Y1: np.ndarray, Y2: np.ndarray, tested: np.ndarray) -> dict:
    """Two groups of animal pseudobulks (animals x genes, log2 CPM), gene by gene.

    The pooled variance of each gene is shrunk towards the trend of variance on abundance
    (the limma-trend recipe: an F prior fitted to the residual variances by moments), which
    is what lets two or three animals a side say anything at all. Returns the difference of
    means (log2), its standard error, t, the degrees of freedom and two-sided p-values;
    untested genes get p = 1.
    """
    from scipy.special import digamma, polygamma

    n1, n2 = Y1.shape[0], Y2.shape[0]
    d = n1 + n2 - 2
    G = Y1.shape[1]
    diff = Y1.mean(axis=0) - Y2.mean(axis=0)
    out = {"diff": diff, "se": np.full(G, np.inf), "t": np.zeros(G), "p": np.ones(G), "df": float(d), "d0": 0.0}
    if d < 1:
        return out
    ss = ((Y1 - Y1.mean(axis=0)) ** 2).sum(axis=0) + ((Y2 - Y2.mean(axis=0)) ** 2).sum(axis=0)
    s2 = ss / d
    A = (Y1.sum(axis=0) + Y2.sum(axis=0)) / (n1 + n2)
    fit = tested & (s2 > 1e-12)
    if fit.sum() < 50:
        return out
    # the trend: the median log variance in 20 abundance bins, interpolated
    edges = np.quantile(A[fit], np.linspace(0, 1, 21))
    mids, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = fit & (A >= lo) & (A <= hi)
        if sel.sum() >= 5:
            mids.append(np.median(A[sel]))
            meds.append(np.median(np.log(s2[sel])))
    trend = np.interp(A, mids, meds) if len(mids) >= 2 else np.full(G, np.median(np.log(s2[fit])))
    # the F prior on s2 / trend (limma's fitFDist, by moments on the log scale)
    e = np.log(s2[fit]) - trend[fit] - digamma(d / 2.0) + np.log(d / 2.0)
    evar = e.var(ddof=1) - polygamma(1, d / 2.0)
    if evar > 0:
        d0 = float(2.0 * _trigamma_inverse(np.array([evar]))[0])
        s02 = np.exp(trend + e.mean() + digamma(d0 / 2.0) - np.log(d0 / 2.0))
        post = (d0 * s02 + d * s2) / (d0 + d)
        df = d0 + d
    else:                                   # the variances are no more spread than chance: the trend is the variance
        d0 = np.inf
        post = np.exp(trend + e.mean())
        df = 1e6
    se = np.sqrt(np.maximum(post, 1e-12) * (1.0 / n1 + 1.0 / n2))
    t = diff / se
    p = np.ones(G)
    p[tested] = 2.0 * stats.t.sf(np.abs(t[tested]), df)
    out.update({"se": se, "t": t, "p": p, "df": float(df), "d0": float(d0)})
    return out


def de_table(X_group, X_control, genes, de_cfg: dict, tested_mask: np.ndarray | None = None,
             chunk: int = 2000, animals_group=None, animals_control=None, mode: str | None = None) -> pd.DataFrame:
    """The DE table of a group against the control.

    mode "animal": one pseudobulk per animal, moderated t between the groups, BH within the
    table; a gene is significant when padj < fdr and |log2 FC| >= min_abs_lfc. Needs the two
    animal vectors and `min_animals` animals a side.
    mode "cell": the Challenge's Wilcoxon rank-sum over cells on CPM, plus the same fold-change
    floor; what a prediction and a half of the animals are called with.
    mode "effect": no test, a gene is "called" when |log2 FC| >= min_abs_lfc (kept for
    predictions that arrive as fold changes rather than cells).
    Default: "animal" when de.unit is animal and the animals are given, else "cell".
    The log2 fold change is always the ratio of the two groups' mean CPM over cells.
    """
    target = float(de_cfg.get("normalise_to", 1e6))
    eps = float(de_cfg.get("lfc_eps", 1e-9))
    fdr = float(de_cfg.get("fdr", 0.05))
    min_lfc = float(de_cfg.get("min_abs_lfc", 0.0))
    if mode is None:
        mode = "animal" if (str(de_cfg.get("unit", "cell")) == "animal" and animals_group is not None
                            and animals_control is not None) else "cell"
    if mode in ("animal", "effect"):
        G = cpm(X_group, target)
        C = cpm(X_control, target)
        mean_g = np.asarray(G.mean(axis=0)).ravel()
        mean_c = np.asarray(C.mean(axis=0)).ravel()
        if tested_mask is None:
            thr = float(de_cfg.get("min_cpm_control", 5.0))
            tested_mask = mean_c > thr
            if mode == "animal" and de_cfg.get("test_induced", True):
                # a gene that is off in the control and switched on by the condition (Pgr, Ptgs2, Areg,
                # Ereg after hCG) is the biology, not noise: test it when the REAL treated group expresses
                # it. The set still comes from the real data alone, so it tells a model nothing
                tested_mask = tested_mask | (mean_g > thr)
        lfc = np.log2((mean_g + eps) / (mean_c + eps))
        pvals, padj, se = np.ones(len(genes)), np.ones(len(genes)), np.full(len(genes), np.inf)
        lfc_animal = np.full(len(genes), np.nan)
        if mode == "animal":
            Y1, _ = animal_pseudobulks(X_group, animals_group, target)
            Y2, _ = animal_pseudobulks(X_control, animals_control, target)
            fit = moderated_t(Y1, Y2, tested_mask)
            pvals, se = fit["p"], np.where(tested_mask, fit["se"], np.inf)
            lfc_animal = fit["diff"]            # the difference of the animals' mean log2(CPM + 1): what `lfc_se` is the error of
            padj[tested_mask] = bh(pvals[tested_mask])
            sig = tested_mask & (padj < fdr) & (np.abs(lfc) >= min_lfc)
        else:
            sig = tested_mask & np.isfinite(lfc) & (np.abs(lfc) >= max(min_lfc, 1e-12))
        frame = pd.DataFrame({"gene": np.asarray(genes, dtype=str), "mean_cpm_group": mean_g,
                              "mean_cpm_control": mean_c, "lfc": lfc, "lfc_animal": lfc_animal, "lfc_se": se,
                              "pval": pvals, "padj": padj, "tested": tested_mask, "sig": sig})
        frame.attrs["mode"] = mode
        return frame.set_index("gene")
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
    frame["sig"] = frame["tested"] & (frame["padj"] < fdr) & (np.abs(frame["lfc"]) >= min_lfc)
    frame.attrs["mode"] = "cell"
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
    if full_de is not None:
        # the replicate: a half of the animals cannot be tested, so the DE set is the full data's;
        # the half only supplies the fold changes the other half is judged against
        r_sig = full_de[keep]["sig"].to_numpy()
    p_lfc, r_lfc = p["lfc"].to_numpy(), r["lfc"].to_numpy()
    defined = np.isfinite(r_lfc) & (r_lfc != 0)
    # 5.3, corrected for chance: every gene the submission calls is judged by the sign of its measured
    # fold change; right minus wrong, so calling everything with random directions scores 0, not 0.5
    called = p_sig & defined
    n_pred, n_real = int(called.sum()), int(r_sig.sum())
    k = int(_sign_agree(p_lfc[called], r_lfc[called]).sum())
    denom = max(n_pred, n_real)
    fidelity = (2 * k - n_pred) / denom if denom else np.nan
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
