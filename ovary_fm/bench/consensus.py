"""``ovary-fm consensus``: what each compartment does under a condition, pooled over the
animals of every dataset that measured it.

This is the biology the benchmark is built on, written out as a result in its own right.
For a condition family (ageing, ovulation early and late, ...) and a compartment, every
context that measured it contributes its animal-level estimate: the difference of the
animals' mean log2(CPM + 1) between the condition and its control, with the standard error
of the moderated t-test (``bench.metrics.moderated_t``). The steps:

1. within a context, its conditions of the group are averaged (they share one control
   group, so the average keeps the mean of the variances and gains no precision);
2. across contexts, a random-effects pooled estimate: weight 1 / (se^2 + tau^2), tau^2 the
   between-context variance (DerSimonian-Laird per gene, summarised by its median);
3. a gene is REPRODUCIBLE when the pooled z-test passes Benjamini-Hochberg at the benchmark's
   FDR, the pooled change reaches ``de.min_abs_lfc``, every context that tested it moves in
   the pooled direction, and at least ``consensus.min_datasets`` different datasets tested it.

Held-out datasets never enter. The genes excluded from scoring (the condition-defining
lists) are kept here and flagged: they are biology, just not a fair test of a model.

Reads ``tables/bench/ceilings.csv`` and ``tables/bench/de/*.csv``, so it can be rerun
without rebuilding the bundles. Writes ``tables/consensus/<group>__<compartment>.csv`` and
``tables/consensus/summary.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..config import slug, tables_dir, write_provenance
from .baselines import weighted_consensus
from .metrics import bh


def _groups(ceilings: pd.DataFrame, spec: dict) -> pd.Series:
    """The pooling group of each bundle: its family, split into time windows where asked."""
    windows = spec.get("time_windows") or {}
    out = []
    for family, t in zip(ceilings["family"].astype(str), pd.to_numeric(ceilings.get("time_h"), errors="coerce")):
        label = family
        for name, (lo, hi) in (windows.get(family) or {}).items():
            if pd.notna(t) and float(lo) < float(t) <= float(hi):
                label = f"{family}_{name}"
                break
        out.append(label)
    return pd.Series(out, index=ceilings.index)


def pool_group(tables: dict, meta: pd.DataFrame, fdr: float, min_lfc: float, min_datasets: int) -> pd.DataFrame | None:
    """tables: bundle_id -> DE table (indexed by gene); meta: the bundles of one group and compartment."""
    per_context = {}
    for context, part in meta.groupby("context", sort=False):
        lfcs, ses, sigs = [], [], []
        for bid in part["bundle_id"]:
            de = tables[bid]
            ok = de["tested"].to_numpy() & np.isfinite(de["lfc_animal"].to_numpy()) & np.isfinite(de["lfc_se"].to_numpy())
            lfcs.append(np.where(ok, de["lfc_animal"].to_numpy(), np.nan))
            ses.append(np.where(ok, de["lfc_se"].to_numpy(), np.nan))
            sigs.append(de["sig"].to_numpy())
        L, S = np.vstack(lfcs), np.vstack(ses)
        with np.errstate(invalid="ignore"):
            n = np.isfinite(L).sum(axis=0)
            lfc = np.where(n > 0, np.nansum(L, axis=0) / np.maximum(n, 1), np.nan)
            se = np.where(n > 0, np.sqrt(np.nansum(S ** 2, axis=0) / np.maximum(n, 1)), np.nan)
        per_context[context] = {"lfc": lfc, "se": se, "sig": np.vstack(sigs).any(axis=0),
                                "dataset": str(part["dataset"].iloc[0]), "n_conditions": int(part.shape[0])}
    if not per_context:
        return None
    genes = next(iter(tables.values())).index
    contexts = list(per_context)
    L = np.vstack([per_context[c]["lfc"] for c in contexts])
    S = np.vstack([per_context[c]["se"] for c in contexts])
    tested = np.isfinite(L) & np.isfinite(S)
    cons = weighted_consensus([np.where(t, l, np.nan) for l, t in zip(L, tested)],
                              [np.where(t, s, np.inf) for s, t in zip(S, tested)],
                              [per_context[c]["sig"] for c in contexts], [1.0] * len(contexts), sim_power=1.0, fdr=fdr)
    lfc, se = cons["lfc"], cons["se"]
    datasets = np.array([per_context[c]["dataset"] for c in contexts])
    n_contexts = tested.sum(axis=0)
    n_datasets = np.array([len(set(datasets[tested[:, g]])) for g in range(L.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(np.isfinite(se) & (se > 0), lfc / se, 0.0)
        same = np.where(tested, np.sign(L) == np.sign(lfc)[np.newaxis, :], True).all(axis=0)
    informative = (n_contexts > 0) & np.isfinite(se)
    pval = np.ones(len(genes))
    pval[informative] = 2.0 * stats.norm.sf(np.abs(z[informative]))
    padj = np.ones(len(genes))
    padj[informative] = bh(pval[informative])
    frame = pd.DataFrame({"gene": np.asarray(genes, dtype=str), "lfc_pooled": lfc, "se_pooled": se, "z": z,
                          "pval": pval, "padj": padj, "n_contexts": n_contexts, "n_datasets": n_datasets,
                          "n_contexts_sig": np.vstack([per_context[c]["sig"] & tested[i] for i, c in enumerate(contexts)]).sum(axis=0),
                          "same_direction": same})
    frame["reproducible"] = (informative & (padj < fdr) & (np.abs(lfc) >= min_lfc) & same & (n_datasets >= min_datasets))
    for i, c in enumerate(contexts):
        frame[f"lfc__{c}"] = L[i]
    # do the contexts tell the same story? Pearson r of their estimates over the genes any of them calls
    any_sig = np.vstack([per_context[c]["sig"] for c in contexts]).any(axis=0)
    pairs = []
    for i in range(len(contexts)):
        for j in range(i + 1, len(contexts)):
            both = tested[i] & tested[j] & any_sig
            r = float(np.corrcoef(L[i][both], L[j][both])[0, 1]) if both.sum() >= 20 else np.nan
            pairs.append({"context_a": contexts[i], "context_b": contexts[j], "r": r, "n_genes": int(both.sum())})
    frame.attrs.update({"contexts": contexts, "datasets": sorted(set(datasets)), "tau2": cons["tau2"], "pairs": pairs})
    return frame[informative].sort_values("z", ascending=False).reset_index(drop=True)


def run(cfg) -> pd.DataFrame:
    write_provenance(cfg, "consensus")
    t3 = cfg["benchmark"]["t3"]
    spec = cfg["benchmark"].get("consensus") or {}
    fdr = float(t3["de"].get("fdr", 0.05))
    min_lfc = float(t3["de"].get("min_abs_lfc", 0.0))
    min_datasets = int(spec.get("min_datasets", 2))
    top_n = int(spec.get("top_n", 15))
    tables = tables_dir(cfg, "bench")
    out_dir = tables_dir(cfg, "consensus")
    ceilings_path = tables / "ceilings.csv"
    if not ceilings_path.exists():
        raise FileNotFoundError(f"{ceilings_path} is missing; run `ovary-fm bench` first")
    ceilings = pd.read_csv(ceilings_path)
    use = ceilings[(ceilings["scorable"] == True) & (ceilings["held_out"] != True)].copy()       # noqa: E712
    if "de_unit" in use and (use["de_unit"] != "animal").any():
        use = use[use["de_unit"] == "animal"]
    use = use[~use["context"].isin(spec.get("exclude_contexts") or [])]
    use["group"] = _groups(use, spec)
    excluded = t3.get("exclude_genes") or {}
    rows, agreement = [], []
    for (group, compartment), meta in use.groupby(["group", "compartment"], sort=True):
        des = {}
        for bid in meta["bundle_id"]:
            path = tables / "de" / f"{slug(bid)}.csv"
            if path.exists():
                de = pd.read_csv(path).set_index("gene")
                if "lfc_animal" in de:
                    des[bid] = de
        meta = meta[meta["bundle_id"].isin(des)]
        if meta.empty:
            continue
        frame = pool_group(des, meta, fdr, min_lfc, min_datasets)
        if frame is None or frame.empty:
            continue
        family = str(meta["family"].iloc[0])
        leak = set(excluded.get("global") or []) | set(excluded.get(family) or [])
        frame["excluded_from_scoring"] = frame["gene"].isin(leak)
        frame.to_csv(out_dir / f"{slug(group)}__{slug(compartment)}.csv", index=False)
        rep = frame[frame["reproducible"]]
        up = rep[rep["lfc_pooled"] > 0].sort_values("z", ascending=False)
        down = rep[rep["lfc_pooled"] < 0].sort_values("z")
        rs = [p["r"] for p in frame.attrs["pairs"] if not np.isnan(p["r"])]
        for pair in frame.attrs["pairs"]:
            agreement.append({"group": group, "compartment": compartment, **pair})
            if not np.isnan(pair["r"]) and pair["r"] < 0 and pair["n_genes"] >= 200:
                print(f"  !! {group} | {compartment}: {pair['context_a']} and {pair['context_b']} DISAGREE "
                      f"(r = {pair['r']:.2f} over {pair['n_genes']} genes): check the labels of one of them")
        rows.append({"group": group, "compartment": compartment, "n_contexts": len(frame.attrs["contexts"]),
                     "min_pairwise_r": float(min(rs)) if rs else np.nan,
                     "n_datasets": len(frame.attrs["datasets"]), "datasets": ";".join(frame.attrs["datasets"]),
                     "contexts": ";".join(frame.attrs["contexts"]), "n_genes": int(frame.shape[0]),
                     "n_reproducible_up": int(up.shape[0]), "n_reproducible_down": int(down.shape[0]),
                     "tau2": float(frame.attrs["tau2"]),
                     "top_up": ", ".join(up["gene"].head(top_n)), "top_down": ", ".join(down["gene"].head(top_n))})
        print(f"  {group} | {compartment}: {len(frame.attrs['datasets'])} dataset(s), {len(frame.attrs['contexts'])} context(s); "
              f"{up.shape[0]} up, {down.shape[0]} down reproducible")
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(agreement).to_csv(out_dir / "agreement.csv", index=False)
    print(f"  -> {out_dir / 'summary.csv'} ({len(summary)} group x compartment tables)")
    return summary
