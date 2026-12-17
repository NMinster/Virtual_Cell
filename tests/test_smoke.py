"""Unit + end-to-end tests.

    pytest -q

The end-to-end test builds the synthetic corpus from
``scripts/make_synthetic.py`` and runs ``ovary-fm all`` on it (qc,
harmonise, bench, the three baseline predictions scored, t1, report),
then the fm stub and t1 inside it. It asserts on the CONTENT of the
outputs: the modality is inferred right, the crosswalk maps what it
should and flags what it should not, the planted responses come out
differential, b0 scores 0 by construction, the transfer baseline beats
the control copy where a source exists, the replicate ceiling is
cross-animal where the design allows, and label transfer recovers the
types.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ovary_fm.bench.metrics import bh, de_members, pds_cosine, rescale  # noqa: E402
from ovary_fm.bench.runner import subsample_by_animal  # noqa: E402
from ovary_fm.qc import knee_cutoff  # noqa: E402
from ovary_fm.config import apply_override, load_config  # noqa: E402
from ovary_fm.harmonise import crosswalk_lookup  # noqa: E402


# --- config and crosswalk -------------------------------------------------------------

def test_config_carries_the_plan():
    cfg = load_config()
    assert cfg["qc"]["max_mito_pct"] == {"cell": 20, "nucleus": 5}
    assert cfg["qc"]["mad"]["n_mads"] == 3
    assert cfg["harmonise"]["gene_space"] == "union"
    assert cfg["benchmark"]["t3"]["n_splits"] == 5 and cfg["benchmark"]["t3"]["base_seed"] == 0
    assert cfg["benchmark"]["t3"]["min_cells"] == 400
    assert cfg["benchmark"]["t3"]["de"]["min_cpm_control"] == 5.0
    assert cfg["benchmark"]["t3"]["de"]["nmae_min_genes"] == 10
    assert cfg["benchmark"]["t3"]["members"] == ["pds_cosine", "expr_mse", "de_direction_fidelity",
                                                 "de_direction_reach", "de_sig_jaccard", "de_lfc_nmae"]
    assert cfg["benchmark"]["t3"]["baseline"] == "b0"                        # the scale is anchored on the control copy
    assert cfg["benchmark"]["t3"]["min_de_genes_to_score"] == 5             # the signal gate
    assert cfg["benchmark"]["t3"]["pds"]["min_pool"] == 5
    assert cfg["benchmark"]["t3"]["anchor_level"] == "context"               # rescaled per context, as the Challenge does
    assert cfg["benchmark"]["t3"]["transfer"] == {"mode": "weighted", "similarity_power": 8}
    assert cfg["benchmark"]["t3"]["max_cells_per_group"] == 1000
    assert cfg["qc"]["cell_calling"]["mode"] == "auto"
    hit = crosswalk_lookup(cfg["crosswalk"], "huang2025", "Cumulus 1")
    assert hit["major"] == "Granulosa" and hit["fine"] == "cumulus cell"
    assert "Egr1" in cfg["benchmark"]["t3"]["exclude_genes"]["ovulation"]
    assert cfg["benchmark"]["margins"]["t3_context_score"] == 0.05
    assert cfg["crosswalk"]["major_types"] == ["Oocytes", "Granulosa", "Luteal", "Theca", "Stromal", "Endothelial",
                                               "Epithelial", "Immune"]
    names = [d["name"] for d in cfg["corpus"]["datasets"]]
    assert {"isola2024", "morris2022", "huang2025", "mouse_comp_30d"} <= set(names)
    own = next(d for d in cfg["corpus"]["datasets"] if d["name"] == "mouse_comp_30d")
    assert own["held_out"] is True and own["enabled"] is True


def test_override_refuses_unknown_keys():
    cfg = load_config()
    apply_override(cfg, "qc.min_counts=300")
    assert cfg["qc"]["min_counts"] == 300
    with pytest.raises(KeyError):
        apply_override(cfg, "qc.no_such_key=1")


def test_crosswalk_lookup_levels():
    cw = load_config()["crosswalk"]
    hit = crosswalk_lookup(cw, "isola2024", "Epithelium B")
    assert hit["major"] == "Endothelial" and hit["cl_id"] == "CL:0002138"
    hit = crosswalk_lookup(cw, "morris2022", "GC_Mural")
    assert hit["major"] == "Granulosa" and hit["cl_id"] == "CL:4033067"
    hit = crosswalk_lookup(cw, "morris2022", "M_immature theca")      # a `verify` id: kept as None, flagged
    assert hit["major"] == "Theca" and hit["cl_id"] is None and hit["status"].endswith("verify_cl_id")
    hit = crosswalk_lookup(cw, "nobody", "granulosa cell")              # the global map
    assert hit["major"] == "Granulosa" and hit["status"] == "mapped_global"
    hit = crosswalk_lookup(cw, "nobody", "mystery cells")
    assert hit["major"] == "Unassigned" and hit["status"] == "unmapped"
    # the stem rule: Huang 2025's numbered clusters and time-split names
    for label, major in (("Granulosa 3", "Granulosa"), ("Stroma 1", "Stromal"), ("Theca_00", "Theca"),
                         ("Luteal Cells", "Luteal"), ("Endothelial 2", "Endothelial"), ("Myeloid", "Immune")):
        hit = crosswalk_lookup(cw, "huang2025", label)
        assert hit["major"] == major, (label, hit)
        assert hit["status"] in ("mapped_dataset", "mapped_global", "mapped_stem")


def test_knee_cutoff_and_group_cap():
    rng = np.random.default_rng(0)
    cells = rng.negative_binomial(5, 5 / 5000, size=5000) + 500        # ~5,000 real cells around 5,000 UMIs
    empties = rng.poisson(40, size=400000)                               # 400,000 empty droplets
    counts = np.concatenate([cells, empties])
    cut = knee_cutoff(counts, expected_cells=8000, min_counts=200)
    kept = counts >= cut
    assert 200 <= cut < 1500 and 4500 <= kept.sum() <= 5500             # the knee keeps the cells, drops the soup
    idx = np.arange(3000)
    animals = np.array(["a"] * 2400 + ["b"] * 500 + ["c"] * 100)
    sub = subsample_by_animal(idx, animals, 1000, np.random.default_rng(0))
    counts_by = pd.Series(animals[sub]).value_counts()
    assert len(sub) <= 1000 and counts_by["a"] > counts_by["b"] > counts_by["c"] >= 1   # proportional, nobody lost
    assert len(subsample_by_animal(idx[:300], animals[:300], 1000, np.random.default_rng(0))) == 300


# --- the members -----------------------------------------------------------------------

def _de(genes, sig, lfc, padj=None):
    lfc = np.asarray(lfc, dtype=float)
    padj = np.where(np.asarray(sig), 0.01, 0.5) if padj is None else np.asarray(padj, dtype=float)
    return pd.DataFrame({"sig": sig, "lfc": lfc, "tested": True, "padj": padj, "pval": padj},
                        index=pd.Index(genes, name="gene"))


def test_de_members_on_toy_tables():
    genes = [f"g{i}" for i in range(12)]
    real = _de(genes, [True] * 10 + [False] * 2, [1.0] * 5 + [-1.0] * 5 + [0.0, 0.0])
    perfect = de_members(real, real, np.ones(12, dtype=bool))
    assert perfect["de_direction_fidelity"] == 1.0 and perfect["de_sig_jaccard"] == 1.0
    assert perfect["de_direction_reach"] == 1.0 and perfect["de_lfc_nmae"] == 0.0
    nothing = _de(genes, [False] * 12, [0.0] * 12)
    none = de_members(nothing, real, np.ones(12, dtype=bool))
    assert none["de_direction_fidelity"] == 0.0 and none["de_sig_jaccard"] == 0.0
    assert none["de_direction_reach"] == 0.0 and none["de_lfc_nmae"] == 1.0
    flipped = _de(genes, [True] * 10 + [False] * 2, [-1.0] * 5 + [1.0] * 5 + [0.0, 0.0])
    bad = de_members(flipped, real, np.ones(12, dtype=bool))
    assert bad["de_direction_fidelity"] == -1.0 and bad["de_sig_jaccard"] == 1.0 and bad["de_lfc_nmae"] == 2.0
    # the exclusion mask leaves the excluded genes out of every member
    keep = np.array([True] * 6 + [False] * 6)
    half = de_members(real, real, keep)
    assert half["n_real_de"] == 6 and half["de_lfc_nmae"] is not None
    # fidelity (preprint 5.3, corrected for chance): a gene the submission calls is judged by the sign of its
    # MEASURED fold change even when the reference does not call it, and wrong calls subtract; here 10 real
    # calls, 12 predicted, 11 right and 1 wrong
    ref = _de(genes, [True] * 10 + [False] * 2, [1.0] * 5 + [-1.0] * 5 + [0.3, -0.3])
    wide = _de(genes, [True] * 12, [1.0] * 5 + [-1.0] * 5 + [0.5, 0.5])
    assert de_members(wide, ref, np.ones(12, dtype=bool))["de_direction_fidelity"] == pytest.approx(10 / 12)
    # reach (5.4): ordered by the submission's adjusted p-value, not by its fold change. The two wrong
    # directions carry the largest fold changes but the worst p-values, so the prefix runs to 8 of 10
    lfc = [1.0] * 4 + [-9.0] + [-1.0] * 4 + [9.0] + [0.0, 0.0]
    padj = [0.001] * 4 + [0.04] + [0.001] * 4 + [0.04] + [0.5, 0.5]
    ranked = de_members(_de(genes, [True] * 10 + [False] * 2, lfc, padj), real, np.ones(12, dtype=bool))
    assert ranked["de_direction_reach"] == pytest.approx(0.8)
    # the replicate's fold-change error takes its gene set and denominator from the full reference (3.2)
    halfA = _de(genes, [False] * 12, [0.8] * 5 + [-0.8] * 5 + [0.0, 0.0])
    halfB = _de(genes, [False] * 12, [1.2] * 5 + [-1.2] * 5 + [0.0, 0.0])
    rep = de_members(halfA, halfB, np.ones(12, dtype=bool), full_de=real)
    assert rep["de_lfc_nmae"] == pytest.approx(0.4)


def test_calling_everything_does_not_pay():
    """The shortcut that let a noise model outscore the transfer baseline on 2026-12-06: when a
    prediction calls every gene with random directions it must gain nothing on the DE members."""
    rng = np.random.default_rng(0)
    n = 2000
    genes = [f"g{i}" for i in range(n)]
    real_sig = np.zeros(n, dtype=bool)
    real_sig[:60] = True
    real_lfc = np.where(real_sig, rng.choice([-1.5, 1.5], n), rng.normal(0, 0.1, n))
    real = _de(genes, real_sig, real_lfc)
    keep = np.ones(n, dtype=bool)
    noise = de_members(_de(genes, np.ones(n, dtype=bool), rng.choice([-2.0, 2.0], n)), real, keep)
    assert abs(noise["de_direction_fidelity"]) < 0.08 and noise["de_sig_jaccard"] < 0.05
    assert noise["de_lfc_nmae"] > 1.0 and noise["de_direction_reach"] < 0.5
    honest = de_members(_de(genes, real_sig, np.where(real_sig, real_lfc * 0.8, 0.0)), real, keep)
    assert honest["de_direction_fidelity"] == 1.0 and honest["de_sig_jaccard"] == 1.0 and honest["de_lfc_nmae"] < 0.25


def test_animal_level_de():
    """The animal is the replicate: a shift every animal shares is found; a difference carried by
    one animal's library is not, however many cells that animal has."""
    from ovary_fm.bench.metrics import de_table
    rng = np.random.default_rng(1)
    n_genes, per = 600, 300
    base = rng.gamma(2.0, 2.0, n_genes) + 1.0

    def animal(mult):
        return rng.poisson(np.tile(base * mult * rng.lognormal(0, 0.05, n_genes), (per, 1)))

    shared = np.ones(n_genes)
    shared[:30] = 3.0                                     # every treated animal
    odd = np.ones(n_genes)
    odd[30:90] = 3.0                                      # one treated animal only: its batch, not the condition
    ctrl = [animal(np.ones(n_genes)) for _ in range(3)]
    pert = [animal(shared), animal(shared), animal(shared * odd)]
    Xc, Xp = sp.csr_matrix(np.vstack(ctrl).astype(np.float32)), sp.csr_matrix(np.vstack(pert).astype(np.float32))
    ac, ap = np.repeat(["c1", "c2", "c3"], per), np.repeat(["p1", "p2", "p3"], per)
    genes = [f"g{i}" for i in range(n_genes)]
    cfg = {"unit": "animal", "min_abs_lfc": 0.585, "fdr": 0.05, "min_cpm_control": 5.0}
    by_animal = de_table(Xp, Xc, genes, cfg, animals_group=ap, animals_control=ac)
    by_cell = de_table(Xp, Xc, genes, dict(cfg, unit="cell", min_abs_lfc=0.0))
    assert by_animal.attrs["mode"] == "animal" and by_animal["sig"].to_numpy()[:30].mean() >= 0.9
    assert by_animal["sig"].to_numpy()[30:90].mean() <= 0.1          # the one-animal effect is not called
    assert by_cell["sig"].to_numpy()[30:90].mean() >= 0.9            # the cell-level test calls all of it
    assert by_animal["sig"].to_numpy()[90:].mean() <= 0.02
    # a prediction is "called" by effect size alone
    eff = de_table(Xp, Xc, genes, cfg, mode="effect")
    assert eff["sig"].to_numpy()[:30].all() and (eff["pval"] == 1.0).all()


def test_pooled_response(synthetic):
    """The biology table: the planted ageing response of the stroma comes out as reproducible
    across the three synthetic ageing datasets, in the right directions."""
    cons = synthetic["results"] / "tables" / "consensus"
    summary = pd.read_csv(cons / "summary.csv")
    row = summary[(summary["group"] == "ageing") & (summary["compartment"] == "Stromal")].iloc[0]
    assert row["n_datasets"] >= 2 and "Cdkn1a" in row["top_up"] and "Col1a1" in row["top_down"]
    table = pd.read_csv(cons / "ageing__Stromal.csv").set_index("gene")
    assert table.loc["Cdkn1a", "reproducible"] and table.loc["Cdkn1a", "lfc_pooled"] > 0.585
    assert table["reproducible"].sum() <= 15                                # the planted genes, not hundreds
    assert table.loc["Xist", "excluded_from_scoring"]                        # kept as biology, flagged
    # a single dataset cannot make a gene reproducible
    single = summary[summary["n_datasets"] < 2]
    assert len(single) and (single[["n_reproducible_up", "n_reproducible_down"]].to_numpy() == 0).all()


def test_cell_calling_unit_is_the_library():
    """A curated object of several animals must not be read as one overloaded lane."""
    from ovary_fm.qc import call_cells
    import anndata as ad
    rng = np.random.default_rng(0)
    n = 70000
    obs = pd.DataFrame({"mouse": rng.choice(["m1", "m2", "m3", "m4"], n)}, index=[f"c{i}" for i in range(n)])
    adata = ad.AnnData(X=sp.csr_matrix((n, 1), dtype=np.float32), obs=obs)
    metrics = pd.DataFrame({"total_counts": rng.integers(800, 6000, n)})
    q = {"min_counts": 200, "cell_calling": {"mode": "auto", "max_barcodes_per_sample": 60000, "min_median_counts": 500, "expected_cells": 8000}}
    keep, rows = call_cells(adata, metrics, q, {"name": "x", "animal_key": "mouse"})
    assert keep.all() and rows == []                                       # four animals of ~17,500: no lane is overloaded
    keep, rows = call_cells(adata, metrics, q, {"name": "x"})
    assert len(rows) == 1 and rows[0]["barcodes"] == n                      # with no animal column it is read as one lane of 70,000
    for off in ("off", False):                                               # YAML turns a bare `off` into False
        keep, rows = call_cells(adata, metrics, q, {"name": "x", "cell_calling": {"mode": off}})
        assert keep.all() and rows == []
    cfg = load_config()
    mc = next(d for d in cfg["corpus"]["datasets"] if d["name"] == "mouse_comp_30d")
    assert mc["cell_calling"] == {"mode": "off"} and mc["held_out"] is True


def test_plate_cells_survive_qc():
    """Hand-picked oocytes on plates (millions of reads, 13,000 genes) are not droplets: the gene
    ceiling and the MAD bounds must not delete them (they did: 18 of 240 left in Gaylord 2025)."""
    import inspect
    from ovary_fm import qc
    src = inspect.getsource(qc.qc_one)
    assert "| plate" in src and "& ~plate" in src
    cfg = load_config()
    assert "Smart-seq2" in cfg["qc"]["plate"]["assays"] and cfg["qc"]["plate"]["min_genes"] == 2000
    gay = next(d for d in cfg["corpus"]["datasets"] if d["name"] == "gaylord2025_mouse")
    assert gay["label_key"] == "cell.type" and gay["keep_where"] == {"QC_Filter": "Kept"}
    from ovary_fm.harmonise import crosswalk_lookup
    assert crosswalk_lookup(cfg["crosswalk"], "gaylord2025_mouse", "Smooth Muscle")["major"] == "Stromal"
    assert crosswalk_lookup(cfg["crosswalk"], "gaylord2025_mouse", "Oocyte")["major"] == "Oocytes"


def test_kinetic_arm():
    """dx/dt = production - decay: on a simulated time course the kinetic fit must beat the nearest
    measured time point at every held-out hour and the straight line at the early one, where the
    response is most curved; and it must read sustained, transient and delayed genes as such."""
    from ovary_fm.models.kinetic import baselines, fit, predict, response_class
    rng = np.random.default_rng(0)
    G, hours, reps = 300, np.array([0.0, 3.0, 6.0, 9.0, 12.0]), 3
    hl = rng.choice([0.5, 1.0, 2.0, 4.0], G)
    gam = np.log(2) / hl
    x0 = rng.gamma(2, 20, G) + 5
    a1 = x0 * rng.choice([0.2, 1.0, 4.0, 10.0], G)
    a2 = np.where(rng.random(G) < 0.5, a1, x0)
    t2 = rng.choice([2.0, 4.0, 5.0], G)

    def truth(t):
        early = a1 + (x0 - a1) * np.exp(-gam * np.minimum(t, t2))
        return np.where(t > t2, a2 + (early - a2) * np.exp(-gam * np.clip(t - t2, 0, None)), early)

    def observe(hs):
        Y = np.array([truth(h) * rng.lognormal(0, 0.1, G) for h in hs for _ in range(reps)]).T
        return Y, np.repeat(hs, reps)

    rmse = {}
    for T in (3.0, 6.0, 9.0):
        train = [h for h in hours if h != T]
        Y, t = observe(train)
        params = fit(Y, t)
        target = np.log2(truth(T) + 1)
        base = baselines({h: np.log2(truth(h) + 1) for h in train}, T)
        rmse[T] = {"kinetic": np.sqrt(np.mean((np.log2(predict(params, T) + 1) - target) ** 2)),
                   **{k: np.sqrt(np.mean((v - target) ** 2)) for k, v in base.items()}}
        assert rmse[T]["kinetic"] < rmse[T]["nearest"]
    assert rmse[3.0]["kinetic"] < rmse[3.0]["linear"]
    # the fitted shapes read as biology
    Y, t = observe(hours)
    full = fit(Y, t)
    table = pd.DataFrame({"shape": full["shape"], "t2": full["t2"], "half_life_h": full["half_life_h"],
                          "log2fc_phase1": np.log2(full["a1"] + 1) - np.log2(full["x0"] + 1),
                          "log2fc_phase2": np.log2(full["a2"] + 1) - np.log2(full["x0"] + 1)})
    cls = response_class(table)["response_class"].to_numpy()
    flat, moved = a1 == x0, a1 != x0
    assert (cls[flat] == "unchanged").mean() > 0.8
    transient = moved & (a2 == x0) & (hl <= 2)
    assert np.isin(cls[transient], ["transient", "reversing"]).mean() > 0.6
    assert np.isin(cls[moved & (a2 == a1)], ["sustained", "sustained_two_phase"]).mean() > 0.6
    # the signalling prior is in place and well formed
    cfg = load_config()
    assert cfg["benchmark"]["kinetic"]["priors"] == ["config/priors/lh_cascade.yaml"]
    import yaml
    prior = yaml.safe_load(open(REPO_ROOT / "config" / "priors" / "lh_cascade.yaml"))
    assert [tier["name"] for tier in prior["tiers"]][:3] == ["immediate_early", "early_mediators", "effectors"]


def test_expression_error_is_noise_corrected():
    from ovary_fm.bench.metrics import expr_error_parts, expr_ratio, jackknife_noise, pseudobulk_log, specificity
    rng = np.random.default_rng(0)
    mu = rng.gamma(0.3, 3.0, 400)
    shift = mu.copy()
    shift[:40] *= 3.0
    draw = lambda m, n: sp.csr_matrix(rng.poisson(np.tile(m, (n, 1))).astype(np.float32))
    ctrl, a, b = draw(mu, 300), draw(shift, 150), draw(shift, 150)
    keep = np.ones(400, dtype=bool)
    pb = lambda X: pseudobulk_log(X, 5e4)
    c = lambda X: jackknife_noise(X, keep, 5e4)
    assert 0 < c(a) and c(draw(shift, 600)) < c(a)                         # more cells, less noise
    # a repeat of the experiment: near 0 once corrected; the control copy: near 1
    N_r, D = expr_error_parts(pb(a), pb(b), pb(ctrl), keep, c(a), c(b), c(ctrl))
    N_0, _ = expr_error_parts(pb(ctrl), pb(b), pb(ctrl), keep, c(ctrl), c(b), c(ctrl))
    assert D > 0 and abs(expr_ratio(N_r, D)) < 0.15 and 0.8 < expr_ratio(N_0, D) < 1.2
    # uncorrected, the repeat would look far worse than it is
    assert ((pb(a) - pb(b)) ** 2).mean() > 5 * abs(N_r)
    assert np.isnan(expr_ratio(1.0, -0.1))                                 # no effect above the noise: undefined
    # the context-specific part: a prediction equal to the transfer has slope 0, the truth has slope 1
    y, m = np.array([1.0, 2.0, -1.0, 0.5, 3.0, -2.0]), np.array([1.0, 1.0, -1.0, 0.0, 1.0, -1.0])
    mask = np.ones(6, dtype=bool)
    assert specificity(m, y, m, mask)["spec_slope"] == pytest.approx(0.0)
    assert specificity(y, y, m, mask)["spec_slope"] == pytest.approx(1.0)
    assert specificity((y + m) / 2, y, m, mask)["spec_slope"] == pytest.approx(0.5)


def test_weighted_consensus():
    from ovary_fm.bench.baselines import control_similarity, weighted_consensus
    lfc_a, lfc_b = np.array([2.0, 0.0, 1.0, -1.0]), np.array([0.0, 0.0, 1.0, 1.0])
    se_a, se_b = np.array([0.1, 0.1, 0.1, 0.1]), np.array([1.0, 0.1, 0.1, np.inf])
    sig = [np.array([True, False, True, True]), np.array([False, False, True, False])]
    out = weighted_consensus([lfc_a, lfc_b], [se_a, se_b], sig, [1.0, 1.0])
    assert out["lfc"][0] > 1.0                     # the precise source dominates the noisy one
    assert out["lfc"][3] == pytest.approx(-1.0)    # an untested source (se = inf) has no say
    assert out["carried"][2] and not out["carried"][1]       # agreed and significant; flat everywhere
    # a source whose control cells resemble the target less counts for less
    near = weighted_consensus([lfc_a, lfc_b], [se_a, se_a], sig, [1.0, 0.5])
    even = weighted_consensus([lfc_a, lfc_b], [se_a, se_a], sig, [1.0, 1.0])
    assert near["lfc"][0] > even["lfc"][0] and near["weights"][0] > 0.9
    # one source: the consensus is that source
    one = weighted_consensus([lfc_a], [se_a], [sig[0]], [0.9])
    assert np.allclose(one["lfc"], lfc_a) and one["tau2"] == 0.0
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert control_similarity(x, x, np.ones(11, dtype=bool)) == pytest.approx(1.0)


def test_pds_and_rescale():
    keep = np.ones(3, dtype=bool)
    pool = {"a": np.array([1.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0]), "c": np.array([0.0, 0.0, 1.0])}
    assert pds_cosine(np.array([0.9, 0.1, 0.0]), "a", pool, keep) == 1.0
    assert pds_cosine(np.array([0.0, 0.0, 0.0]), "a", pool, keep) == 0.5      # zero norm: distance 1 to all, all tied
    assert pds_cosine(np.array([0.0, 0.0, 1.0]), "a", pool, keep) == 0.25     # c closer, b tied: mid-rank 1.5 of 2
    assert pds_cosine(np.array([0.0, 0.2, 1.0]), "a", pool, keep) == 0.0      # both others closer
    assert rescale("x", 0.5, 0.5, 0.9) == 0.0 and rescale("x", 0.9, 0.5, 0.9) == 1.0
    assert rescale("expr_mse", 0.02, 0.10, 0.01) == pytest.approx(0.888, abs=1e-2)
    assert rescale("expr_mse", 0.5, 0.10, 0.01, {"expr_mse": [0, 1]}) == 0.0
    assert rescale("de_lfc_nmae", 10.0, 1.0, 0.4, {"de_lfc_nmae_floor": -6}) == -6.0
    assert np.isnan(rescale("x", 0.5, 0.5, 0.5))
    p = bh(np.array([0.01, 0.04, 0.03, 0.5]))
    assert p.max() <= 1.0 and p[0] <= p[3]


# --- end to end ------------------------------------------------------------------------

def _run(args, cwd):
    cmd = [sys.executable, "-m", "ovary_fm.cli"] + args
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"{' '.join(cmd)}\n--- stdout ---\n{res.stdout[-6000:]}\n--- stderr ---\n{res.stderr[-6000:]}")
    return res.stdout


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("fake")
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "make_synthetic.py"), "--out", str(out),
                          "--n-per-animal", "260", "--n-extra-genes", "500"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-4000:]
    sets = [f"--set=paths.corpus_manifest={out / 'corpus.yaml'}", f"--set=paths.crosswalk={out / 'crosswalk.yaml'}",
            f"--set=paths.benchmark={out / 'benchmark.yaml'}", "--data", str(out / "data"), "--results", str(out / "results")]
    log = _run(["all"] + sets, REPO_ROOT)
    return {"out": out, "sets": sets, "log": log, "results": out / "results", "data": out / "data"}


def test_qc_infers_the_modality_and_keeps_the_design(synthetic):
    qc = pd.read_csv(synthetic["results"] / "tables" / "qc" / "qc_summary.csv").set_index("dataset")
    assert qc.loc["synth_isola", "suspension_type"] == "cell"
    assert qc.loc["synth_benayoun", "suspension_type"] == "nucleus"
    assert qc.loc["synth_mouse_comp", "suspension_type"] == "nucleus"
    assert qc.loc["synth_isola", "n_animals"] == 8 and qc.loc["synth_huang", "n_animals"] == 9
    assert qc.loc["synth_benayoun", "n_animals"] == 6            # read from the GEO RAW layout, one matrix per animal
    assert qc.loc["synth_benayoun", "n_author_labels"] == 9      # the labels came from the cell_info table
    assert qc.loc["synth_unlabelled", "n_author_labels"] == 1    # 'unlabelled'
    assert qc.loc["synth_unlabelled", "n_animals"] == 6          # twelve csv libraries, animal_regex folds them to six
    assert set(qc.loc["synth_unlabelled", "conditions"].split(";")) == {"young", "old"}   # regex patterns on the sample names
    assert set(qc.loc["synth_huang", "conditions"].split(";")) == {"hcg_0h", "hcg_4h", "hcg_12h"}
    for name in qc.index:
        assert qc.loc[name, "cells_out"] >= 0.8 * qc.loc[name, "cells_in"]
    drop = pd.read_csv(synthetic["results"] / "tables" / "qc" / "synth_benayoun_dropoff.csv")
    assert drop["step"].str.contains("nucleus").any()


def test_harmonise_crosswalk_and_corpus(synthetic):
    import anndata as ad

    manifest = pd.read_csv(synthetic["results"] / "tables" / "harmonise" / "manifest.csv").set_index("dataset")
    assert manifest.loc["synth_isola", "crosswalk_coverage"] == 1.0
    assert manifest.loc["synth_huang", "crosswalk_coverage"] == 1.0
    assert manifest.loc["synth_benayoun", "n_unmapped_labels"] == 1          # "mystery cells"
    assert bool(manifest.loc["synth_mouse_comp", "held_out"]) is True
    review = pd.read_csv(synthetic["results"] / "tables" / "harmonise" / "crosswalk_review.csv")
    unmapped = review[review["crosswalk_status"] == "unmapped"]
    assert list(unmapped["author_label"]) == ["mystery cells"]
    assert (review.loc[review["author_label"] == "Epithelium B", "major_type"] == "Endothelial").all()
    corpus = ad.read_h5ad(synthetic["data"] / "corpus" / "corpus.h5ad")
    assert set(corpus.obs["dataset"]) == {"synth_isola", "synth_benayoun", "synth_unlabelled", "synth_huang"}
    # the unlabelled dataset got its types transferred, and they are right
    un = corpus[corpus.obs["dataset"] == "synth_unlabelled"]
    assert set(un.obs["crosswalk_status"].astype(str)) <= {"transferred", "transferred_low_confidence"}
    assert manifest.loc["synth_unlabelled", "labels"] == "transferred"
    cell_info = pd.read_csv(synthetic["data"] / "raw" / "synth_unlabelled" / "synth_unlabelled_cell_info.txt.gz", sep="\t").set_index("cell")
    bare = [i.split(":", 1)[1] for i in un.obs_names]
    assert (un.obs["major_type"].astype(str).to_numpy() == cell_info["true_type"].reindex(bare).to_numpy()).mean() > 0.95
    assert set(un.obs["assay"].astype(str)) == {"10x 3'", "Smart-seq2"}     # assay_patterns per library
    assert (synthetic["data"] / "corpus" / "heldout_synth_mouse_comp.h5ad").exists()
    assert "suspension_type" in corpus.obs and set(corpus.obs["suspension_type"]) == {"cell", "nucleus"}
    truth = corpus.obs["major_type"].astype(str)
    assert (truth == "Unassigned").mean() < 0.15
    # the crosswalk recovers the planted type wherever it maps
    raw = ad.read_h5ad(synthetic["data"] / "raw" / "synth_isola" / "synth_isola.h5ad")
    joined = corpus.obs.loc[corpus.obs["dataset"] == "synth_isola", "major_type"].astype(str)
    planted = raw.obs["true_type"].reindex([i.split(":", 1)[1] for i in joined.index]).to_numpy()
    assert (joined.to_numpy() == planted).mean() > 0.99


def test_bench_ceilings_and_baselines(synthetic):
    ceilings = pd.read_csv(synthetic["results"] / "tables" / "bench" / "ceilings.csv")
    scorable = ceilings[ceilings["scorable"]]
    assert len(scorable) >= 8
    # the held-out surgery context is built (its own replicate ceiling), the rare compartments are listed not scored
    assert (ceilings["context"] == "synth_mouse_comp_surgery").any()
    oocytes = ceilings[ceilings["compartment"] == "Oocytes"]
    assert len(oocytes) and not oocytes["scorable"].any()
    # cross-animal halves where the design allows (4 + 4, 3 + 3, 3 per time point, 2 + 2)
    assert (scorable["replicate_level"] == "animals").all()
    # the planted ageing response comes out differential in the stroma, and the b1 transfer exists across the two ageing sets
    iso = scorable[(scorable["context"] == "synth_isola_ageing") & (scorable["compartment"] == "Stromal")].iloc[0]
    assert iso["n_de_real"] >= 4 and iso["n_b1_sources"] >= 1          # the other ageing datasets (labelled or transferred)
    de = pd.read_csv(synthetic["results"] / "tables" / "bench" / "de" / "synth_isola_ageing_age_9mo_Stromal.csv").set_index("gene")
    assert de.loc["Cdkn1a", "sig"] and de.loc["Cdkn1a", "lfc"] > 1 and de.loc["Col1a1", "lfc"] < -0.5
    # ovulation has no other dataset to transfer from
    hu = scorable[scorable["context"] == "synth_huang_ovulation"]
    assert (hu["n_b1_sources"] == 0).all()
    # the excluded immediate-early genes are out of the kept DE count
    g4 = hu[(hu["condition"] == "hcg_4h") & (hu["compartment"] == "Granulosa")].iloc[0]
    assert g4["n_de_real_kept"] < g4["n_de_real"]
    # b0 is a worse fit than the replicate on the DE members wherever there are DE genes, and on the
    # noise-corrected expression error wherever the effect is large enough to stand above its noise
    assert (scorable["de_unit"] == "animal").all()                         # the animal is the unit of the real test
    with_de = scorable[scorable["n_de_real_kept"] >= 5]
    assert (with_de["b0_de_direction_fidelity"] <= with_de["r_de_direction_fidelity"]).all()
    big = scorable[(scorable["context"] == "synth_huang_ovulation") & (scorable["n_de_real_kept"] >= 5)]
    big = big.dropna(subset=["b0_expr_mse", "r_expr_mse"])
    assert len(big) >= 2 and (big["b0_expr_mse"] >= big["r_expr_mse"]).all()
    # a replicate reproduces the animal-level DE genes: most directions right, most of the set shared
    assert (with_de["r_de_direction_fidelity"] >= 0.5).all() and (with_de["r_de_sig_jaccard"] >= 0.5).all()
    assert (big["b0_expr_mse"].between(0.7, 1.3)).all()                   # the control copy scores about 1 (preprint 4.2)
    # the weighted transfer says where its weight went
    assert iso["b1_mode"] == "weighted" and iso["n_b1_genes_carried"] >= 1


def test_scores_are_anchored(synthetic):
    tables = synthetic["results"] / "tables" / "bench"
    b0 = pd.read_csv(tables / "scores_b0.csv")
    b1 = pd.read_csv(tables / "scores_b1.csv")
    stub = pd.read_csv(tables / "scores_stub.csv")
    # b0 scored against itself is exactly 0 on every deterministic member (the scale is anchored on it)
    for m in ("expr_mse", "de_direction_fidelity", "de_sig_jaccard"):
        assert np.allclose(b0[f"s_{m}"].dropna(), 0.0, atol=1e-9)
    assert np.allclose(b0["bundle_score"].dropna(), 0.0, atol=1e-9)
    # the score proper is per context (a member averaged over the bundles, then rescaled): b0 is 0 there too
    s0 = pd.read_csv(tables / "scores_b0_summary.csv")
    assert np.allclose(s0["context_score"].dropna(), 0.0, atol=1e-9)
    # b1 is scored as a model: positive where a source carries the same response
    assert (b1["bundle_score"] > 0).mean() >= 0.75
    s1 = pd.read_csv(tables / "scores_b1_summary.csv")
    assert s1.loc[s1["context"] == "OVERALL", "context_score"].iloc[0] > 0
    # the context-specific part: the transfer recovers none of it by construction (its own slope is 0),
    # while a replicate recovers about all of it
    assert "spec_slope" in b1 and np.allclose(b1["spec_slope"].dropna(), 0.0, atol=0.35)
    assert b1["r_spec_slope"].dropna().between(0.3, 1.7).all() and b1["r_spec_slope"].notna().any()
    # where a transfer source exists the transfer beats the control copy on the DE members
    merged = b1.merge(b0, on="bundle_id", suffixes=("_b1", "_b0"))
    merged = merged[merged["n_real_de_b1"] >= 5]
    assert len(merged) >= 2
    assert (merged["u_de_direction_fidelity_b1"] > merged["u_de_direction_fidelity_b0"]).mean() >= 0.75
    assert (merged["u_de_sig_jaccard_b1"] > merged["u_de_sig_jaccard_b0"]).mean() >= 0.75
    # the transfer must not blow up the expression error (a dozen planted genes barely move the pseudobulk)
    assert (merged["u_expr_mse_b1"] <= merged["u_expr_mse_b0"] * 1.5).all()
    # the stub is the transfer plus noise: noise must not pay (it did, under the cell-level test, on 2026-12-06)
    ss = pd.read_csv(tables / "scores_stub_summary.csv").set_index("context")["context_score"]
    sb = s1.set_index("context")["context_score"]
    shared = [c for c in sb.index if c in ss.index and c != "OVERALL"]
    assert len(shared) >= 2 and all(ss[c] <= sb[c] + 0.05 for c in shared)
    # the stub covers every scorable bundle, and the summary has one row per context plus OVERALL
    ceilings = pd.read_csv(tables / "ceilings.csv")
    assert set(stub["bundle_id"]) == set(ceilings.loc[ceilings["scored"] == True, "bundle_id"])
    assert (ceilings["scored"] == True).sum() < ceilings["scorable"].sum()      # the gate removes the null compartments
    summary = pd.read_csv(tables / "scores_stub_summary.csv")
    assert summary["context"].iloc[-1] == "OVERALL" and summary.shape[0] == 6


def test_t1_recovers_the_types(synthetic):
    t1 = pd.read_csv(synthetic["results"] / "tables" / "bench" / "t1_logreg.csv").set_index("held_out")
    assert set(t1.index) == {"synth_isola", "synth_benayoun", "synth_huang", "synth_mouse_comp"}   # never the unlabelled one
    assert (t1["macro_f1"] > 0.85).all()
    assert t1.loc["synth_mouse_comp", "role"] == "test_only"
    per_type = pd.read_csv(synthetic["results"] / "tables" / "bench" / "t1_logreg_per_type.csv")
    assert per_type.loc[per_type["major_type"] == "Oocytes", "f1"].mean() > 0.7


def test_fm_stub_and_report(synthetic):
    log = _run(["fm", "--tool", "stub"] + synthetic["sets"], REPO_ROOT)
    emb = synthetic["results"] / "fm" / "stub" / "embedding.parquet"
    assert emb.exists()
    _run(["t1", "--rep", str(emb)] + synthetic["sets"], REPO_ROOT)
    rep = pd.read_csv(synthetic["results"] / "tables" / "bench" / "t1_rep_stub.csv").set_index("held_out")
    assert (rep["macro_f1"] > 0.6).all()
    _run(["fm-compare"] + synthetic["sets"], REPO_ROOT)
    assert (synthetic["results"] / "tables" / "bench" / "fm_compare.csv").exists()
    _run(["train", "--arm", "a"] + synthetic["sets"], REPO_ROOT)
    assert (synthetic["results"] / "train" / "arm_a" / "train.sbatch").exists()
    _run(["report"] + synthetic["sets"], REPO_ROOT)
    text = (synthetic["results"] / "report" / "first_results.md").read_text()
    assert "T3 bundles and ceilings" in text and "T1 label transfer" in text and "mystery cells" in text
    prov = list((synthetic["results"] / "provenance").glob("bench_*.json"))
    assert prov
