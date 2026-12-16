"""``ovary-fm kinetic``: a mechanistic arm for time courses.

The idea. The level x of a transcript in a compartment obeys production minus decay,

    dx/dt = alpha(t) - gamma * x,

so after a stimulus (hCG at t = 0) a gene cannot jump: it relaxes towards a new level at
a rate set by its half-life, ln 2 / gamma. Three nested shapes follow from letting the
production rate change at most twice, and each has a closed form:

* ``constant``  x(t) = x0
* ``step``      production changes once, at t = 0:
                x(t) = a1 + (x0 - a1) exp(-gamma t)
* ``impulse``   production changes at t = 0 and again at t2 (on, then off, or the reverse):
                the step solution up to t2, then relaxation from x(t2) towards a2

For a fixed (gamma, t2) every shape is LINEAR in its levels (x0, a1, a2), so the fit is a
grid over half-lives and switch times with one least-squares solve per grid point, for all
genes at once. The half-life carries a log-normal prior (median ``prior_half_life_h``); a
table of measured half-lives, when one is supplied, replaces the prior's centre gene by
gene. The shape is chosen by BIC.

What it is tested on (preregistration H7 / KR7). For every time course with at least four
time points, each interior time point is held out in turn, the model is fitted to the
animals of the other time points, and its prediction is compared with the measured mean of
the held-out animals, against three statistics-only alternatives: the nearest measured
time point, the earlier one carried forward, and the straight line between the neighbours
(in log space). The last is the one to beat. A leave-one-animal-out error says what one
more animal would have told us.

Everything is in log2(CPM + 1) of per-animal pseudobulks, the same quantity the animal-level
DE test uses. Writes ``tables/kinetic/holdout.csv`` (one row per context, compartment,
held-out time and method), ``holdout_summary.csv``, the fitted parameters of the full time
course per context and compartment, and ``cross_context.csv`` (a time course fitted in one
dataset, read off at the time points of another).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..bench.metrics import animal_pseudobulks, bh, moderated_t
from ..config import slug, tables_dir, write_provenance

SHAPES = ("constant", "step", "impulse")


def _basis(times: np.ndarray, gamma: float, t2: float | None, shape: str) -> np.ndarray:
    """Columns multiply (x0, a1, a2): the closed-form solution is linear in them."""
    t = np.asarray(times, dtype=float)
    if shape == "constant":
        return np.ones((len(t), 1))
    e = np.exp(-gamma * t)
    if shape == "step":
        return np.column_stack([e, 1.0 - e])
    late = t > t2
    e2 = np.exp(-gamma * np.clip(t - t2, 0.0, None))
    c0 = e
    c1 = np.where(late, e2 - e, 1.0 - e)
    c2 = np.where(late, 1.0 - e2, 0.0)
    return np.column_stack([c0, c1, c2])


def fit(Y: np.ndarray, times: np.ndarray, spec: dict | None = None, gene_half_life: np.ndarray | None = None) -> dict:
    """Y: genes x observations, CPM (linear); times: hours, one per observation.

    Returns per-gene arrays: shape, half_life_h, t2, x0, a1, a2, sse (log2 scale), bic."""
    spec = spec or {}
    Y = np.asarray(Y, dtype=float)
    G, n = Y.shape
    logY = np.log2(Y + 1.0)
    half_lives = np.asarray(spec.get("half_life_grid_h") or np.geomspace(0.25, 24.0, 14), dtype=float)
    span = float(np.max(times))
    t2_grid = np.asarray(spec.get("switch_grid_h") or np.arange(1.0, max(span, 1.1), 1.0), dtype=float)
    t2_grid = t2_grid[t2_grid < span]
    prior_med = float(spec.get("prior_half_life_h", 4.0))
    prior_w = float(spec.get("prior_weight", 0.05))
    centre = np.full(G, np.log(prior_med)) if gene_half_life is None else \
        np.where(np.isfinite(gene_half_life) & (gene_half_life > 0), np.log(np.where(gene_half_life > 0, gene_half_life, 1.0)),
                 np.log(prior_med))
    k = {"constant": 1, "step": 3, "impulse": 5}
    best = {s: {"loss": np.full(G, np.inf), "sse": np.full(G, np.inf), "hl": np.full(G, np.nan), "t2": np.full(G, np.nan),
                "coef": np.zeros((G, 3))} for s in SHAPES}

    # least squares with weights 1 / (y + 1)^2: relative error, which is what the log-scale loss measures
    W = 1.0 / (Y + 1.0) ** 2

    def consider(shape, hl, t2):
        B = _basis(times, np.log(2.0) / hl if hl else 0.0, t2, shape)
        A = np.einsum("nk,gn,nl->gkl", B, W, B) + 1e-9 * np.eye(B.shape[1])
        rhs = np.einsum("nk,gn->gk", B, W * Y)
        coef = np.clip(np.linalg.solve(A, rhs[..., np.newaxis])[..., 0], 0.0, None)     # levels cannot be negative
        sse = ((np.log2(coef @ B.T + 1.0) - logY) ** 2).sum(axis=1)
        loss = sse + (prior_w * n * (np.log(hl) - centre) ** 2 if hl else 0.0)
        b = best[shape]
        better = loss < b["loss"]
        b["loss"][better], b["sse"][better] = loss[better], sse[better]
        b["hl"][better] = hl if hl else np.nan
        b["t2"][better] = t2 if t2 is not None else np.nan
        b["coef"][better, : coef.shape[1]] = coef[better]

    consider("constant", None, None)
    for hl in half_lives:
        consider("step", hl, None)
        for t2 in t2_grid:
            consider("impulse", hl, t2)
    bic = np.vstack([n * np.log(best[s]["loss"] / n + 1e-9) + k[s] * np.log(n) for s in SHAPES])
    pick = bic.argmin(axis=0)
    out = {"shape": np.array(SHAPES)[pick], "bic": bic.min(axis=0)}
    for key in ("sse", "hl", "t2"):
        out[{"hl": "half_life_h"}.get(key, key)] = np.choose(pick, [best[s][key] for s in SHAPES])
    coef = np.stack([best[s]["coef"] for s in SHAPES])[pick, np.arange(G)]
    out["x0"] = coef[:, 0]
    out["a1"] = np.where(pick == 0, coef[:, 0], coef[:, 1])
    out["a2"] = np.where(pick == 2, coef[:, 2], out["a1"])
    return out


def predict(params: dict, t: float) -> np.ndarray:
    """CPM of every gene at hour t."""
    G = len(params["shape"])
    out = np.array(params["x0"], dtype=float)
    for shape in ("step", "impulse"):
        sel = np.where(params["shape"] == shape)[0]
        if not len(sel):
            continue
        gamma = np.log(2.0) / params["half_life_h"][sel]
        x0, a1, a2, t2 = params["x0"][sel], params["a1"][sel], params["a2"][sel], params["t2"][sel]
        if shape == "step":
            out[sel] = a1 + (x0 - a1) * np.exp(-gamma * t)
        else:
            early = a1 + (x0 - a1) * np.exp(-gamma * np.minimum(t, t2))
            out[sel] = np.where(t > t2, a2 + (early - a2) * np.exp(-gamma * np.clip(t - t2, 0, None)), early)
    assert out.shape == (G,)
    return np.clip(out, 0.0, None)


def response_class(table: pd.DataFrame, min_lfc: float = 0.585) -> pd.DataFrame:
    """Read the fitted shapes as biology. `onset_h` is when production first changes by at
    least `min_lfc`: 0 for an immediate response, the switch time for a delayed one."""
    p1, p2 = table["log2fc_phase1"].to_numpy(), table["log2fc_phase2"].to_numpy()
    shape = table["shape"].to_numpy()
    moved1, moved2 = np.abs(p1) >= min_lfc, np.abs(p2) >= min_lfc
    cls = np.full(len(table), "unchanged", dtype=object)
    cls[(shape == "step") & moved1] = "sustained"
    imp = shape == "impulse"
    cls[imp & moved1 & ~moved2] = "transient"
    cls[imp & ~moved1 & moved2] = "delayed"
    cls[imp & moved1 & moved2 & (np.sign(p1) == np.sign(p2))] = "sustained_two_phase"
    cls[imp & moved1 & moved2 & (np.sign(p1) != np.sign(p2))] = "reversing"
    out = table.copy()
    out["response_class"] = cls
    out["direction"] = np.where(cls == "unchanged", "", np.where(np.where(moved1, p1, p2) > 0, "up", "down"))
    out["onset_h"] = np.where(cls == "unchanged", np.nan, np.where(cls == "delayed", table["t2"].to_numpy(), 0.0))
    return out


def cascade_check(tables: dict, prior: dict) -> pd.DataFrame:
    """Do the fitted classes follow the tiers of a signalling prior? One row per tier and context."""
    rows = []
    for (context, compartment, family), table in tables.items():
        if family != prior.get("family") or compartment != prior.get("compartment"):
            continue
        t = table.set_index("gene")
        for tier in prior.get("tiers") or []:
            sub = t.reindex(tier["genes"]).dropna(subset=["shape"])
            if sub.empty:
                rows.append({"context": context, "compartment": compartment, "tier": tier["name"], "n_listed": len(tier["genes"]), "n_fitted": 0})
                continue
            want = tier.get("direction", "up")
            responding = sub[sub["response_class"] != "unchanged"]
            rows.append({"context": context, "compartment": compartment, "tier": tier["name"],
                         "expected_onset_h": tier.get("expected_onset_h"), "expected_direction": want,
                         "n_listed": len(tier["genes"]), "n_fitted": int(len(sub)), "n_responding": int(len(responding)),
                         "share_expected_direction": float((responding["direction"] == want).mean()) if len(responding) else np.nan,
                         "median_onset_h": float(responding["onset_h"].median()) if len(responding) else np.nan,
                         "median_half_life_h": float(responding["half_life_h"].median()) if len(responding) else np.nan,
                         "classes": "; ".join(f"{k} {v}" for k, v in responding["response_class"].value_counts().items()),
                         "not_fitted": ", ".join(g for g in tier["genes"] if g not in sub.index),
                         "unchanged": ", ".join(sub.index[sub["response_class"] == "unchanged"])})
    return pd.DataFrame(rows)


def baselines(means: dict, T: float) -> dict:
    """Statistics-only predictions of the mean log profile at hour T from the other time points.
    means: hour -> mean log2(CPM + 1) vector."""
    ts = np.array(sorted(means))
    before, after = ts[ts < T], ts[ts > T]
    out = {}
    nearest = ts[np.argmin(np.abs(ts - T) + 1e-9 * (ts > T))]          # a tie goes to the earlier point
    out["nearest"] = means[float(nearest)]
    if len(before):
        out["carry_forward"] = means[float(before.max())]
    if len(before) and len(after):
        a, b = float(before.max()), float(after.min())
        w = (T - a) / (b - a)
        out["linear"] = (1.0 - w) * means[a] + w * means[b]
    return out


def _errors(pred: np.ndarray, truth: np.ndarray, control: np.ndarray, de: np.ndarray, tested: np.ndarray) -> dict:
    lp, lr = pred - control, truth - control
    out = {"n_de": int(de.sum()), "rmse_all": float(np.sqrt(np.mean((pred[tested] - truth[tested]) ** 2)))}
    if de.sum() >= 10:
        out["rmse_de"] = float(np.sqrt(np.mean((pred[de] - truth[de]) ** 2)))
        out["lfc_nmae"] = float(np.abs(lp[de] - lr[de]).sum() / np.abs(lr[de]).sum())
        out["sign_accuracy"] = float((np.sign(lp[de]) == np.sign(lr[de])).mean())
        out["lfc_r"] = float(np.corrcoef(lp[de], lr[de])[0, 1]) if np.std(lp[de]) > 0 else np.nan
    return out


def _time_courses(cfg, corpus) -> list[dict]:
    """(context, compartment) -> hour -> animals x genes log2(CPM + 1), from the corpus."""
    t3 = cfg["benchmark"]["t3"]
    spec = cfg["benchmark"].get("kinetic") or {}
    min_cells = int(spec.get("min_cells_per_animal", 20))
    key = t3.get("compartment_key", "major_type")
    obs = corpus.obs
    out = []
    for context in t3["contexts"]:
        if context.get("enabled") is False or context.get("held_out"):
            continue
        sub = obs[obs["dataset"].astype(str) == context["dataset"]]
        if sub.empty or "condition_time_h" not in sub:
            continue
        conds = [context["control"]] + list(context["perturbed"])
        sub = sub[sub["condition"].astype(str).isin([str(c) for c in conds])]
        hours = {}
        for cond in conds:
            rows = sub[sub["condition"].astype(str) == str(cond)]
            t = pd.to_numeric(rows["condition_time_h"], errors="coerce").dropna()
            hours[str(cond)] = 0.0 if str(cond) == str(context["control"]) and t.empty else (float(t.iloc[0]) if len(t) else np.nan)
        if sum(np.isfinite(list(hours.values()))) < 3:
            continue
        for compartment in t3["compartments"]:
            data = {}
            for cond, hour in hours.items():
                if not np.isfinite(hour):
                    continue
                idx = np.where((obs["dataset"].astype(str) == context["dataset"]).to_numpy()
                               & (obs["condition"].astype(str) == cond).to_numpy()
                               & (obs[key].astype(str) == compartment).to_numpy())[0]
                if not len(idx):
                    continue
                animals = obs["animal"].astype(str).to_numpy()[idx]
                names, counts = np.unique(animals, return_counts=True)
                ok = np.isin(animals, names[counts >= min_cells])
                if ok.sum() == 0 or len(set(animals[ok])) < 2:
                    continue
                Y, _ = animal_pseudobulks(corpus.X[idx[ok]], animals[ok])
                data[hour] = Y
            if len(data) >= 3:
                out.append({"context": context["name"], "dataset": context["dataset"], "family": context["family"],
                            "compartment": compartment, "data": data})
    return out


def _stack(data: dict, hours: list[float]):
    Y = np.vstack([data[h] for h in hours])
    times = np.concatenate([np.full(data[h].shape[0], h) for h in hours])
    return (2.0 ** Y - 1.0).T, times                                      # genes x observations, CPM


def run(cfg) -> pd.DataFrame:
    write_provenance(cfg, "kinetic")
    import anndata as ad

    from ..io import corpus_path

    spec = cfg["benchmark"].get("kinetic") or {}
    de_cfg = cfg["benchmark"]["t3"]["de"]
    min_cpm, min_lfc, fdr = float(de_cfg.get("min_cpm_control", 5.0)), float(de_cfg.get("min_abs_lfc", 0.585)), float(de_cfg.get("fdr", 0.05))
    out_dir = tables_dir(cfg, "kinetic")
    corpus = ad.read_h5ad(corpus_path(cfg))
    genes = np.asarray(corpus.var_names.astype(str))
    half_life = None
    if spec.get("half_lives_file"):
        from ..config import resolve_path
        table = pd.read_csv(resolve_path(cfg, spec["half_lives_file"])).set_index("gene")["half_life_h"]
        half_life = table.reindex(genes).to_numpy(dtype=float)
        print(f"  measured half-lives for {int(np.isfinite(half_life).sum()):,} genes from {spec['half_lives_file']}")
    courses = _time_courses(cfg, corpus)
    rows, fits, param_tables, class_rows = [], {}, {}, []
    for c in courses:
        hours = sorted(c["data"])
        means = {h: c["data"][h].mean(axis=0) for h in hours}
        expressed = np.vstack([2.0 ** means[h] - 1.0 for h in hours]).max(axis=0) > min_cpm
        Yall, tall = _stack(c["data"], hours)
        hl = None if half_life is None else half_life[expressed]
        full = fit(Yall[expressed], tall, spec, hl)
        fits[(c["context"], c["compartment"])] = {"params": full, "expressed": expressed, "hours": hours, "means": means,
                                                  "dataset": c["dataset"], "family": c["family"], "data": c["data"]}
        table = pd.DataFrame({"gene": genes[expressed], **{k: full[k] for k in ("shape", "half_life_h", "t2", "x0", "a1", "a2", "sse")}})
        table["log2fc_phase1"] = np.log2(table["a1"] + 1.0) - np.log2(table["x0"] + 1.0)
        table["log2fc_phase2"] = np.log2(table["a2"] + 1.0) - np.log2(table["x0"] + 1.0)
        table = response_class(table, min_lfc)
        table.to_csv(out_dir / f"parameters__{slug(c['context'])}__{slug(c['compartment'])}.csv", index=False)
        param_tables[(c["context"], c["compartment"], c["family"])] = table
        classes = table["response_class"].value_counts().to_dict()
        class_rows.append({"context": c["context"], "compartment": c["compartment"], "hours": ";".join(f"{h:g}" for h in hours),
                           "n_genes": int(expressed.sum()), **classes,
                           "median_half_life_h_responding": float(table.loc[table["response_class"] != "unchanged", "half_life_h"].median())})
        print(f"  {c['context']} | {c['compartment']}: hours {hours}; {int(expressed.sum()):,} genes; "
              + ", ".join(f"{v:,} {k}" for k, v in classes.items()))
        if len(hours) < 4:
            continue                                   # holding one out would leave fewer than three to fit
        for T in hours[1:-1]:
            train = [h for h in hours if h != T]
            Ytr, ttr = _stack(c["data"], train)
            params = fit(Ytr[expressed], ttr, spec, hl)
            truth, control = means[T][expressed], means[hours[0]][expressed]
            test = moderated_t(c["data"][T], c["data"][hours[0]], expressed)
            padj = np.ones(len(genes))
            padj[expressed] = bh(test["p"][expressed])
            de = ((padj < fdr) & (np.abs(test["diff"]) >= min_lfc))[expressed]
            tested = np.ones(int(expressed.sum()), dtype=bool)
            preds = {"kinetic": np.log2(predict(params, T) + 1.0)}
            preds.update({k: v[expressed] for k, v in baselines({h: means[h] for h in train}, T).items()})
            base = {"context": c["context"], "compartment": c["compartment"], "held_out_h": T, "train_h": ";".join(f"{h:g}" for h in train),
                    "n_animals": int(c["data"][T].shape[0]), "n_genes": int(expressed.sum())}
            for method, pred in preds.items():
                rows.append({**base, "method": method, **_errors(pred, truth, control, de, tested)})
            # what one more animal would say: each animal of the held-out time point against the mean of the others
            Yt = c["data"][T][:, expressed]
            if Yt.shape[0] >= 3:
                loo = [_errors(np.delete(Yt, i, axis=0).mean(axis=0), Yt[i], control, de, tested) for i in range(Yt.shape[0])]
                rows.append({**base, "method": "replicate_animal", **pd.DataFrame(loo).mean().to_dict()})
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "holdout.csv", index=False)
    if len(frame):
        metrics = [m for m in ("rmse_de", "lfc_nmae", "sign_accuracy", "lfc_r", "rmse_all") if m in frame]
        summary = frame.groupby("method")[metrics].mean().reset_index()
        summary["n_tests"] = frame.groupby("method").size().reindex(summary["method"]).to_numpy()
        if {"kinetic", "linear"} <= set(frame["method"]) and "lfc_nmae" in frame:
            wide = frame.pivot_table(index=["context", "compartment", "held_out_h"], columns="method", values="lfc_nmae").dropna(subset=["kinetic", "linear"])
            summary["kinetic_beats_linear"] = f"{int((wide['kinetic'] < wide['linear']).sum())} of {len(wide)}"
        summary.to_csv(out_dir / "holdout_summary.csv", index=False)
        print(summary.round(3).to_string(index=False))
    else:
        print("  no time course with four or more time points: nothing to hold out")
    pd.DataFrame(class_rows).to_csv(out_dir / "response_classes.csv", index=False)
    for path in spec.get("priors") or []:
        import yaml
        from ..config import resolve_path
        prior = yaml.safe_load(open(resolve_path(cfg, path), encoding="utf-8"))
        check = cascade_check(param_tables, prior)
        check.to_csv(out_dir / "cascade_order.csv", index=False)
        if len(check):
            print(check[[c for c in ("context", "tier", "n_fitted", "n_responding", "share_expected_direction", "median_onset_h",
                                     "median_half_life_h", "classes") if c in check]].to_string(index=False))
    cross = _cross_context(fits, genes, min_lfc, fdr)
    cross.to_csv(out_dir / "cross_context.csv", index=False)
    if len(cross):
        print(cross.groupby("method")[[m for m in ("lfc_nmae", "sign_accuracy", "lfc_r") if m in cross]].mean().round(3).to_string())
    print(f"  -> {out_dir}")
    return frame


def _cross_context(fits: dict, genes: np.ndarray, min_lfc: float, fdr: float) -> pd.DataFrame:
    """A time course fitted in one dataset, read off at the hours another dataset measured.
    The alternative is what retrieval does: take the source's nearest measured hour."""
    rows = []
    for (src_ctx, comp), src in fits.items():
        if len(src["hours"]) < 4:
            continue
        for (tgt_ctx, comp2), tgt in fits.items():
            if comp2 != comp or tgt["dataset"] == src["dataset"] or tgt["family"] != src["family"]:
                continue
            both = src["expressed"] & tgt["expressed"]
            in_src = both[src["expressed"]]
            s0 = src["means"][src["hours"][0]]
            t0 = tgt["means"][tgt["hours"][0]]
            for T in tgt["hours"][1:]:
                test = moderated_t(tgt["data"][T], tgt["data"][tgt["hours"][0]], both)
                padj = np.ones(len(genes))
                padj[both] = bh(test["p"][both])
                de = ((padj < fdr) & (np.abs(test["diff"]) >= min_lfc))[both]
                real = (tgt["means"][T] - t0)[both]
                kin = np.log2(predict(src["params"], T) + 1.0)[in_src] - s0[both]
                near = float(min(src["hours"][1:], key=lambda h: (abs(h - T), h)))
                preds = {"kinetic": kin, "nearest_hour": (src["means"][near] - s0)[both]}
                measured = T in src["hours"]
                for method, lp in preds.items():
                    zero = np.zeros_like(real)
                    rows.append({"source": src_ctx, "target": tgt_ctx, "compartment": comp, "target_h": T,
                                 "source_nearest_h": near, "hour_measured_in_source": bool(measured), "method": method,
                                 **_errors(lp, real, zero, de, np.ones(len(real), dtype=bool))})
    return pd.DataFrame(rows)
