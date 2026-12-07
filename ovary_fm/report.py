"""``ovary-fm report``: the first-results page, built from every table that exists."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import git_revision, results_dir, tables_dir, write_provenance


def md_table(frame: pd.DataFrame, max_rows: int = 60, floatfmt: str = "{:.3f}") -> str:
    if frame is None or frame.empty:
        return "_(empty)_\n"
    frame = frame.head(max_rows).copy()
    for col in frame.columns:
        if frame[col].dtype.kind == "f":
            frame[col] = frame[col].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = [str(c) for c in frame.columns]

    def cell(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("nan", "None"):
            return ""
        return str(v).replace("|", "\\|")      # bundle ids carry '|'; a bare pipe breaks the table

    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


def _read(path):
    return pd.read_csv(path) if path.exists() else None


def run(cfg):
    write_provenance(cfg, "report")
    tables = tables_dir(cfg)
    out = results_dir(cfg, "report") / "first_results.md"
    parts = [f"# First results\n\n{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
             f"git {git_revision() or '?'} · results root `{cfg['paths']['results']}`\n"]

    qc = _read(tables / "qc" / "qc_summary.csv")
    if qc is not None:
        parts.append("## QC per dataset\n\n" + md_table(qc[[c for c in ("dataset", "species", "suspension_type", "cells_in",
                                                                     "cells_out", "n_animals", "conditions", "n_author_labels",
                                                                     "median_counts", "median_genes") if c in qc]]))
    manifest = _read(tables / "harmonise" / "manifest.csv")
    if manifest is not None:
        parts.append("## The corpus\n\n" + md_table(manifest))
    review = _read(tables / "harmonise" / "crosswalk_review.csv")
    if review is not None:
        unmapped = review[review["crosswalk_status"] == "unmapped"]
        parts.append(f"## Crosswalk\n\n{len(review)} author labels across the datasets; "
                     f"{len(unmapped)} unmapped (kept as text, out of the scoring).\n\n" + md_table(unmapped))
    ceilings = _read(tables / "bench" / "ceilings.csv")
    if ceilings is not None:
        show = [c for c in ("bundle_id", "scorable", "reason", "scored", "score_reason", "n_control", "n_pert",
                            "n_animals_control", "n_animals_pert", "replicate_level", "n_de_real", "n_de_real_kept",
                            "gate_nmae", "n_b1_sources") if c in ceilings]
        n_built = int(ceilings["scorable"].sum()) if "scorable" in ceilings else len(ceilings)
        n_scored = int(ceilings["scored"].sum()) if "scored" in ceilings else n_built
        parts.append(f"## T3 bundles and ceilings\n\n{len(ceilings)} bundles listed, {n_built} built (enough cells), "
                     f"{n_scored} scored (enough real DE genes after exclusions to carry a signal).\n\n"
                     + md_table(ceilings[show], max_rows=200))
        from .bench.metrics import MEMBERS
        members = [f"r_{m}" for m in MEMBERS if f"r_{m}" in ceilings]
        if members:
            rc = ceilings[ceilings["scored"] == True] if "scored" in ceilings else ceilings
            cols = ["bundle_id"]
            for m in members:
                stem = m[2:]
                cols += [c for c in (f"b0_{stem}", f"b1_{stem}", m) if c in rc]
            parts.append("### Baselines and replicate per member (raw u), scored bundles\n\n" + md_table(rc[cols], max_rows=200))
    cons = tables / "consensus" / "summary.csv"
    if cons.exists():
        cs = pd.read_csv(cons)
        if len(cs):
            show = cs[[c for c in ("group", "compartment", "n_datasets", "n_contexts", "min_pairwise_r",
                                   "n_reproducible_up", "n_reproducible_down", "top_up", "top_down") if c in cs]]
            parts.append("## What each compartment does, pooled over the animals of every dataset\n\n"
                         "A gene is listed when the pooled animal-level estimate passes the FDR, changes by at least "
                         "1.5-fold, moves the same way in every context that tested it, and at least two datasets tested "
                         "it. Full tables, with each context's own estimate, are in `tables/consensus/`.\n\n"
                         + md_table(show, max_rows=200))
    scores = sorted((tables / "bench").glob("scores_*_summary.csv")) if (tables / "bench").exists() else []
    if scores:
        frames = [pd.read_csv(p) for p in scores]
        allscores = pd.concat(frames, ignore_index=True)
        wide = allscores.pivot_table(index="context", columns="model", values="context_score")
        parts.append("## T3 scores (0 = the control copied, 1 = the cross-animal replicate; the b1 row is the bar)\n\n"
                     + md_table(wide.reset_index()))
        if "spec_slope" in allscores and allscores["spec_slope"].notna().any():
            spec = allscores.pivot_table(index="context", columns="model", values="spec_slope")
            if "r_spec_slope" in allscores:
                spec["replicate"] = allscores.groupby("context")["r_spec_slope"].mean()
            parts.append("### The context-specific part of the response (slope; 0 = only what other datasets show, "
                         "about 1 = a replicate)\n\n" + md_table(spec.reset_index()))
    t1s = sorted((tables / "bench").glob("t1_*.csv")) if (tables / "bench").exists() else []
    t1s = [p for p in t1s if not p.name.endswith("_per_type.csv")]
    if t1s:
        frames = [pd.read_csv(p) for p in t1s]
        allt1 = pd.concat(frames, ignore_index=True)
        wide = allt1.pivot_table(index="held_out", columns="model", values=["macro_f1", "rare_f1"])
        wide.columns = [f"{a}:{b}" for a, b in wide.columns]
        parts.append("## T1 label transfer (leave one atlas out)\n\n" + md_table(wide.reset_index()))
    fmc = tables / "bench" / "fm_compare.csv"
    if fmc.exists():
        parts.append(f"## Embeddings compared\n\nSee `{fmc}`.\n")
    parts.append("## How to read this\n\n"
                 "* A T3 score of 0 is the control copied (no effect); 1 is the cross-animal split-half replicate. The b1 row "
                 "(the same condition family transferred from other datasets) is the bar a model must clear where it exists. "
                 "Values above 1 and below 0 are reported, not clipped.\n"
                 "* `replicate_level = cells` means a group had a single animal, so r is a technical, not biological, ceiling.\n"
                 "* `gate_nmae = False` means fewer than the required real DE genes after exclusions; the fold-change member "
                 "is absent for that bundle.\n"
                 "* `scored = False` means the compartment did not respond enough (too few real DE genes after exclusions) to "
                 "tell models apart; its ceilings are listed, its members are not aggregated, and it is out of the PDS pool.\n"
                 "* `pds_cosine` is blank when its pool (the scored bundles of the compartment) is smaller than `pds.min_pool`.\n"
                 "* A context's score is computed the Challenge's way: each member is averaged over the context's bundles "
                 "(the expression error as a ratio of sums), then rescaled. The expression error is corrected for sampling "
                 "noise, so the control copy scores about 1 on it and a replicate near 0 before rescaling.\n"
                 "* The context-specific slope is a diagnostic, not part of the score. It exists only where another dataset "
                 "carries the same condition. b1 is 0 on it by construction; a model that beats b1 should be above 0.\n"
                 "* A DE gene is one the ANIMALS agree on: per-animal pseudobulk, moderated t-test, BH 0.05, at least "
                 "1.5-fold. A prediction calls a gene by the cell-level test plus the same fold-change floor.\n"
                 "* The stub model is plumbing. Its score means the pipeline runs, nothing more.\n")
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"  -> {out}")
    return out
