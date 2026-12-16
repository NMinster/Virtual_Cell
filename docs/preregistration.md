# Preregistration: the ovary model, its benchmark and its kill rules

Nov 4, 2026 · **DRAFT, not yet frozen.** This file is frozen by one commit
before any model arm is trained (phase 3 of
[`project_plan.md`](project_plan.md)); the freezing commit's hash goes
here: `frozen_at: <hash>`. After that, every change is a row in the
deviations log (section 10) with a reason, and the tables are reported
under both the frozen and the changed rule.

The machine-readable copy of sections 3-6 is
[`config/benchmark.yaml`](../config/benchmark.yaml); where the two
disagree, this file wins and the yaml is fixed.

## 1. Hypotheses

| # | Hypothesis | Predicted direction | What falsifies it |
| --- | --- | --- | --- |
| H1 | A mouse-native model pretrained on the ovary corpus carries ovary cell identity across datasets better than scANVI trained on the same corpus | higher macro-F1 and rare-type F1 on leave-one-atlas-out transfer | KR1 margins not met on ≥ 2 of 3 held-out mouse atlases |
| H2 | Given a compartment's control cells only, the model predicts the perturbed state of a held-out context better than retrieval-and-transfer of the same condition family from other datasets | higher `vcc2026`-style context score against b1 | KR2 margins not met on ≥ 2 held-out contexts |
| H3 | At ovary scale (0.2-2 M cells) model performance saturates early | a flat data-size curve past 200 K cells | a gain ≥ 0.01 per primary metric between 200 K and 1 M cells |
| H4 | Adding human ovary data to pretraining does not help mouse tasks at matched compute | mouse-only ≥ mouse + human | mouse + human beats mouse-only by ≥ 0.02 |
| H5 | A spatial head over the transcript model does not beat cell2location/RCTD + BANKSY on Visium HD | no gain on the segmented-cell arbiter or on the McKey domains | a gain ≥ 0.05 |
| H6 | A transition model conditioned on elapsed time (Δt) and trained with a multi-step consistency loss predicts a held-out **intermediate** time point of a time-course family better than nearest-time-point retrieval (b1) | higher context score on the interpolation contexts | KR6 margins not met on ≥ 2 interpolation contexts |
| H7 | A kinetic model of each gene (production minus first-order decay, production allowed to change at most twice) predicts a held-out **interior** time point of a time course better than any statistics-only interpolation of the same animals | lower fold-change error than the straight line between the neighbouring time points, and than the nearest time point | KR7 margins not met |

H1 is expected to fail (the September 2026 memo and the 2026 benchmarks say
so); it is kept because its failure is the result that licenses dropping
the "ovary embedding" claim. H2 is the hypothesis the project exists for.
H6 (added 2026-11-19) is what separates a one-step conditional simulator
from a world model that can be rolled forward in time; its interpolation
contexts are the time-course families with ≥ 3 time points (ovulation:
hCG 0/3/4/6/9/12 h across datasets; chemotherapy: sham/3 d/21 d; VCD:
vehicle/30 d/90 d), with the middle point(s) held out and b1 defined as the
nearest measured time point's delta.

H7 (added 2026-12-16) is the mechanistic counterpart of H6 and the first
place where biology constrains the statistics instead of only being
scored by them. A transcript cannot jump: after a stimulus it relaxes
towards a new level at a rate set by its half-life. H7 says that this
one constraint, with no learning across genes or datasets, already
interpolates a time course better than a straight line does. It is
tested where it is most likely to hold (few time points, strong
response) and it is allowed to fail: on simulated kinetics the straight
line is already hard to beat at late interior time points, and the
advantage is at the early ones, where the response is most curved. If H7
holds, the kinetic form becomes the transition operator that H6's
learned model is regularised towards; if it fails, H6 proceeds without
it and the failure is reported.

## 2. Data

- **Corpus**: the datasets of `config/corpus.yaml` with `enabled: true`
  and `held_out: false`, re-processed from raw counts through `ovary-fm
  qc` with the parameters in `config/params.yaml` as committed at the
  freeze. Cancer and cell-line samples are excluded from the core corpus.
  Spatial bins never enter core pretraining.
- **Held-out datasets** (never in any training run, including scVI and
  the gene-space baseline when they are the test set): every dataset in
  turn for T1 (leave-one-atlas-out); every context listed in section 4
  for T3; the own oophorectomy data always (`held_out: true`).
- **Hyperparameter selection** uses a validation split inside the
  training datasets only (one dataset held out of the training pool,
  rotated), never a benchmark held-out set.
- **Unmapped labels** (crosswalk status `unmapped`) stay in the corpus for
  pretraining and are excluded from T1 scoring on both sides.
- **Gene space**: the union of symbols over the pooled datasets; a gene a
  dataset did not measure is zero there and is flagged in `var`.

## 3. T1: label transfer

- Level: the eight major types (`Oocytes, Granulosa, Luteal, Theca,
  Stromal, Endothelial, Epithelial, Immune`); the fine level is reported
  descriptively once the crosswalk covers ≥ 50 % of cells at that level.
- Split: leave one labelled atlas out; the held-out own data is scored as
  a test set only.
- Classifier for an embedding: kNN (k = 15) inside the embedding. Gene-space
  baseline: logistic regression (C = 0.1, class-balanced) on the 2,000
  most variable genes of the training set, log-normalised and scaled.
  Primary baseline: scANVI (arm C). Secondary: CellTypist, scPoli.
- Metrics: macro-F1 over the test types with ≥ 20 cells; rare-type F1 =
  mean F1 over `Oocytes, Luteal, Theca, Epithelial` where present;
  accuracy reported, not used in a rule.

## 4. T3: condition effect in a held-out context

**Unit.** A bundle is one (context, perturbed condition, compartment).
The model receives the context's control cells of that compartment and
must emit integer-count cells for the perturbed condition.

**Contexts** (frozen list; one row per entry of `config/benchmark.yaml`
`t3.contexts`; a context whose dataset is not in the corpus at the
freeze is dropped, not replaced):

| Context | Dataset | Family | Control | Perturbed |
| --- | --- | --- | --- | --- |
| isola_ageing | isola2024 | ageing | age_3mo | age_9mo |
| wang_suh_ageing | wang_suh_estropause (GSE267729) | ageing | young | peri_regular, peri_irregular, post_estropausal |
| gaylord_ageing | gaylord2025_mouse (GSE290742) | ageing | young | aged |
| huang_ovulation | huang2025 (GSE294534) | ovulation | hcg_0h | hcg_4h, hcg_12h |
| schuh_ovulation_invivo | schuh2024_ovulation (GSE255274) | ovulation | invivo_hcg_0h | invivo 3, 6, 9, 12 h |
| schuh_ovulation_invitro | schuh2024_ovulation (GSE255274) | ovulation | invitro_hcg_0h | invitro 3, 6, 9, 12 h |
| morris_cycle | morris2022 (OSF 924fz, inDrop) | cycle | diestrus | proestrus, estrus, metestrus, pp10_lactating, pp10_nonlactating |
| mouse_comp_surgery (own, held out) | mouse_comp_30d | surgery | sham | ooph_30d |

Contexts added before the freeze (section 10 lists them) follow the same
template; the planned additions are the VCD subset, the Galligos 2026
cohort and the knockout datasets. Datasets deposited without annotations
(Wang/Suh, Schuh) carry major types transferred from the labelled
datasets; the transfer is the T1 logistic regression at confidence
≥ 0.5, and those datasets are never T1 train or test sets.

**Compartments**: the eight major types. A bundle is built only when
both groups have ≥ 50 cells (`min_cells_hard`); the target is Arc's 400.
Each group is capped at 1,000 cells (`max_cells_per_group`), drawn in
proportion to each animal's share with a fixed seed, so the DE test has
the same power in every bundle: on the first real run, groups of
130,000 cells made every gene significant and put the replicate's
fold-change error above 1. Arc fixes 400 cells per perturbation for the
same reason. The uncapped sizes stay in the ceilings table.
A built bundle is **scored** only when ≥ 5 real DE genes remain after
the exclusions (`min_de_genes_to_score`): a compartment that does not
respond cannot tell models apart, and the empty-set conventions (Jaccard
of two empty sets = 1, a zero delta's PDS = 0.5) would otherwise make the
control copy look perfect there. Bundles below either gate are listed
in the ceilings table with their reason; only scored bundles enter the
context score and the PDS pools, and PDS itself is reported only when
its pool holds ≥ 5 scored bundles (`pds.min_pool`).

**Members** (six; the `lite` implementation in
`ovary_fm/bench/metrics.py` follows Dobin et al. 2026, "Model evaluation
metrics of Virtual Cell Challenge 2026", bioRxiv
10.64898/2026.11.17.767214, section by section, and is replaced by
`cell-eval2` wherever the two can be run side by side):

| Member | Definition (preprint section) | Direction |
| --- | --- | --- |
| `pds_cosine` | 4.1: cosine distance between the predicted effect and every real effect of the compartment's pool (group-summed counts → 5 × 10⁴ → log1p, measured control subtracted); 1 − mid-rank/(n − 1); a zero-norm vector is at distance 1, so a prediction of no effect scores 0.5 | higher better |
| `expr_mse` | 4.2: the squared distance between the predicted and real log profiles, corrected for sampling noise with the delete-one jackknife, over the corrected squared distance between the real profile and the control: N = ‖x̂ − x‖² − min(Ĉ, C) − C, D = ‖x − x_ctrl‖² − C − C_ctrl, both per gene. A context's value is ΣN / ΣD over its bundles. The control copy scores about 1 and a replicate near 0 | lower better |
| `de_direction_fidelity` | 5.3, corrected for chance: (right − wrong) / max(n_pred, n_real); every gene the prediction calls is judged by the sign of its measured fold change, whether or not the real data call it. Calling everything with random directions scores 0 (0.5 in the Challenge, where the mean baseline cancels it; the control copy would not) | higher better |
| `de_direction_reach` | 5.4: the real DE genes ordered by the prediction's adjusted p-value, then p-value, then \|log2FC\|; the deepest prefix with ≥ 90 % correct directions, over n_real | higher better |
| `de_sig_jaccard` | 5.2: Jaccard of the significant sets; empty union = 1 | higher better |
| `de_lfc_nmae` | 5.1: Σ\|lfc_pred − lfc_real\| / Σ\|lfc_real\| over the real DE genes; only when ≥ 10 of them remain after exclusions | lower better |

**What counts as a differentially expressed gene.** The animal is the
unit of evidence. For the real data, the counts of each animal are summed
into one pseudobulk (log2 CPM + 1) and the two groups of animals are
compared gene by gene with a moderated t-test: the pooled variance of a
gene is shrunk towards the trend of variance on abundance, with an F
prior fitted by moments (the limma-trend recipe). A gene is DE when it
passes Benjamini-Hochberg at 0.05 within the bundle AND its fold change
is at least 1.5 (|log2 FC| ≥ 0.585). A bundle needs at least two animals
in each group; otherwise it is listed and not scored. Genes are tested
only when their mean in the real control cells exceeds 5 CPM, and the
log2 fold change is the ratio of the two groups' mean CPM over cells
(ε = 10⁻⁹).

A prediction has no animals. It calls a gene when the two-sided Wilcoxon
rank-sum over its cells against the real control cells passes
Benjamini-Hochberg at 0.05 and the predicted fold change is at least
1.5. The cell-level test is the right one for a prediction's sampling
noise; the floor keeps a thousand cells from making every small shift a
call. The two halves of a replicate are called the same way.

This is the largest departure from the Challenge, which tests cells
against cells on both sides. It can, because all its cells share one
pooled library. Here each condition is a set of animals, each its own
library, and on the first full run (2026-12-06, six datasets, 86
bundles) the cell-level test called 2,000 to 10,000 of about 10,000
tested genes in every bundle; in four of six contexts a second set of
animals reproduced those fold changes worse than predicting no change;
and a noise model outscored the transfer baseline by calling everything.
The project's aim is ovarian biology (what a granulosa cell, and
eventually the ovary, does under a condition); the Challenge's
conventions are kept where they are sound for these data and dropped
where they are not.

**Rescaling** (preprint 3.2). A member's value for a context is its mean
over the context's scored bundles (ΣN / ΣD for the expression error);
that value is rescaled, s = (u − b0) / (r − b0), with b0 and r averaged
over the same bundles. The expression member is clamped to [0, 1], the
NMAE member floored at −6, nothing else is clipped. Context score = mean
of its member scores; overall = mean over contexts. A member on which
the context's replicate is no better than b0 is left out of that
context's score and named in the summary: the scale means nothing there.
The per-bundle rescaled values are kept in `scores_<name>.csv` as a
diagnostic and decide nothing. The scale is anchored on b0, not on the
transfer baseline, because wherever the transfer already sits near the
ceiling the denominator r − b1 collapses and the scores explode (seen on
the first synthetic run).

**Where this departs from the Challenge, knowingly.**

- *The zero.* Arc's zero is the mean baseline: the mean response over
  the 4,500 to 6,000 knockdowns screened in a line. An ovarian context
  has one to five conditions, so no such mean exists, and the zero here
  is b0, the control cells copied. On the fold-change error the two
  agree (no change scores exactly 1; Arc's mean baseline 0.99-1.12) and
  on the expression error nearly so. On direction fidelity they do not:
  Arc's mean baseline sits at chance, about 0.5, and b0 at 0, so
  fidelity scores here read higher than on Arc's scale and are not
  comparable with the Challenge leaderboard. The Challenge's best
  entries reached 0.19 on fidelity and 0.07 on the Jaccard member; low
  values on those two are the expected state of the field, not a defect.
- *The factor ρ* of preprint 4.2, which caps the noise credit of a
  submission by the variation of its profiles across the perturbations
  of a line, is not applied (ρ = 1). It needs many perturbations per
  context and guards against adversarial submissions; the min(Ĉ, C) cap
  is applied.
- *Cells and depth.* The Challenge fixes 400 cells per perturbation and
  thins every line to a common median depth. Here groups are capped at
  1,000 cells and depth is left as sequenced, so r differs between
  contexts for technical as well as biological reasons. r is therefore
  read per context and never compared across contexts.

**Baselines.** b0 = the control cells copied: 0 on every member by
construction. b1 = retrieval and transfer: the per-gene log2 fold change
of the same condition family in other datasets (the nearest time point
when both carry one), pooled gene by gene with weight
sim_s⁸ / (se_sg² + τ²), where sim_s is the correlation between the
source's control profile and this context's, se_sg the standard error of
the source's estimate (delta method on the two means) and τ² the
between-source variance (DerSimonian-Laird per gene, summarised by its
median). A gene is carried when the pooled estimate passes
Benjamini-Hochberg at 0.05 and at least one source called it significant
itself; every other gene keeps a fold change of 1. The carried fold
changes are applied to this context's control cells and
Poisson-resampled. With one source the pooled estimate is that source's.
This is the shape of all three winning entries of the 2026 Challenge
(weighted transfer of measured responses, adapted with the control cells
only), reduced to what one to three sources can support. b1 is scored
exactly like a model and its row is the bar: where b1 exists a model
must exceed b1's score, where it does not a model must exceed 0.

**The context-specific part** (a diagnostic, reported for every model
and every bundle with a b1, deciding nothing). Over the genes that
respond in the real data, with m the pooled response of the other
datasets, y the measured and p the predicted log2 fold change, the slope
of (p − m) on (y − m) through the origin. It is 0 for b1 by
construction and about 1 for a replicate (reported as `r_spec_slope`).
The 2026 Challenge's own analysis found 0.02 to 0.13 for its ten best
entries against 1.02 for a replicate: current models return what a
cross-context average would. An ovary model that only matches b1 has
learned nothing about the ovary that the other datasets did not already
say; this number is where that would show.

**Replicate.** The real perturbed cells are split into two halves five
times (seeds 0-4); the halves follow animals whenever a group has ≥ 2
animals, otherwise cells, and the ceilings table says which. Half A is
scored as a submission against half B with each half's own control cells;
r is the mean over seeds and its spread is reported. A half holds one or
two animals and cannot be tested by animal, so for every DE member the
DE set is the full data's; the halves supply the calls and the fold
changes (the preprint does this for the fold-change error; here it
holds for all four). The jackknife
correction makes the expression error of a replicate independent of
depth, so no depth correction is applied. Where the halves follow
animals, r carries the between-animal variation, which the jackknife
(a within-group, between-cell estimate) does not remove: that is the
intended biological ceiling.

**Excluded genes** (removed from every member; frozen lists):

- global: `Xist, Tsix`;
- ovulation: `Egr1, Fos, Fosb, Jun, Junb, Nr4a1, Nr4a2, Nr4a3, Ier2, Ier3,
  Atf3, Btg2, Ptgs2, Areg, Ereg, Pgr` (the LH/hCG immediate-early
  transcription factors and the four hallmark LH targets: the genes a
  model told "4 h after hCG" could write down from a textbook);
- genotype contexts: the knocked-out gene and its immediate pathway
  neighbours, listed per context when the context is added;
- cycle, ageing, chemical menopause, drug, surgery: no family-specific
  exclusions.

A list is extended only before the family's first scoring and the
extension is logged.

## 5. Models and arms

| Arm | What | Compute cap |
| --- | --- | --- |
| A | scPRINT-2 medium, continued pretraining (a few epochs) on the corpus | 500 A100-hours per run |
| B | ≤ 30 M parameters from scratch, scPRINT-2 small or Tahoe-x1 70 M configuration | 300 A100-hours per run |
| C | scVI then scANVI on the corpus (the primary baseline), plus a masked-autoencoder MLP | 20 A100-hours |
| Z | zero-shot scPRINT-2, UCE, TranscriptFormer through `ovary-fm fm` | inference |

For T3 the condition head is an in-context set model (revised
2026-11-19; §10): a set encoder over the context's control cells (the
query), a condition prompt that is either a learned token for an in-corpus
family or the set embedding of cells carrying the condition from another
source, an elapsed-time input Δt, a set-attention transition module, and a
negative-binomial count decoder with control-matched dispersion in the
sampling step. Training order within arm B′: token prompts; cell prompts;
Δt with the multi-step consistency loss. The earlier "decoder on a
condition token" is the token-only configuration of the same model. Seeds:
0, 1, 2 for every arm; tables report the mean and the range.

**The kinetic arm (K; H7).** `ovary_fm/models/kinetic.py`. For each gene
of a compartment, in CPM of per-animal pseudobulks:
dx/dt = α(t) − γ·x, with the production rate α changing at t = 0 (the
stimulus) and at most once more at a time t₂. Three nested shapes
(constant; step; impulse) have closed forms that are linear in their
levels for a fixed (γ, t₂), so the fit is a grid over half-lives (0.25
to 24 h) and switch times (1 to 11 h) with one weighted least-squares
solve per grid point (weights 1/(x + 1)², i.e. relative error). The
half-life has a log-normal prior centred on 4 h with weight 0.05 per
observation; a table of measured half-lives, when supplied, replaces the
centre gene by gene. The shape is chosen by BIC. No parameter is shared
between genes and nothing is learned from other datasets: every gain or
loss against the baselines is the constraint's own.

*The test.* For every time course with at least four time points, each
interior time point is held out in turn; the model is fitted to the
animals of the others and its prediction of the held-out mean is
compared, over the genes that are DE at that time point (animal-level
test, 1.5-fold), with three alternatives fitted to the same animals: the
nearest measured time point, the earlier one carried forward, and the
straight line between the two neighbours in log space. The primary
measure is the fold-change error (Σ|predicted − measured| / Σ|measured|
against the 0 h control); direction accuracy, the correlation of fold
changes and the RMSE are reported beside it, with a leave-one-animal-out
error as the measure of what one more animal would say.

*The cross-dataset test.* A time course fitted in one dataset is read
off at the hours another dataset measured and compared with that
dataset's measured response, against retrieval's choice, the source's
nearest measured hour. The first instance is the Schuh in vitro course
(0/3/6/9/12 h) read at 4 h and scored on Huang's 4 h, an hour Schuh
never measured, in another laboratory's whole ovaries.

*Exploratory and confirmatory.* The interior hold-outs on the Schuh in
vitro course were run on the day this arm was written and are
exploratory: they shaped nothing after the fact (the grid, the prior
and the BIC rule were fixed on simulated kinetics first, and are in the
tests), but they were seen. The confirmatory tests are the ones not yet
run on that date: the Schuh-to-Huang cross-dataset test, and the
interior hold-outs of every time course that enters the corpus later
(the in vivo Schuh series if its timeline is resolved, and any course of
four or more time points among the Tier B experiments).

*The signalling prior.* `config/priors/lh_cascade.yaml` lists the LH
cascade in granulosa cells as tiers (immediate-early transcription
factors; EGF-like ligands and the transcription factors of ovulation;
matrix, steroidogenic and vascular effectors; the follicular programme
that is shut down). For now it is only checked: the stage reports, per
tier, how many genes respond, in which direction, and with what fitted
onset. It becomes a constraint (which genes a model may move directly
and which only downstream) only after that check has passed on a
confirmatory time course.

## 6. Decision rules

| Rule | Reads | Passes when | If it fails |
| --- | --- | --- | --- |
| G0 corpus | `tables/harmonise/manifest.csv` | ≥ 0.75 M curated mouse cells with raw counts and condition metadata; crosswalk coverage ≥ 90 % at the major level | publish the inventory; stop |
| G1 benchmark | `tables/bench/ceilings.csv` | ≥ 5 T3 contexts with a computable r and ≥ 2 scorable compartments each | T3 becomes descriptive; T1 carries the benchmark |
| KR1 embedding | `tables/bench/t1_*.csv` | the model beats scANVI on macro-F1 by ≥ 0.02 **and** on rare-type F1 by ≥ 0.05 on ≥ 2 of 3 held-out mouse atlases, and mixes datasets no worse than Harmony on the observed/expected table | the embedding claim is dropped |
| KR2 condition effect | `tables/bench/scores_*_summary.csv` | the model's context score exceeds b1's (or 0 where no b1 exists) by ≥ 0.05 and the model exceeds that baseline on ≥ 4 of 6 members, on ≥ 2 held-out contexts | the model is a negative result; corpus, crosswalk, benchmark and ceilings are the paper |
| KR3 scale | the data-size ablation | the primary metrics change by ≥ 0.01 between 200 K and 1 M cells | corpus growth stops; the flat curve is reported |
| KR4 species | the species ablation | mouse + human beats mouse-only on mouse tasks by ≥ 0.02 at matched compute | mouse-only is the released model |
| KR5 spatial | the spatial arm | ≥ 0.05 gain on the arbiter or the McKey domains over cell2location/RCTD + BANKSY | spatial arm dropped |
| KR6 time | `tables/bench/scores_*_summary.csv`, interpolation contexts | the Δt-conditioned model's context score (against nearest-time-point b1) exceeds it by ≥ 0.05 with ≥ 4 of 6 members > 0, on ≥ 2 interpolation contexts | the model is reported as a one-step conditional simulator; Δt conditioning is kept only if it does not hurt KR2 |
| KR7 kinetics | `tables/kinetic/holdout.csv`, `cross_context.csv`; confirmatory tests only | the kinetic arm's fold-change error is below the nearest time point's in every test, and below the straight line's by ≥ 0.02 in at least two thirds of the interior hold-outs; on the cross-dataset test it is below the nearest measured hour's by ≥ 0.02 in the granulosa compartment and at least one other | the kinetic form is reported as a negative result and is not used to regularise the learned transition model; the parameter tables (half-lives, response classes) are still released as description |

"Beats" means the mean over three seeds exceeds the comparator's by the
margin; no significance test is attached to 2 vs 2 animals or to three
seeds, and none is claimed.

## 7. Ablations (all pre-registered, three seeds each)

1. Data size: 50 K / 200 K / 1 M / all cells, arm B.
2. Species: mouse-only vs mouse + human at matched compute, arms A and B,
   scored on mouse tasks only.
3. Modality: nuclei-only vs cells + nuclei with the suspension token,
   scored on nuclei tasks.
4. Base: arm A vs arm B at the same data and compute.

## 8. What is not allowed

- Looking at a held-out context's perturbed cells before the model that
  is scored on it is frozen.
- Changing an exclusion list, a gate or a margin after a score has been
  seen, except through section 10.
- Choosing which baseline to report after the fact: both b0 and b1 are
  always in the table.
- Reporting a clipped 2025-style profile instead of the unclipped one.
- Treating the stub model's score as evidence of anything.

## 9. What is reported regardless of outcome

The pooled animal-level response of every compartment to every condition
family that at least two datasets measured (`tables/consensus/`), the
ceilings table (what is reproducible between animals per compartment
and condition), the baseline scores, the T1 table with the gene-space and
scANVI rows, the data-size and species curves, and every deviation.

## 10. Deviations log

| Date | Section | Change | Reason | Scores seen before the change? |
| --- | --- | --- | --- | --- |
| 2026-11-04 | all | file created as a draft | — | no |
| 2026-12-16 | §1, §5, §6 | H7 / KR7 and the kinetic arm K added (per-gene production-decay model with at most two changes of production; interior and cross-dataset hold-outs against nearest, carry-forward and linear interpolation); the LH cascade written as a tiered prior that is checked, not yet imposed | the PI's question whether mechanism constrains the statistics (it did not), and the instruction to test work at the frontier even as a test case | the grid, prior and selection rule were fixed on simulated kinetics before any real fit. The interior hold-outs of the Schuh in vitro course were run the same day and are marked exploratory; the cross-dataset test and all later time courses are confirmatory |
| 2026-12-07 | §4 contexts | `schuh_ovulation_invivo` switched off; Schuh sample GSM8068060 assigned to no condition (the earlier entry of this date, which moved it to in vivo 6 h on the strength of its GEO record, is withdrawn) | marker genes read library by library from the deposit (`docs/data/schuh_gse255274_marker_check_2026-12-07.csv`): the two samples labelled in vivo 0 h already show the full early hCG response, so the context has no baseline, and against it the response ran backwards (r = −0.67 with Huang, −0.59 with Schuh in vitro, early window); GSM8068060 has the profile of an unstimulated follicle whatever its label. The in vitro series is clean: 0 h unstimulated, 3 h induced, three replicates each | yes: the baseline scores and pooled tables of 2026-12-07 |
| 2026-12-07 | §4 DE | a gene is tested when it is above 5 CPM in the real control OR the real treated group; the fold change carries a 0.5 CPM prior | Pgr, Ptgs2, Areg and Ereg, off before hCG, were untested in Huang and Schuh in vitro | as above |
| 2026-12-07 | §2 data, QC | Gaylord 2025: the deposit carries a metadata table per sample (the authors' 11 cell types, 35 subtypes and their QC verdict), which the first manifest said did not exist; the dataset is now labelled by its authors (`cell.type`), filtered by their verdict (`QC_Filter = Kept`), and no longer receives transferred labels. Plate libraries (Smart-seq2: 240 hand-picked oocytes, 5,000-16,000 genes each) are exempt from the 10,000-gene ceiling and the MAD bounds, which had removed all but 18 of them; MAD bounds are computed per library, not per animal. 167 oocytes remain (97 at 2 months, 70 at 9 months, three animals each), which makes an oocyte ageing bundle | the QC drop-off table and the deposit itself, read on 2026-12-07 | yes: baseline scores of the runs of 2026-12-06 and 2026-12-07 |
| 2026-12-07 | §9 reported | the pooled animal-level response per condition family and compartment (`tables/consensus/`) added to what is reported regardless of outcome; ovulation pooled in two windows (3-6 h, 9-12 h) | the PI's direction that the biology is the aim: the table is the first cross-dataset statement of what a compartment does under a condition | as above |
| 2026-12-07 | §4 DE, members, replicate | the unit of the real DE test changed from the cell (Wilcoxon) to the animal (per-animal pseudobulk, moderated t), with a 1.5-fold floor; a bundle needs ≥ 2 animals a side; predictions and replicate halves are called by the cell-level test plus the same floor; direction fidelity corrected for chance; the replicate's DE set is the full data's for every DE member | the first full run (2026-12-06): 2,000-10,000 "DE" genes per bundle; the replicate worse than the control copy on the fold-change error in four of six contexts; the noise stub at 0.449 against the transfer baseline at 0.261. The PI's direction the same day: the science comes first, the Challenge is an end-of-project extra | yes: the baseline and stub scores of that run. No trained model has been scored |
| 2026-12-07 | §2 data | Schuh sample GSM8068060 assigned to in vivo 6 h (its file name says in vitro; its GEO record says "In vivo setup, 6hr post-hCG administration, replicate 1") | the in vivo 6 h group had two animals that disagreed and the in vitro 6 h group had four; the GEO record settles it | yes, as above |
| 2026-12-06 | §4 members, rescaling, replicate | the scorer brought into line with Arc's metrics preprint (Dobin et al. 2026, posted 2026-11-23): `expr_mse` is now the jackknife-corrected error over the corrected effect size (the ÷ 4 depth correction is withdrawn); direction fidelity judges every predicted call by the measured sign, not only the calls shared with the real data; direction reach orders by the prediction's adjusted p-value before its fold change; the replicate's fold-change error takes its gene set and denominator from the full reference; a zero-norm effect is at cosine distance 1; members are rescaled per context after averaging over bundles, not bundle by bundle; a member whose replicate is no better than b0 leaves that context's score. Three departures are stated instead of hidden: the zero is b0 not a mean baseline, ρ is not applied, cells and depth are not fixed | the first version was written from a summary of the specification before the preprint existed; reading the preprint found five differences | the ceilings of two partial runs (four datasets on 2026-11-05, Isola alone on 2026-12-02); no model has been scored |
| 2026-12-06 | §4 baselines | b1 changed from an unweighted geometric mean of the sources' significant fold changes to an inverse-variance, random-effects pooled estimate weighted by control-profile similarity (power 8); `transfer.mode: simple` keeps the first version runnable | the 2026 Challenge wrap-up (2026-11-19): all three winning entries were weighted reference transfers and Arc concluded that how reference data are transferred matters at least as much as architecture; a bar set by the naive version would flatter any model | as above; b1 has not yet been computed on real data with more than zero sources |
| 2026-12-06 | §4 diagnostic | the context-specific slope added, reported and not scored | the same wrap-up: the ten best entries recovered 2 to 13 % of the line-specific response against 102 % for a replicate, which is the claim an ovary-specific model has to answer | as above |
| 2026-11-18 | §4 contexts | added, from the literature sweep in `plan_update_2026-11-18.md` §2.4: `benayoun_vcd_{3mo,10mo}_{30d,90d}` (chemical_menopause), `benayoun_foxl2_{4mo,9mo}` (genotype; `Foxl2` excluded), `benayoun_ageing_20mo` (ageing), `chemo_poi` (new family `chemotherapy`: busulfan + cyclophosphamide, 3 d and 21 d), `dhea_pcos` (drug) | the datasets exist and were not known on 2026-11-04; the file is still a draft | no (no real data scored yet) |
| 2026-11-19 | §1, §5, §6 | H6 / KR6 added (Δt-conditioned transition, multi-step consistency, held-out intermediate time points, margin 0.05); §5 rewritten to describe the one model with its three prompt configurations | the corpus now has five time-course families; a time-rollable model is the stated goal (plan_update §2.5) | no |
| 2026-11-18 | §5 arms | the T3 condition head is the in-context set model (query = control cells, prompt = condition token **or** condition cells) as the first design, not the second; a condition token is the degenerate prompt. Arc Stack (zero-shot, mouse via orthologs) joins arm Z. Arm A (scPRINT-2 continued pretraining) and the spatial arm (H5 / KR5) are deferred past 2027-05 and are not trained before the freeze | Stack (Jan 2026) showed in-context condition transfer works and is trainable; GPL/licence and the intern deadline for arm A and the spatial arm | no |
| 2026-11-05 | §4 | groups capped at 1,000 cells per bundle, drawn per animal; raw-droplet deposits get knee cell calling in qc; `cumulus` added to the crosswalk | the first real bench run (4 datasets, 45 bundles): the Schuh deposit held every droplet (49 M barcodes, median 309 UMIs), 130,000-cell groups made 5,000-9,000 genes significant with replicate NMAE > 1, and Huang's two cumulus clusters (3,718 cells) were unmapped | yes, synthetic and the first real ceilings; no model scores |
| 2026-11-04 | §4 | morris_cycle: the deposit is OSF project 924fz (inDrop; cycling, four estrous stages, two post-partum states), not GEO; the hcg_8h arm the memo listed is not in the deposit's description and leaves the context; the two post-partum states enter | the OSF record was read | no |
| 2026-11-04 | §4 | contexts added from the GEO records read that day: wang_suh_ageing (GSE267729), gaylord_ageing (GSE290742), schuh_ovulation_invivo and _invitro (GSE255274); morris_cycle's accession marked as unconfirmed (GSE192722 is a different study) | the records became readable; both families now have a second dataset, so b1 exists | no |
| 2026-11-04 | §4, §6 | the scale is anchored on b0; b1 is scored as a model and is the bar; the expression replicate is corrected to full depth (÷ 4) | anchoring on b1 made the denominator collapse where the transfer sits near the ceiling (b0 at −34 on one member of the synthetic run); the half-depth expression replicate was noisier than the control copy on small effects | synthetic scores only |
| 2026-11-04 | §4 | signal gate added (≥ 5 real DE genes after exclusions to score a bundle); PDS requires a pool of ≥ 5 scored bundles | the first synthetic run on Biowulf showed null compartments dominating the aggregate through the empty-set conventions and two-bundle PDS pools | synthetic scores only |
