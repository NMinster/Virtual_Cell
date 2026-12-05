# Lesson plan for the summer intern: from a cell to the ovary model

Draft, 2026-12-05. For a summer student arriving straight from high
school with a strong STEM background and no single-cell or
reproductive-biology experience. Ten lessons take the student from
"what is a cell" to "what our model is and how we test it". Each lesson
is about half a day: one hour of reading or watching, one hour with the
mentor, and an exercise with a written, checkable result.

## How the lessons are run

These rules hold for every lesson, and the student gets them in writing
on day one.

- **A fixed shape.** Every lesson has the same five parts in the same
  order: the question, the ideas, the words, the exercise, the check.
- **Done is defined.** Each exercise names its product (a table, a
  number, a paragraph, a plot) and how the mentor will check it. "Have a
  look at" is never an assignment.
- **Written first.** Instructions, feedback and changes of plan are
  written down, in the repository or by message, before or right after
  they are said aloud. The student never has to rely on memory of a
  conversation.
- **Literal language.** Jargon is defined the first time it appears and
  added to the glossary (the last section). Idioms and "you know what I
  mean" are avoided. If an instruction can be read two ways, that is the
  mentor's error; the student is asked to say so.
- **A predictable week.** Lessons on Monday, Wednesday and Friday
  mornings for the first three weeks; curation work in the afternoons
  from week 2. The check-in is at the same time each day. Changes are
  announced a day ahead where possible.
- **One channel for questions,** and no question is too small. A
  question log in the repository is kept so answers can be found again.
- **Ask, do not assume.** In the first meeting the mentor asks how the
  student prefers to receive feedback, to ask questions, to take breaks,
  and what makes a workspace hard to work in (noise, light,
  interruptions), then writes the answers down and follows them. The
  same question is asked again in week 3.
- **Depth is welcome.** If a topic catches the student's interest, they
  may go deep; the mentor sets the time box in advance ("until Thursday
  noon") so the depth has an edge.

## The arc

| # | Lesson | The question | Week |
| --- | --- | --- | --- |
| 1 | The cell and the central dogma | How does one genome make many kinds of cell? | 1 |
| 2 | Gene expression as a measurement | What does it mean to say a gene is "on"? | 1 |
| 3 | The ovary | What is in an ovary and what does it do across a cycle and a lifetime? | 1 |
| 4 | Single-cell RNA sequencing | How do we count RNA molecules in 50,000 separate cells? | 2 |
| 5 | The count matrix and quality control | Which of these barcodes are really cells? | 2 |
| 6 | Cell types, clustering and labels | How does a table of numbers become "granulosa cell"? | 2 |
| 7 | Experiments, controls and replicates | How do we know a difference is real? | 3 |
| 8 | Public data: GEO, SRA and the paper | What did this deposit actually measure? | 3 |
| 9 | Machine learning and foundation models | What does it mean for a model to "learn" cells? | 3 |
| 10 | Our model and its test | What are we building and how will we know if it works? | 3 |

Weeks 4 to 10 are the project itself (the curation of the public mouse
ovary, its quality report, the poster), with a one-hour topic of the
student's choice each Friday.

## The lessons

### 1. The cell and the central dogma

- **Question.** Every cell in a mouse has the same DNA. Why is a neuron
  not an egg?
- **Ideas.** Cell, nucleus, genome, gene. DNA is transcribed into
  messenger RNA; mRNA is translated into protein. A cell's type and
  state are set by which genes it transcribes, and how much.
- **Words.** Gene, transcript, mRNA, protein, transcription, expression.
- **Exercise.** Look up three genes in Ensembl or NCBI Gene: `Actb`,
  `Amh`, `Zp3`. For each, write one sentence on what the protein does
  and which cells make it.
- **Check.** The student can explain, in writing, why `Actb` is found
  in every cell and `Zp3` in only one.

### 2. Gene expression as a measurement

- **Question.** If we could count every mRNA in a cell, what would the
  list tell us?
- **Ideas.** Expression is a count, not a switch. A cell holds a few
  hundred thousand mRNA molecules across about 20,000 genes; most genes
  are at zero in most cells. Housekeeping genes versus marker genes.
  Comparing two lists: fold change, and why we use logarithms.
- **Words.** Count, marker gene, fold change, log2.
- **Exercise.** Given a ten-gene table of counts for two cells, compute
  the total, each gene's fraction, and the log2 fold change. By hand or
  in a spreadsheet.
- **Check.** Correct numbers, and one sentence saying which gene
  differs most and why a raw difference in counts would mislead when
  the totals differ.

### 3. The ovary

- **Question.** What is an ovary made of, and what changes hour by
  hour, week by week and year by year?
- **Ideas.** Two jobs: release eggs and make hormones. The follicle as
  the unit: an oocyte surrounded by granulosa cells, wrapped in theca.
  Growth, ovulation, the corpus luteum. The mouse estrous cycle (four
  stages, four to five days). The follicle reserve is fixed at birth and
  runs down: ageing and menopause. Our question: remove one ovary and
  the other compensates. How?
- **Words.** The eight compartments the project uses: oocyte,
  granulosa, theca, stroma, luteal, endothelial, immune, epithelial.
  Follicle, ovulation, corpus luteum, estrous cycle, hCG, oophorectomy,
  sham.
- **Exercise.** Label a histology image of a mouse ovary with the eight
  compartments. Then fill a table: for each compartment, its job and
  one marker gene (from `config/crosswalk.yaml` and Isola 2024, figure 1).
- **Check.** The labelled image and the table, reviewed with the mentor.

### 4. Single-cell RNA sequencing

- **Question.** How do we get from a piece of tissue to a count for
  every gene in every cell?
- **Ideas.** Dissociate the tissue; put one cell and one barcoded bead
  in each droplet; every mRNA gets the cell's barcode and its own
  molecular tag (UMI); sequence; count tags per gene per barcode. Cells
  versus nuclei (our data are nuclei, and why). Most droplets are empty.
  What spatial methods add (Visium HD keeps the position).
- **Words.** Droplet, barcode, UMI, library, read, nucleus, ambient RNA.
- **Exercise.** Watch the 10x Genomics Chromium animation. Then draw
  the workflow as a flow chart with six boxes and one sentence per box.
- **Check.** The flow chart. The student can say what a barcode
  identifies and what a UMI identifies.

### 5. The count matrix and quality control

- **Question.** A deposit has 49 million barcodes. The paper reports
  30,000 cells. Which barcodes are cells?
- **Ideas.** The matrix: cells by genes, mostly zeros. Three numbers
  per barcode: total counts, genes detected, mitochondrial fraction.
  Empty droplets, dying cells, doublets. Thresholds and the knee rule.
  This case is real: it happened to us in November.
- **Words.** Count matrix, sparse, depth, mitochondrial fraction,
  doublet, QC, threshold.
- **Exercise.** On Biowulf, run the synthetic pipeline
  (`bash biowulf/run.sh pytest -q`, then `inspect` and `qc` on one small
  real dataset). Open `tables/qc/qc_summary.csv` and answer in writing:
  how many barcodes went in, how many cells came out, and which filter
  removed the most.
- **Check.** The three numbers match the file, and the student can say
  what would be wrong with a dataset whose mitochondrial fraction is
  exactly zero.
- **First computing skills here:** logging in, `cd`, `ls`, `head`,
  submitting a job, reading a log. Taught by pairing, with a one-page
  command sheet.

### 6. Cell types, clustering and labels

- **Question.** Nobody writes "granulosa" on a cell. Where do labels
  come from?
- **Ideas.** Cells with similar expression sit close together;
  clustering groups them; marker genes name the groups. Every paper
  names its clusters differently, so we map each author's label to a
  shared vocabulary (the Cell Ontology). Labels can be transferred from
  a labelled dataset to an unlabelled one, with a confidence.
- **Words.** Embedding, UMAP, cluster, annotation, ontology, crosswalk,
  label transfer.
- **Exercise.** Open `crosswalk_review.csv`. Pick five author labels
  and, using the paper's marker figure, decide whether the mapping to
  our eight compartments is right. Write one line of evidence each.
- **Check.** Five rows with evidence. Disagreement with the existing
  mapping is welcome if it comes with a marker.

### 7. Experiments, controls and replicates

- **Question.** Granulosa cells from old mice look different from
  young ones. How do we know it is age?
- **Ideas.** Condition versus control. Why our surgery study has a sham
  group. Biological replicates are animals, not cells: 5,000 cells from
  one mouse are one observation of that mouse. Pooling animals erases
  the replicate. Too many cells make every gene "significant", which is
  why we cap groups at 1,000 cells. Batch effects.
- **Words.** Control, sham, replicate, pooled, batch, differential
  expression, p-value, false discovery rate.
- **Exercise.** For three designs written on a card (3 vs 3 animals;
  one pool of 3 vs one pool of 3; 1 vs 1 with 10,000 cells each), say
  how many replicates each has and whether a difference could be
  trusted.
- **Check.** 3, 1 and 1, with the reasons in the student's own words.

### 8. Public data: GEO, SRA and the paper

- **Question.** A record says "age: Aged, Young; treatment: metformin"
  for one sample. What was actually done?
- **Ideas.** GEO series, samples and supplementary files; SRA
  experiments and runs; how they link to a paper. The record is written
  by busy people and is often incomplete or wrong; the methods section
  is the authority. What our manifest needs for each experiment.
- **Words.** Accession, GSE, GSM, SRX, metadata, manifest.
- **Exercise.** The worked example is SRX14708250 (GSM5993650, series
  GSE199914). Follow the chain to the paper and fill one manifest row:
  cells or nuclei, strain, ages, treatment, animals per sample, pooled
  or not, usable for the benchmark or not, and why.
- **Check.** The row agrees with the mentor's key: a multiplexed
  library of several conditions, three pooled ovaries per condition, no
  oocytes (a 40 µm filter removed them), no biological replicate.
- **This lesson is the start of the project.** The next experiment is
  done alone, then compared with the mentor's row; then batches of ten.

### 9. Machine learning and foundation models

- **Question.** What does it mean for a computer to "learn" what a
  cell is?
- **Ideas.** A model is a function with adjustable numbers
  (parameters); training adjusts them to reduce an error. Training data
  versus test data, and why testing on what you trained on tells you
  nothing. A foundation model is trained once on very many cells with a
  fill-in-the-blank task (hide some genes, predict them), then reused.
  Language models as the analogy: genes are words, a cell is a
  sentence. A model knows only what it has seen: the ovary is 0.08 % of
  the mouse cells in the largest atlas.
- **Words.** Parameter, training, test set, held out, baseline,
  embedding, pretraining, foundation model.
- **Exercise.** A paper-and-pencil model: given ten cells with two
  genes each and a label, draw the line that separates the labels;
  then classify three new cells, one of which is unlike any of the ten.
- **Check.** The student can say why the third cell's answer should
  not be trusted, and connect that to the ovary gap in one sentence.

### 10. Our model and its test

- **Question.** What exactly are we building, and how will we know
  whether it works?
- **Ideas.** Three layers: the corpus (what the student is helping to
  build), the benchmark, the model. The task, borrowed from the Virtual
  Cell Challenge: given control cells from a dataset the model never
  saw, predict the cells after a condition (hours after hCG, age,
  surgery). The score: 0 is a trivial guess, 1 is as good as a second
  set of animals. Rules written before training (preregistration), and
  a rule for stopping if the model does not beat simple baselines. Our
  oophorectomy data are never trained on; they are the final exam.
- **Words.** Corpus, benchmark, context, perturbation, replicate
  ceiling, preregistration, kill rule.
- **Exercise.** Read the README and section 1 of
  `docs/preregistration.md`. Open `tables/bench/ceilings.csv` and find
  one compartment that can be scored and one that cannot; say why for
  each.
- **Check.** A half-page, in the student's words: what the project is,
  where their table fits, and what result would make us stop. This
  becomes the first draft of the poster's introduction.

## After the lessons

| Weeks | Work | Product |
| --- | --- | --- |
| 2 to 6 | curation in batches of ten experiments; QC on each | manifest rows, reviewed weekly |
| 7 to 8 | analysis: which conditions, ages and stages are covered; which are scorable | three figures |
| 9 to 10 | poster and hand-over note | poster; `docs/` note |

Poster Day: the student chooses the format of practice (written script
first, then one listener, then a small group). The poster session is
loud and crowded; the mentor walks the room with the student
beforehand and agrees a plan for breaks.

## Glossary

Kept in this file and extended by the student: every new word from a
lesson is added the day it is met, with a one-sentence definition in
their own words, checked by the mentor.
