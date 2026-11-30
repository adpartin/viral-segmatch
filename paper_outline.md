# Paper outline

- Sections, figures and tables.
- When it make sense, items in the Methods section should have an associted
  artifacts in the Results section (text, figure, table).
- Designate with [Supp] materials that might go to "Supplementary Materials".
- Most of the methods and results are described in the
  [paper plan v2](docs/plans/2026-11-24_paper_plan_v2.md).

Settings used throughout, unless a section says otherwise:

- **Task 2 population**: 4 hosts (Human, Swine, Chicken, Duck), 3 HN subtypes
  (H3N2, H1N1, H5N1), and years 2010–2025. The metadata filters select a subset
  of isolates. The eligibility is checked for each schema pair.
- **Task 1 population**: Human/H3N2/2024 pairs extracted from each Task 2 datasets.
- **Features**: aligned per-site codons.
- **Model**: LightGBM on the concatenated slot features `[x_A, x_B]`.
- **Negatives**: matched balanced-usage negatives (`matched_balanced_usage_negatives`),
  one per positive, in task 2 and task 1 populations.
- **Metric**: F1 macro, Precision, Recall, AUC-PR, AUC-ROC, Brier.



## Introduction

**1st para**. Background (known info).
- [JD] Why IAV is bad? -- [AP] generic
- [JD] What is being done to monitor IAV? -- [AP] "monitoring" should be
  related to having the whole genome available.
- [JD] Explain that it has 8 segments. -- [AP] mention "whole genome"
- [JD] Explain that H and N typing is done from segs 4 and 6. -- [AP] why is
  it important to emphasize this?
- [AP] **Message**: IAV is bad; whole genome consists of 8 segments; advances
  in sequencing technologies allow to utilize computational methods to study
  ... , analyze ..., prepare for ...
- [Fig_1a] IAV Anatomy (simple schematic). The goal is to show that an isolate
  consists of 8 segments, and each segment has a major protein representing it.
- [AP] Finish with: ...

**2nd para**. Knowledge gap (unknown info).
- [JD] How wastewater monitoring is being done for flu?
- [JD] What can and cannot be done? -- [AP] What does it mean?
- [AP] **Message**: provide reasons/applications why having seqs of the whole
  IAV genome is useful.
- [AP] Balance "wastewater" with other "pain points" (data remidiation,
  evolutionary analysis/studies/understanding). Focusing on a specific application
  may trigger reviewers to request a use case demonstration with real data.
- [AP] Finish with: ...

**3rd para**.
- [JD] What has been done in the past for metagenomic binning of segmented
  viruses? -- [AP] does "metagenomic binning" refer to methods match segments?
- [JD] If nothing has been done, explain what people do for bacteria and other
  organisms. -- [AP]
- [JD] Why this won't work is because its usually done based on conserved
  genes ... of which IAV has ~10. -- [AP] I assume Jim is trying to say here
  that these methods won't work for IAV. Correct? What does "~10" refer to?
- [AP] **Message**: existing approaches in IAV and other organisms, and their
  problems.
- [AP] Finish with: ... ML methods

**Last para**.
- [JD] This is the setup.
- [JD] In this study we designed a ML experiment to: 1) determine if segments from
  the flu could be identified as belonging to the same genome or not.  
- [AP] **Message**: we propose a simple ML approach.
- [AP] Finish with: ...

1) Background (known info)
2) Knowledge gap (unknown info)
3) Background to the suggested solution (known info) - 
4) Hypothesis, question, aim, purpose statement
5) Approach, plan of attack, proposed solution



## Methods

### Source Dataset (curated by Jim)

- A curated dataset containing ~108K GTO files. Each represents an IAV isolate.
- [Fig_1b] An illustration of the dataset (contigs, proteins, metadata).

### ML Modeling Approach

- [Fig_1c] ML model Anatomy. Schematic of the prediction model: codon features
  for slots A and B, concatenated, LightGBM classifier, threshold.

Schematic from the [paper plan v1](docs/plans/2026-10-08_paper_plan.md#flu-a-data).

```text
        Slot A CDS                Slot B CDS
            |                         |
            v                         v
     x_A feature rep.          x_B feature rep.
            |                         |
            +------------+------------+
                         |
                         v
              concatenate: [x_A, x_B]
                         |
                         v
                LightGBM classifier
                         |
                         v
           probability of a positive pair
                         |
                         v
                     threshold
                         |
                         v
              predicted label: 1 or 0
```

### Dataset Generation Flowchart (with Task 2 filters)

The aligned build keeps the steps above and changes eligibility [3]. A record is
eligible only if the retention rule kept it, so the dataset holds exactly the
records the aligned codon caches hold. The counts are for
`task1_28p_aligned_codon_matched_20261119_145832_pb1_ha`, PB1-HA, fold 0.

```text
[1] Build the negative blocker from the whole corpus (co-occurrence set)
    Input:  108,530 corpus isolates
    Action: identify and collect same-isolate distinct sequence pairs (use
            nt_cds to generate the pair keys)
    Output: 82,657 distinct observed pairs ───────────────────────────┐
                                                                      │
[2] Filter the population                                             │
    Input:  108,530 corpus isolates                                   │
    Action: keep Human, H3N2, 2024                                    │
    Output: 5,346 isolates                                            │
              ↓                                                       │
[3] Require an eligible PB1-HA pair                                   │
    Input:  5,346 isolates                                            │
    Action: require both records kept by the retention rule           │
    Output: 2,958 eligible isolates                                   │
              ↓                                                       │
[4] Deduplicate positives                                             │
    Input:  2,958 eligible isolates                                   │
    Action: keep one row per nt_cds pair key                          │
    Output: 2,338 unique positive pairs                               │
              ↓                                                       │
[5] Select positives with HK                                          │
    Input:  2,338 unique positive pairs                               │
    Action: use each CDS sequence at most once per slot               │
    Output: 1,401 selected positives                                  │
              ↓                                                       │
[6] Make 5 CV folds                                                   │
    Input:  1,401 selected positives                                  │
    Action: assign test pairs; split the remainder into train/val     │
    Output: train/val/test = 980/140/281 positives                    │
              ↓                                                       │
[7] Draw negatives                                                    │
    Input:  split positives + distinct observed pairs from [1] <──────┘
    Action: one matched, one-use negative per positive
    Output: train/val/test = 980/140/281 negatives
              ↓
[8] Combine negatives and positives
    Input:  split positives from [6] and split negatives from [7]
    Action: combine and assign labels 0 to negatives and 1 to positives
    Output: train/val/test = 1,960/280/562 pairs
```

- [Fig] Show the dataset generation flowchart. Show the counts for Task 2,
  schema pair PB1-HA. The full table with columns "#, ..., Positives kept"
  (we probably don't to include column "Positives in folds") will go to
  [Supp].
- The nt_cds where derived from nt_ctg (contigs).
- See if this is useful: [Dataset counts](docs/plans/2026-11-24_paper_plan_v2.md#dataset-construction-and-size)
- This section will require explaining all the necessary terminology (eg,
  population, eligible isolate, group-based stratification). The terminology
  should we described as we explain the flowchart.

### Protein sequence alignment and per-site codon featurization 

- Keep the CDS lengths above 2% of unique CDS -> align the kept proteins ->
  drop the CDS of gap patterns at or below 2% -> if anything dropped, realign
  the remaining proteins -> each protein's final alignment is the input to
  codon featurization. The steps are the retention rule in
  `docs/results/2026-11-09_protein_alignment.md`.
- [Supp] Flowchart Fig.

### Task 1 dataset - a single metadata group (small datasets)

- Human/H3N2/2024 extracted from Task 2 dataset.
- Aims to assess ...
- In addition, sensitivity analysis to negative samples.



## Results

### Exploratory data analysis

The figures and tables are drafted for the full population (task 2 in the paper
plan). Counts are isolates (before any filtering on CDS completeness or
sequence deduplication).

- [Fig] Isolates-vs-year barplot (2010-2025)
- [Fig] Subtype-vs-host heatmap (with numbers)

<img src="docs/results/figs/2026-11-12_full_population_isolates_per_year.png" width="600" alt="Isolates per year, 2010-2025, full population">

<img src="docs/results/figs/2026-11-12_full_population_isolates_per_year_by_subtype.png" width="600" alt="Isolates per year, stacked by H/N subtype, full population">

<img src="docs/results/figs/2026-11-12_full_population_isolates_per_year_by_host.png" width="600" alt="Isolates per year, stacked by host, full population">

<img src="docs/results/figs/2026-11-12_full_population_host_subtype_heatmap.png" width="600" alt="Host x H/N subtype isolate counts, full population">

**Population coverage.** The heatmap counts isolates across all years and shows four sparse host/subtype combinations: Chicken/H1N1, Chicken/H3N2, Human/H5N1 and Swine/H5N1. For each schema pair, the metadata group minimum is 20 HK-selected positives per exact host/subtype/year group before CV folds are assigned. None of the four combinations has a year that reaches this minimum for any schema pair. [Population coverage in the paper plan](docs/plans/2026-11-24_paper_plan_v2.md#population-and-labels)

### Sequence length analysis

- [Table] Stats of sequence counts and lengths (EDA for alignment analysis)
  for the full population (task 2 in the paper plan).

| Segment ID | Protein | Unique CDS | Complete CDS | Min length | Max length | Mode length | CDS lengths | Complete CDS at mode | Fraction @ mode | 
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | PB2 | 67,341 | 66,356 | 2,199 | 2,283 | 2,280 | 18 | 66,210 | 0.998 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 8 | NS1 | 38,039 | 37,843 | 609 | 717 | 693 | 16 | 21,576 | 0.570 |

### Alignment results and decisions

- Equal CDS or protein length does not guarantee that residues at the same
  position correspond (insertions and deletions can shift homologous residues).
  In HA and NA, the two largest gap patterns come from CDS of the same length,
  yet their gaps fall in different columns.
- [Table] Report alignment results and decisions.
  - Stats of unique lengths (see the tables in `2026-11-09_protein_alignment.md`)
  - Dominant lengths per protein
  - Gap patterns per protein
- [Fig] Interesting alignment patterns from Jalview.
- [Text] Report the decisions about what sequences to drop, and final alignment.

PB2 (segment 1).

| Source CDS length | Isolates | Unique CDS | Unique proteins | % of unique proteins | Leading AA-gap columns | Internal AA-gap columns | Trailing AA-gap columns |
|---|---:|---:|---:|---:|---|---|---|
| 2280 nt | 60,413 | 36,879 | 15,230 | 99.61% | None | 7 | None |
| 17 other lengths | 61 | 60 | 60 | 0.39% | 0 to 10 | 6 to 31 | 0 to 10 |

The 759 aa sequences have 2 observed gap patterns:

| Source CDS length | AA gap columns | AA residues | Unique proteins |
|---|---|---:|---:|
| 2280 nt | 42–45, 348, 575, 678 | 759 | 15,229 |
| 2280 nt | 42–45, 348, 582, 678 | 759 | 1 |

### Task 2. Performance across hosts, subtypes and years

- [Table] Dataset sizes and whole-population scores per schema pair. PB1-HA has five completed folds.
- [Fig] F1 macro matrix across schema pairs and a breakdown by metadata group with test counts.

### Task 1. Performance within Human/H3N2/2024

- [Table] Task 1A scores and paired differences on the same Human/H3N2/2024 test pairs in each fold.
- [Table or supplementary figure] Task 1B sensitivity to the training-negative draw within a fold.

### Predicting future years.

TBD.

### [Optional] Feature importance

- Gain, SHAP and permutation importance (`plot_site_importance.py`)
- Shuffle and refit: shuffle the top-N gain-ranked sites in train, val and test, retrain, and
  report the share of above-chance AUC-ROC lost (`plot_site_shuffle_refit.py`).



## Discussion

### Limitations

This is a POC study. For an actual tool, several things could be done differently

#### 1. 28 different models instead of one unified

#### 2. K-mers rather than aligned codons

#### 3. The negatives do not imply biological incompitability

#### 4. ...