---
bibliography: references.bib
reference-section-title: References
---

# Paper outline

- Before each new manuscript paragraph, add a short HTML comment naming its
  topic. Add a TODO in the same comment when a specific action is needed.
- For each analysis described in Methods, indicate where its findings will appear
  in Results (in the text, a figure, or a table).
- Mark proposed supplementary material with [supp].
- Most of the methods and results are described in the
  [paper plan v2](../docs/plans/2026-11-24_paper_plan_v2.md).
- Use Task 2, Task 1A, and Task 1B as working labels in the plans and outline so
  results can be traced to their source. Use descriptive headings in the manuscript.
- Intsead of "influenza A" say IAV.
- Coding Sequence (CDS); Coding Sequences (CDSs);

Settings used throughout, unless a section says otherwise:

- **Task 2 population**:
  The population covers 4 hosts (Human, Swine, Chicken, Duck), 3 HN subtypes
  (H3N2, H1N1, H5N1), and 2010–2025. Eligibility is checked separately for each
  schema pair. The *multi-group model* is fitted using the training and validation
  splits from all retained metadata groups for that schema pair and fold.
- **Task 1 population**:
  The Human/H3N2/2024 pairs are extracted from each Task 2 dataset, preserving
  their fold and split assignments. The *single-group model* is fitted using only
  the training and validation pairs from this metadata group.
- **Features**: aligned per-site codons.
- **Model**: LightGBM on the concatenated slot features `[x_A, x_B]`.
- **Negatives**: matched balanced-usage negatives (`matched_balanced_usage_negatives`),
  one per positive, in task 2 and task 1 populations.
- **Metric**: F1 macro, Precision, Recall, AUC-PR, AUC-ROC, Brier.



## Introduction

<!--
1) Background (known info)
2) Knowledge gap (unknown info)
3) Background to the suggested solution (known info) - 
4) Hypothesis, question, aim, purpose statement
5) Approach, plan of attack, proposed solution
-->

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
- [AP] **Message**: We propose a simple ML approach. For each schema pair, we ask
  whether a classifier can distinguish CDS pairs observed in the same isolate from
  generated pairs unobserved in the corpus.
- [AP] List the paper's contributions.
- [AP] Finish with: ...

<table>
  <tr>
    <td valign="top"><img src="figs/fig_study_overview/fig_1a_iav_genome.svg" width="360" alt="Panel a. The eight IAV genome segments and their representative proteins"></td>
    <td valign="top"><img src="figs/fig_study_overview/fig_1b_source_dataset.svg" width="240" alt="Panel b. The contents of one isolate record in the GTO collection"></td>
    <td valign="top"><img src="figs/fig_study_overview/fig_1c_scoring_one_pair.svg" width="240" alt="Panel c. How the classifier scores a pair of coding sequences"></td>
  </tr>
</table>

**Figure 1. IAV genome organization, source data, and prediction task.**
**(a)** The eight genome segments and the protein selected to represent each one.
**(b)** One isolate record from the collection of approximately 108,000 GTO files,
showing contig sequences, protein sequences, quality information, and metadata.
**(c)** For each schema pair, a LightGBM classifier uses aligned codon features
from the two coding sequences to predict the probability of an observed
same-isolate pair.



## Methods

### Source Dataset and Population Filters

<!--
Source of the July 2025 GTO collection and what one isolate record contains.
TODO: Ask Jim how the collection was compiled and which source to cite.
-->
We used the July 2025 release of Jim’s curated GTO collection. Each file
represents one IAV isolate and contains contig sequences, protein sequences,
quality information, and isolate metadata (Fig. 1b).

<!--
How the coding sequences were derived from the contigs.
TODO: Identify the script used for the July 2025 release, link it here,
and use it to verify the description.
-->
The coding sequences (CDS) (`nt_cds`) are derived from the contig sequences
(`nt_ctg`).

<!--
Host, subtype, and collection-year filters defining the study population.
Results: “Population coverage” reports the number and percentage of isolates
that met these filters. Figure 2 shows their distribution by host, subtype, and
year.
-->
To evaluate a classifier for each schema pair across multiple metadata groups,
we included IAV isolates collected during 2010–2025 from humans, swine, chickens,
and ducks and classified as H1N1, H3N2, or H5N1 (see Fig. 2). We counted each
distinct isolate once.

<!-- Epidemiological context for including only H3N2, H1N1, H5N1. -->
H1N1 and H3N2 circulate seasonally in humans, and both subtypes
also circulate in swine [@cdc-flu-types; @aphis-swine-influenza].
H5N1 has caused recurrent outbreaks in poultry [@who-avian-influenza].


### Protein Sequence Alignment and Per-Site Codon Features

<!--
Why we align the translated proteins before comparing codons.
Status: Done.
-->
We applied the host, HN subtype, and collection-year filters before alignment
(see Section #). For each protein, we aligned the amino acid sequences encoded
by the complete CDSs to estimate which positions correspond across isolates. We
used this alignment to place codons from corresponding positions in the same
feature column. Even in two amino acid sequences of equal length, residues at
the same position before alignment may fall in different alignment columns.

<!--
Which CDS records were retained for each protein, and how was the final protein
alignment obtained?
TODO:
- Consider creating a flowchart with the following steps:
1. Choose one protein to illustrate the workflow. Start with isolates that
    passed the population filters.
2. Select complete CDS records for that protein. Count each distinct CDS sequence
    once when calculating percentages. The observation that some proteins have
    several common CDS lengths belongs in Results.
3. Retain CDS lengths found in more than 2% of that protein’s unique complete
    CDS sequences. The comment currently says “at least 2%.” A length at exactly
    2% is excluded.
4. Align the distinct amino acid sequences encoded by the retained CDSs. A gap
    pattern is the set of columns in which an aligned protein sequence has a gap.
    Several distinct CDSs can encode proteins with the same gap pattern.
5. Retain gap patterns found in more than 2% of the unique CDS sequences that
    passed step 3. This denominator matters because the length filter has already
    been applied.
6. If any gap patterns were dropped, realign the remaining protein sequences.
    Otherwise, the alignment from step 4 is final.
7. Place the original codons in the feature columns using the final protein
    alignment. Show the stop codon and distinguish an empty position before it
    (GAP) from one after it (AFTER_STOP).
-->
For each protein, we first retained CDS lengths found in more than 2% of its
unique complete CDS sequences (Fig. X). We aligned the distinct amino acid
sequences encoded by those CDSs using MAFFT. A *gap pattern* is the set of
columns in which an aligned protein sequence has a gap. We retained gap
patterns found in more than 2% of the unique CDS sequences that passed the
length filter. If any patterns were excluded, we realigned the remaining
protein sequences to obtain the final alignment.

<!--
Converting sequences into features.
[Alignment retention rule](../docs/results/2026-11-09_protein_alignment.md#method)
-->
Each column of the final protein alignment defined one per-site codon feature.
For each retained record with a residue in that column, the feature value was
the original codon encoding the residue. Two records could therefore have the
same amino acid at a corresponding position but different codon values. We added
one column after the final alignment column to accommodate terminal stop codons.
Empty positions before a record’s stop codon were coded as `GAP` and those
after it as `AFTER_STOP`.

<img src="figs/fig_cds_to_codon_features/cds-to-codon-features-flowchart-chatgpt.png" width="700" alt="Flowchart showing how complete CDS records are filtered, their protein translations aligned, and the original codons placed in feature columns.">

**Figure X. From complete CDS sequences to codon features for one protein.**

- [supp] Worked example mapping an aligned protein back to its codons. Show
  an internal gap (`GAP`), the stop codon itself, and a column after the stop
  (`AFTER_STOP`). [Feature definitions](../docs/methods/glossary.md#per-site-features)


### Dataset Construction for a Schema Pair

<!--
...
-->
We built a dataset for each schema pair using the records retained for its
two proteins. For PB1-HA, an isolate was eligible if both its PB1 and HA CDS
records were retained in their respective final alignments.

[Fig] The flowchart shows the Task 2 build for one schema pair, using PB1-HA
as the example. Split counts are for one fold.

- Instead of "Select positives with "Hopcroft–Karp" consider "Reduce total
  positives with Hopcroft–Karp". This is will allow to say "HK reduction"
  instead "HK selection".
- [supp] Dataset construction counts for all 28 schema pairs, from eligible
  isolates through positives in folds.

```text
[1] Build the *negative blocker* from the whole corpus (co-occurrence set)
    Input:  X,XXX corpus isolates
    Action: collect the distinct nt_cds pair keys observed in the same isolate
    Output: X,XXX distinct observed pairs; used in [8] and [9]

[2] Filter the *population*
    Input:  X,XXX corpus isolates
    Action: keep Human, Swine, Chicken and Duck isolates with HN subtype
            H1N1, H3N2 or H5N1 and year from 2010 through 2025
    Output: X,XXX isolates (in the Task 2 population)
              ↓
[3] Identify *eligible* isolates for PB1-HA
    Input:  X,XXX isolates (in the Task 2 population)
    Action: keep an isolate if its PB1 and HA CDS records were both retained
            in their respective final alignments
    Output: X,XXX eligible isolates
              ↓
[4] *Deduplicate* positives
    Input:  X,XXX eligible isolates
    Action: keep one row per nt_cds pair key
    Output: X,XXX unique positive pairs
              ↓
[5] Select positives with *Hopcroft–Karp* (HK)
    Input:  X,XXX unique positive pairs
    Action: select the largest set that uses each CDS sequence at most
            once per slot
    Output: X,XXX HK-selected positives
              ↓
[6] Apply the *metadata group minimum* (population coverage)
    Input:  X,XXX HK-selected positives for the schema pair
    Action: count positives in each exact host/subtype/year group.
            Drop any group with fewer than 20 positives.
    Output: X,XXX positives kept
              ↓
[7] Make five *CV folds*
    Input:  X,XXX positives kept
    Action: assign each positive to one test fold. In each fold, split
            the remaining positives into training and validation. Stratify
            both assignments by metadata group.
    Output: train/val/test = XXX/XXX/XXX positives before the feasibility check
              ↓
[8] Check split *feasibility*
    Input:  split positives from [7] and distinct observed pairs from [1]
    Action: check whether each group can supply the matched negatives
            described in [9] in every split. If any split fails, exclude
            that group from all three splits of all five folds for this
            schema pair. Other positives keep their split assignments.
    Output: train/val/test = XXX/XXX/XXX positives after the feasibility check
              ↓
[9] Draw negatives
    Input:  split positives from [8] and distinct observed pairs from [1]
    Action: within each split and metadata group, draw one negative per
            positive. Use each selected sequence once per slot among the
            negatives and exclude every pair observed in [1].
    Output: train/val/test = XXX/XXX/XXX negatives
              ↓
[10] Combine negatives and positives
     Input:  split positives from [8] and split negatives from [9]
     Action: combine and assign labels 0 to negatives and 1 to positives
     Output: train/val/test = XXX/XXX/XXX pairs
```

- Text that describes the flowchart steps, including all the relevant
terminology (eg, population, eligible isolate, group-based stratification).
See relevant text in:
  - "Dataset build steps" in paper plan v1
  - "Dataset construction and size" paper plan v2


### A single metadata group dataset derived from the Task 2 population Task 2

- Para 1. Describe the objective.
  - On the same Human/H3N2/2024 test pairs, how does performance change when
    training and validation are restricted to that metadata group?
  - How much do test scores and individual predictions vary when only the
    training negatives are redrawn?
- Para 2. Describe the process of extracting the Human/H3N2/2024 group Task 2
  dataset.


### Model Training and Evaluation

<!-- Model inputs and the fitting rule shared by both populations. -->
For each of the 28 schema pairs, we concatenated the aligned per-site codon features
from slots A and B (Fig. 1c). In each of the five cross-validation folds, we fitted
one multi-group and one single-group LightGBM classifier with the same settings.
Each fit used its own validation split for early stopping. We monitored validation
AUC-ROC with a patience of 50 boosting rounds and a maximum of 5,000 rounds.
The [supplementary table](#lightgbm-settings) lists the other model settings.

<!-- Held-out test scores and the paired comparison within Human/H3N2/2024. -->
We used a fixed probability threshold of 0.5 to assign predicted labels.
For each schema pair, we report the mean and sample standard deviation of the five
test-fold scores. The multi-group evaluation includes all retained metadata groups.
For the comparison within Human/H3N2/2024, both models scored the same test pairs
in each fold. We subtracted the multi-group score from the single-group score in
each fold, then summarized the five paired differences by their mean and sample
standard deviation.



## Results

### Population Coverage

<!--
Size of the study population after the metadata filters.
The denominator counts distinct assembly_id values in protein_final.parquet.
An isolate with several protein records is counted once.
[Population count record](../results/flu/July_2025/population_counts/Chicken+Duck+Human+Swine-H1N1+H3N2+H5N1-yr2010-2025/population_counts_manifest.json)
-->
The July 2025 collection contained protein sequences from 108,530 distinct IAV
isolates. Of these, 60,751 (56.0%) met the host, HN subtype, and collection-year
filters.

<!--
Host–subtype coverage and the metadata group minimum.
[Population coverage in paper plan v2](../docs/plans/2026-11-24_paper_plan_v2.md#population-and-labels)
-->
Across all years, human H3N2 was the largest host–subtype combination with
29,467 isolates (Fig. 2a). Four combinations were sparse, with only 2 chicken
H1N1, 17 chicken H3N2, 37 human H5N1, and 16 swine H5N1 isolates. For each of
these four combinations, no collection year reached the metadata group minimum
of 20 HK-selected positives for any schema pair.

<!--
Variation in annual isolate counts and partial coverage of 2025.
[Counts underlying Fig 2](../results/flu/July_2025/population_counts/Chicken+Duck+Human+Swine-H1N1+H3N2+H5N1-yr2010-2025/isolate_counts.csv)
TODO: add comment of low count in 2019-2020 due to covid.
-->
The largest annual count was 11,108 isolates in 2024.
Panels Fig. 3{b,c} show the same annual totals, grouped by HN subtype in
Fig. 2b and by host in Fig. 2c. The July 2025 release covers only part of 2025.

<table>
  <tr>
  <td rowspan="2" valign="middle"><strong>(a)</strong><br><img src="figs/fig_population_coverage/host_by_subtype.png" width="400" alt="Isolate counts by host and HN subtype, pooled across years"></td>
  <td><strong>(b)</strong><br><img src="figs/fig_population_coverage/year_by_subtype.png" width="500" alt="Annual isolate counts stacked by HN subtype"></td>
  </tr>
  <tr>
  <td><strong>(c)</strong><br><img src="figs/fig_population_coverage/year_by_host.png" width="500" alt="Annual isolate counts stacked by host"></td>
  </tr>
</table>

**Figure 2. Study population by host, HN subtype, and collection year.**
**(a)** Isolate counts by host and HN subtype, pooled across 2010–2025.
**(b, c)** Annual counts for the same isolates, grouped by HN subtype and host,
respectively. Counts follow metadata filtering and precede CDS completeness
checks, schema-pair eligibility, and sequence deduplication. The final bar in
each year plot covers only part of 2025 because the source is the July 2025 release.

<!--
<img src="../docs/results/figs/2026-11-12_full_population_isolates_per_year.png" width="600" alt="Study population isolates by collection year, 2010–2025">
-->


### CDS Lengths and Protein Alignment

<!--
How much CDS length varied before filtering and how many isolates with a
complete CDS for each protein were retained.
How to present it: report the range here and give all eight proteins in the
supplementary table.
[Study-population counts](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
-->
Within the study population, the number of distinct complete CDS lengths ranged
from 2 for NP and M1 to 18 for PB2 and PB1. For each of the eight proteins, the
length and gap-pattern filters retained more than 97% of the isolates with a
complete CDS for that protein. Retention was lowest for NS1, with 59,059 of
60,654 isolates retained (97.37%). The [supplementary table](#cds-lengths-and-retention-by-protein)
gives the counts for all eight proteins.

<!--
Equal CDS lengths can yield different gap patterns, and records of different
CDS lengths can share corresponding positions.
How to present it: illustrate the first finding with one alignment excerpt and
use NS1 as the example of the second finding.
[Alignment findings](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
-->
For both HA and NA, some amino acid sequences encoded by CDSs of equal length
had gaps in different alignment columns. Thus, the same position in two
unaligned sequences could correspond to different positions in the alignment.
For NS1, the final alignment retained records with CDS lengths of both 660 and
693 nucleotides. The proteins encoded by the shorter CDSs had gaps only at the
end of the alignment, so the shared portion could be represented by the same
codon feature columns.

[`Figure placeholder`] Show two short excerpts from the final HA or NA alignment.
Choose two records with the same CDS length and mark the columns where their
gap patterns differ.


### Performance across hosts, subtypes, and years <!-- Task 2 -->
- [Table] Dataset sizes and whole-population scores per schema pair. PB1-HA has five completed folds.
- [Fig] F1 macro matrix across schema pairs and a breakdown by metadata group with test counts.


### Multi-group and single-group models on Human/H3N2/2024 <!-- Task 1A -->
- [Table] Task 1A scores and paired differences on the same Human/H3N2/2024 test pairs in each fold.
- [Table or supplementary figure] Task 1B sensitivity to the training-negative draw within a fold.


### Sensitivity to the training-negative draw <!-- Task 1B -->
- ...
- ...


### Predicting future years.
TBD.


### [Optional or Supp] Feature importance

- Gain, SHAP and permutation importance (`plot_site_importance.py`)
- Shuffle and refit: shuffle the top-N gain-ranked sites in train, val and test, retrain, and
  report the share of above-chance AUC-ROC lost (`plot_site_shuffle_refit.py`).



## Discussion

Explain what the results mean and why they matter to a reader outside our field.

### Main finding across the Task 2 population
Return to the question in the Intro: how well did each classifier distinguish
observed same-isolate pairs from generated pairs unobserved in the corpus?
Discuss how performance varied by schema pair and what the scores within
individual metadata groups add to the whole-population scores.

### Performance within Human/H3N2/2024 (Task 1)
Discuss why it matters that the multi-group model had higher mean F1 macro for
most schema pairs when both models scored the same Human/H3N2/2024 test pairs.
Once the Task 1B results are available, describe how much the single-group
model’s scores and individual predictions varied when only its training negatives
were redrawn.

### Findings in context
<!-- - Here we can go into more detail that we avoided putting in the Intro.
- Compare our results with other people's results (if applicable)
- Do our results confirm other's results or contrast it? -->

First, check whether studies of metagenomic binning in IAV or other
segmented viruses have addressed whether segments came from the same genome.
Use comparable studies to discuss how their questions and results relate to
ours, or draw on binning studies in bacteria and other organisms for context
if the search finds no direct comparison.

### Strengths and limitations
<!-- Explain which comparisons the study design supports and where uncertainty remains. -->

**Meaning of a negative label.** Further emphasize that a generated negative
is a pair unobserved in the corpus. Its biological compatibility remains unknown.

**Population coverage.** Performance outside the study population remains
untested, including for H1N2 in swine and H9N2 in poultry
[@aphis-swine-influenza; @who-avian-influenza].

**What the comparisons establish.** Explain how matching negatives makes the
two endpoints agree on host, subtype and year for both labels. In Task 1A,
identical test pairs allow a direct comparison, while the size and composition
of the training and validation sets change together.

**Scope of the proof of concept.** Discuss what the study establishes for separate
classifiers trained on aligned per-site codons. Leave open whether one classifier
could serve all schema pairs and how scores would change with another sequence
representation, such as k-mers.

### What’s next
Explain what remains unknown about performance in later years and how the planned
Task 3 evaluation addresses that question.



## Conclusion
<!-- - Restate our main findings
- Give a final take-home message -->

Close with what the study shows about using two coding sequences to recognize
an observed same-isolate pair, and why the schema pair matters when interpreting
a score.



## Supplementary Materials

- [supp] Additional alignment examples.

### CDS lengths and retention by protein

[supp] Each row counts study isolates with a complete CDS for the indicated
protein. Distinct CDS lengths were counted before the length filter. The last
column counts isolates remaining after both the length and gap-pattern filters.

| Protein | Distinct CDS lengths | Isolates with a complete CDS | Isolates retained |
|---|---:|---:|---:|
| PB2 | 18 | 60,474 | 60,412 |
| PB1 | 18 | 56,093 | 56,040 |
| PA | 14 | 60,396 | 60,332 |
| HA | 10 | 60,282 | 59,807 |
| NP | 2 | 60,040 | 60,039 |
| NA | 16 | 59,856 | 59,129 |
| M1 | 2 | 60,566 | 60,565 |
| NS1 | 16 | 60,654 | 59,059 |

<!--
[Source for both counts and lengths](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
Supplementary material to consider: retention by metadata group and detailed
length and gap-pattern tables, including the PB2 example in the source report.
-->

### LightGBM settings

[supp] Settings shared by the multi-group and single-group models.

| Setting | Value |
|---|---:|
| Learning rate | 0.05 |
| Maximum leaves per tree | 31 |
| Minimum samples per leaf | 20 |
| Fraction of features sampled per tree | 0.25 |
| Fraction of training rows sampled each boosting round | 0.70 |
| L1 regularization | 0.1 |
| L2 regularization | 0.1 |
