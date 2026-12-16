---
bibliography: references.bib
reference-section-title: References
---

# Paper: Segment Matching 

## Notes

- For each paragraph, a short HTML comment should be added that describes the
  main idea. A `TODO` in the same comment is a work remained to be done. A
  `Results` in the comment is an associated artifact in the Results section.
- Mark proposed supplementary material with `[supp]`.
- Most of the methods and results are described in paper plans
  [v1](../docs/plans/2026-10-08_paper_plan.md) and
  [v2](../docs/plans/2026-11-24_paper_plan_v2.md)
- We can use Task 2, Task 1A, and Task 1B as working labels in the plans and
  comments paper.md so results can be traced to their source. But in the actual
  text of paper.md we'll alternative a different terminology.
- Every table in the main or supp text that lists the 28 pairs should have "#"
  and "Pair ID" columns.
- Abbreviations: Influenza A (IAV), Coding Sequence (CDS), Coding Sequences
  (CDSs), ...
- `TODO`:
  - consider simplying terminology.
    - Avoid "multi-group" model.
    - Avoid "Overall" multi-group scores. 
  - Consider combining Chicken and Duck into Avian.

## Writing style and rules

- **Favor clarity and precision.** In Methods, use short, direct sentences that
  make the procedure easy to follow. In Results and Discussion, allow longer
  sentences when they help connect related observations or ideas.
- **Use tense deliberately.** Use past tense for completed experiments and
  analyses. Use present tense for definitions, eligibility criteria, results that
  still hold, and descriptions of figures, tables, and manuscript sections.
- **Favor active voice.** Vary the subject naturally. Depending on the context,
  use "we," the model, the dataset, the analysis, or the figure as the subject.
- **Group sentences by purpose.** A paragraph can describe multiple steps or
  observations that serve a common purpose. Start a new paragraph when the
  focus shifts.
- **Make connections explicit.** When a result illustrates a methodological
  choice or supports a claim introduced earlier, help the reader recognize that
  connection.
- **Explain methodological choices where appropriate.** When the rationale for
  a choice is unclear, briefly explain it alongside the description of the
  procedure.
- **Follow the order of operations.** Introduce the flowchart before referring
  to its numbered steps. Place step references next to the corresponding
  actions. Refer to earlier or subsequent steps when doing so improves
  understanding.
- **Use terminology consistently.** Reserve "encode" for turning codons into
  features. Use "translated from" when describing the relationship between a
  protein and its CDS.

Use these writing preferences where they help the reader. Paragraph structure
can vary with the material.

- **Provide context when needed.** Introduce the question an analysis addresses
  before reporting its results. An opening such as "To assess the utility of..."
  works well when the purpose is not already obvious.
- **Clarify abstract concepts with concrete examples.** The 2023 review uses two
  drug–cancer pairs to show how the same drug can appear in training and testing
  even when the pairs are distinct.
- **Guide the reader through figures.** Point to the visual evidence for a
  finding. The 2026 paper draws attention to the darker diagonal and lighter
  off-diagonal cells in the heatmaps of within- and cross-dataset performance.
- **Explain complementary metrics together.** The 2026 paper explains how mean
  R² and its standard deviation describe predictive performance and stability
  across splits, then illustrates both with individual models.
- **Qualify general findings with revealing examples.** The 2021 paper reports
  that mNN performs best at the full training size, then shows where hGBDT
  outperforms it at smaller training sizes.
- **Use parallel phrasing when shifting perspectives.** The 2026 paper uses
  "Among the models, ..." and "Among the datasets, ..." to examine the same
  results from two perspectives.
- **Close with a synthesis when several observations support a broader
  conclusion.** Phrases such as "These observations indicate that..." or
  "These findings suggest that..." can help. Avoid repeating the same closing
  formula across paragraphs.
- **Connect findings to practical questions in Discussion.** The 2021 paper
  asks how much prediction error would decrease if the training size doubled.
  The 2023 review connects evaluation strategies to their intended applications.

Settings used throughout, unless a section says otherwise:

- **Task 2 population**:
  The population covers 4 hosts (Human, Swine, Chicken, Duck), 3 HN subtypes
  (H3N2, H1N1, H5N1), and 2010–2025. The *multi-group model* is fitted on this
  population.
- **Task 1 population**:
  The Human/H3N2/2024 pairs extracted from each Task 2 dataset, preserving
  their fold and split assignments. The *single-group model* is fitted on this
  population.
- **Features**: encoded codon features after protein sequence alignments.
- **Model**: LightGBM on the concatenated slot features `[x_A, x_B]`.
- **Negatives**: matched balanced-usage negatives (`matched_balanced_usage_negatives`),
  one per positive.
- **Metric**: F1 macro, Precision, Recall, AUC-PR, AUC-ROC, Brier.



## 1. Introduction

<!--
1) Background (known info)
2) Knowledge gap (unknown info)
3) Background to the suggested solution (known info) - 
4) Hypothesis, question, aim, purpose statement
5) Approach, plan of attack, proposed solution
-->

`Paragraph 1. Background (known info).`
- [JD] Why IAV is bad?
- [JD] What is being done to monitor IAV? -- [AP] Clarify what "monitoring"
  refers to. Whatever it covers, frame it around the need for whole-genome
  sequences. [Ask JD]
- [JD] Explain that it has 8 segments. -- [AP] Use the phrase "whole genome".
- [JD] Explain that H and N typing is done from segs 4 and 6. -- [AP] Ask JD:
  The HN label comes from segments 4 and 6. Do you mean that the other six
  segments are less sequenced or studied?
- [AP] **Message**: IAV causes recurring epidemics in humans and outbreaks in
  animals. Its whole genome is 8 segments, each encoding a major protein
  (Fig_1a). The HxNy subtype is read from segments 4 and 6, so it labels 2 of
  the 8. Sequencing advances have produced large public collections of IAV
  sequences, which makes computational analysis at whole-genome scale possible.
  - `TODO`: find relevant citations.
  - `TODO`: cite the claims on epidemics, outbreaks and collection size.
- [AP] Finish with: whole-genome analysis depends on knowing which segments
  belong to the same isolate.

`Paragraph 2. Knowledge gap (unknown info).`
- [JD] How wastewater monitoring is being done for flu?
- [JD] What can and cannot be done? -- [AP] Ask JD: Does this refer to
  wastewater specifically, meaning what wastewater sequencing can recover, such
  as assigning segments to individual isolates?
- [AP] **Message**: Whole genomes could be essential for reassortment and
  evolutionary analysis. Moreover, segments often arrive without a reliable
  link to an isolate. This happens in mixed or environmental samples such as
  wastewater, where several isolates contribute sequences to one sample, and
  in public records where segments were assembled or deposited separately. No
  established method decides whether two segments came from the same isolate.
  - `TODO`: find relevant citations.
  - `TODO`: keep wastewater as one example among several to balance it with other
    "pain points".
- [AP] Finish with: this leaves the pairing question open. Given two segments,
  did they come from the same isolate?

`Paragraph 3.`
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

`Paragraph 4. Proposed solution.`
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
    <td valign="top"><img src="figs/fig_study_overview/fig_1a_iav_genome.svg" width="425" alt="Panel a. The eight IAV genome segments and their representative proteins"></td>
    <td valign="top"><img src="figs/fig_study_overview/fig_1b_source_dataset.svg" width="300" alt="Panel b. The contents of one isolate record in the GTO collection"></td>
    <td valign="top"><img src="figs/fig_study_overview/fig_1c_scoring_one_pair.svg" width="300" alt="Panel c. How the classifier scores a pair of coding sequences"></td>
  </tr>
</table>


**Figure 1. IAV genome organization, source data, and prediction task.**
**(a)** The eight genome segments and the protein selected to represent each one.
**(b)** One isolate record from the collection of approximately 108,000 Genome
Typed Object (GTO) files, showing contig sequences, protein sequences, quality
information, and metadata.
**(c)** For each schema pair, a LightGBM classifier uses aligned codon features
from the two coding sequences to predict the probability of an observed
same-isolate pair.



## 2. Methods

### 2.1. Source Data and Study Population

<!--
The unit here is the isolate. The metadata fields Host, HN subtype, and
collection year, define the study population.
-->

<!--
Source of the July 2025 GTO collection and what one isolate record contains.
Describes how CDSs were derived from the contigs.
TODO:
  * (awaiting details from Jim): Describe how the July 2025 GTO collection
    was assembled and curated, and add the source Jim recommends citing.
  * Find script that derives nt_cds from nt_ctg, and explain the process here.
-->
We used the July 2025 GTO collection. Each file represents one IAV isolate
and contains its contig sequences, protein sequences, quality information,
and isolate metadata (Fig. 1b). The coding sequences (CDSs) used in this
study were derived from the contig sequences.

<!--
Host, subtype, and collection-year filters define the study population.
Results: “Population coverage” reports the number and percentage of isolates
that met these filters. Figure 2 shows the distribution by host, subtype, and
year.
-->
We included IAV isolates collected from humans, swine, chickens, and ducks
during 2010–2025. We restricted the analysis to three HN subtypes (H1N1, H3N2,
and H5N1) and counted each distinct isolate once (Fig. 2).

<!-- Epidemiological context for including the specific hosts and subtypes. -->
This population allowed us to evaluate each schema-pair classifier across
metadata groups spanning mammalian and avian hosts. H3N2 and H1N1 are the two
seasonal human IAV subtypes, and both also circulate in swine [@cdc-flu-types;
@aphis-swine-influenza]. H5N1 is associated with recurrent outbreaks in poultry
[@who-avian-influenza].


<a id="sec-protein-alignment"></a>

### 2.2. Protein Sequence Alignment and Codon Features

<!--
Explain why we align protein sequences before encoding codon features. Alignment
places codons from corresponding amino acid positions in the same feature columns
and lets us retain variats of several common lengths in a shared feature
representation.
Results/TODO:
  * Show alignment and retention examples. Probably "CDS Lengths and Protein Alignment".
-->
We applied the host, HN subtype, and collection-year filters before alignment
(see Section #). For each protein, we aligned the amino acid sequences translated
from complete CDSs to identify corresponding positions across isolates.
Even when two amino acid sequences have the same length, residues at the same
position in the unaligned sequences may fall in different alignment columns.
We used amino acid alignment to place codons from corresponding positions in the
same feature column (further discussed in Section #). Alignment also allows to
retain variants of several common lengths.

<!--
The process of going from CDS records to the final set of set of CDS for a given
protein. This includes dropping rare lengths seqs, alignment, dropping rare gap
patterns, and final re-alignment (if needed).
Flowchart steps:
1. Choose one protein to illustrate the workflow. Start with isolates that
    passed the population filters.
2. Select complete CDS records for that protein. Count each distinct CDS sequence
    once when calculating percentages. The observation that some proteins have
    several common CDS lengths belongs in Results.
3. Retain CDS lengths found in more than 2% of that protein’s unique complete
    CDS sequences. The comment currently says “at least 2%.” A length at exactly
    2% is excluded.
4. Align the distinct amino acid sequences translated from the retained CDSs. A gap
    pattern is the set of columns in which an aligned protein sequence has a gap.
    Several distinct CDSs can translate to proteins with the same gap pattern.
5. Retain gap patterns found in more than 2% of the unique CDS sequences that
    passed step 3. This denominator matters because the length filter has already
    been applied.
6. If any gap patterns were dropped, realign the remaining protein sequences.
    Otherwise, the alignment from step 4 is final.
7. Place the original codons in the feature columns using the final protein
    alignment. Show the stop codon and distinguish an empty position before it
    (GAP) from one after it (AFTER_STOP).
Results/TODO:
  * Update the last block in Fig X. should say "Codon features for all records of the given protein".
  * This section would benefit from a corresponding artifact in Results or Supp.
-->
For each protein, we selected CDS records for codon encoding using two filters,
one based on CDS length and one based on gap patterns in the protein alignment
(Fig. X). For each protein, we first retained CDS lengths found in more than 2%
of its unique complete CDS sequences. We used MAFFT to align the distinct amino
acid sequences translated from those CDSs. Within each protein alignment, we
grouped sequences by their *gap pattern*, defined as the set of columns in which
a sequence has a gap. If all sequences aligned without gaps, we counted this
scenario as one pattern. We retained gap patterns found in more than 2% of the
unique CDS sequences that passed the length filter. If any patterns were
excluded, we realigned the remaining protein sequences to obtain the final
alignment.

<!--
Converting sequences into features.
[Alignment retention rule](../docs/results/2026-11-09_protein_alignment.md#method)
-->
Each column of the final protein alignment defined one codon feature.
For each retained record, we placed the original codon for each residue in the
corresponding alignment column. Two records could therefore have the
same amino acid at a corresponding position but different codon values. We added
one column after the final alignment column to accommodate terminal stop codons.
Empty positions before a record’s stop codon were coded as `GAP` and those
after it as `AFTER_STOP`.
See section S# for an illustrated example of protein alignment and codon encoding
(`TODO`).

<img src="figs/fig_cds_to_codon_features/cds-to-codon-features-flowchart-chatgpt.png" width="700" alt="Flowchart showing how complete CDS records are filtered, their protein translations aligned, and the original codons placed in feature columns.">

**Figure X. A flowchart showing the process of selecting complete CDS records
for one protein and placing their original codons in the corresponding alignment
columns.**


### 2.3. Dataset Construction for a Schema Pair

<!--
The unit of focus here is a schema pair (rather than a protein or a segment).
-->

<!-- Schema pair definition and use of pairs observed in the whole corpus. -->
We built one dataset for each schema pair. A *schema pair* specifies the protein
represented in each of two CDS slots. In the case of PB1–HA, PB1 occupies slot
A and HA occupies slot B. The flowchart in [Fig. Y](#fig-dataset-build) describes
this process. First (step 1), we listed all PB1–HA CDS pairs observed together in
any isolate in the source corpus. Only pairs absent from this list were allowed
as negatives. We applied this rule in the feasibility check (step 8) and the
matched negative draw (step 9), both described below.

<!-- Isolate eligibility, deduplication, and positive pair selection. -->
Then, we filtered the study population by host, HN subtype, and collection year
and identified eligible isolates for the schema pair (steps 2 and 3).
For PB1–HA, an isolate is eligible if both its PB1 and HA CDS records passed
their respective length and gap-pattern filters (see Section XX).
The two CDSs from each eligible isolate formed a positive pair. When
multiple isolates contributed the same pair of nucleotide sequences, we kept
the first occurrence in the input and used that isolate’s metadata for the pair
(step 4). We used Hopcroft–Karp (HK) matching to select the largest set of
distinct positive pairs in which each CDS occurred at most once in its
respective slot (step 5).

<!-- Minimum metadata group size and stratified fold and split assignments. -->
A *metadata group* corresponds to one combination of host, HN subtype, and
collection year. Before assigning folds, we kept metadata groups with at least
20 HK-selected positives for that schema pair (step 6). We assigned each positive
to one of five test folds (step 7). Within each fold, we divided the remaining
positives into training and validation splits. We stratified both assignments by
metadata group.

<!--
Feasibility check, matched negatives, and assembly of the final splits.
Results/TODO:
  * Report groups dropped due to step 8. Probably "Dataset Sizes across Schema Pairs".
-->
We checked whether each metadata group could supply a full set of matched
negatives in every split (step 8). If a group failed this check in even one
split, we removed it from all splits of all five folds for that schema pair.
The other groups kept their assignments. We then drew a full set of matched
negatives within each retained group and split (step 9). A full set contains
one negative per positive. Each CDS used in a positive appears exactly once
among the negatives in the same slot, and every negative pair must be absent
from the list in step 1. We combined the positives and negatives in each split
(step 10).

<!-- How to read the dataset build figure.
TODO: Once the design and results are finalized, choose a schema pair and
illustrate the intermediate results starting from eligible isolates to labeled
pairs in one fold. Show which sequences are paired.
The editable pptx slide and PNG are in figs/fig_dataset_build/. The flowchart
step descriptions are in prompts.md. Recheck the in-text step references if the
numbering changes. Revisit the wording “HK selection” versus “HK reduction”.
-->
<figure id="fig-dataset-build">
  <img src="figs/fig_dataset_build/workflow.png" width="800" alt="PB1-HA example showing how eligible isolates contribute positive pairs and how the training, validation, and test splits receive matched negatives.">
  <figcaption><strong>Figure Y. A flowchart showing how a dataset is built for one schema pair.</strong> PB1-HA is the example. Split counts refer to one fold.</figcaption>
</figure>

<!-- Source: “Dataset construction and size” in paper plan v2. -->


### 2.4. Model Training and Evaluation

<!-- Model inputs and fitting. -->
For each CDS pair, we concatenated the aligned codon features from slots A and B
(Fig. 1c). LightGBM treated each codon feature column as categorical. For each
of the 28 schema pairs, we fitted one multi-group and one single-group classifier
in each of the five cross-validation folds. Both classifiers used the same model
settings, listed in the [supplementary table](#supp-lightgbm-settings). Each fit used
its own validation split for early stopping. We monitored AUC-ROC on that split.
We capped training at 5,000 boosting rounds and set early stopping to allow 50
rounds without improvement.

<!-- Test metrics and classification threshold. -->
We labeled a pair as positive when its predicted probability exceeded the
threshold of 0.5. We used these labels to calculate F1 macro, precision, and
recall. Precision and recall refer to the positive class. We used the predicted
probabilities to calculate AUC-ROC, AUC-PR, and the Brier score.

<!--
Test score aggregation and paired model comparison.
Results/TODO:
  * Revise this paragraph once I know how I'll present the results.
  * Consider moving the details of how single-group and multi-group are compared to Results.
-->
We calculated test scores separately for each schema pair and fold. For each
host × HN subtype combination, we pooled its test predictions and labels across
collection years within the fold. For the overall multi-group scores, we used
test predictions and labels from all retained metadata groups in the fold. We
report the mean and sample standard deviation across the five folds for each
cross-validation analysis. For the paired comparison, both models scored the same
Human/H3N2/2024 test pairs in each fold. We subtracted the single-group score
from the multi-group score within each fold and summarized the five paired
differences by their mean and sample standard deviation.


### 2.5. Analysis of Human H3N2 in 2024

<!--
Why we selected Human/H3N2/2024 and what the derived datasets let us evaluate.

1. Measure performance within one metadata group. For each schema pair, how well
   does a classifier perform when training, validation, and testing all use
   Human/H3N2/2024? Host, HN subtype, and collection year are constant throughout
   this analysis.
2. How the inclusion of multiple groups affect per-group performance? The
   comparison is between the single-group and multi-group models on the same
   Human/H3N2/2024 test pairs. Both training-set size and group composition change,
   and validation also expands because it determines early stopping.
3. Derive the datasets to make the comparison interpretable. An independent build
   can select different positives, draw different negatives, and assign different
   folds. Extracting the group preserves the actual pairs, labels, and split
   assignments, so each model scores exactly the same examples. Extraction design
   (docs/plans/2026-11-24_paper_plan_v2.md:133)
4. Measure sensitivity to the choice of training negatives. The observed positives
   are fixed, but more than one matched negative assignment is possible. The derived
   datasets provide the basis for asking how much test scores and individual
   predictions vary across training-negative draws. This is the separate Task 1B
   objective. Current plan, Tasks 1A and 1B (docs/plans/2026-11-24_paper_plan_v2.md:12)
-->

The datasets described in the previous section span multiple hosts, HN subtypes,
and collection years. For the single-group analysis, we selected Human/H3N2/2024,
the largest metadata group by isolate count in the study population, to ask how
well each classifier performed when trained and evaluated within one group. We
also asked whether including other groups in training and validation changed
performance on the same Human/H3N2/2024 test pairs. The smaller datasets make
it practical to examine how much test scores and individual predictions vary
when only the training negatives are redrawn.

<!--
Extracts single-group pairs from the existing folds and preserving their labels
and split assignments.
Results: The paired model performance table reports the shared test-pair counts.
-->
For each schema pair, we extracted the Human/H3N2/2024 positives and matched
negatives from the training, validation, and test splits of each of the five
folds. Each pair kept its original label, fold, and split assignment.

<!-- 
Training and validation data for each model and the test pairs they share.
Results: Figure 7 shows the paired AUC-PR comparison.
-->
Within each fold, the single-group model used only Human/H3N2/2024 pairs for
training and validation. The multi-group model used those same pairs plus pairs
from the other retained metadata groups. We evaluated both models on the same
Human/H3N2/2024 test pairs.


### 2.6. Sensitivity to the Choice of Training Negatives


### 2.7. Temporal Evaluation

<!--
Task 3. Generalization to collection years excluded from training and validation.
TODO: Retain only the evaluations included in the final analysis.
-->
The temporal evaluation addresses how well the classifiers distinguish
observed pairs from matched negatives in collection years excluded from
training and validation. We distinguish two types of temporal evaluation
based on the chronological order of the training and test periods. In
*temporal extrapolation*, all test years follow the last training year. In
*temporal interpolation*, the test years fall between two training periods.

<!-- Dataset construction and collection years for each split. -->
[Describe which steps in the dataset construction process shown in
[Fig. Y](#fig-dataset-build) applied to the entire study population and which
depended on the temporal split.] For temporal extrapolation, we used [years]
for training, [years] for validation, and [later years] for testing. For
temporal interpolation, we used [two periods] for training, [years] for
validation, and [intervening years] for testing.

<!--
Test scores for a single temporal holdout.
TODO: Confirm the metrics and how the combined score was calculated.
Results: Temporal Evaluation and the supplementary performance table.
-->
Each temporal evaluation uses a single test set. For each schema pair, we
report AUC-PR for each test year and for all test years combined.
[Describe how the combined score was calculated.] A single holdout yields
one score per schema pair for each period, so there is no fold-to-fold
standard deviation.


## 3. Results

### 3.1. Population Coverage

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
Both panels show the same annual totals, grouped by HN subtype in Fig. 2b and
by host in Fig. 2c. The July 2025 release covers only part of 2025.

<!-- Figure 2a report: ../results/flu/July_2025/runs/population_heatmap_greens_20261211_094612/report_info.json -->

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


### 3.2. CDS Lengths and Protein Alignment

<!--
Doc [Protein alignment](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
contains all the alignment analysis and results. It should be used to to get
tables/figures/numbers for this Results section.
-->

<!--
How much CDS length varied before filtering and how many isolates with a
complete CDS for each protein were retained.
[Study-population counts](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
-->
Within the study population, the number of distinct complete CDS lengths ranges
from 2 for NP and M1 to 18 for PB2 and PB1. For each of the eight proteins,
more than 97% of isolates with a complete CDS pass the CDS length and protein
gap-pattern filters described in [Section "Protein Sequence Alignment and Codon Features"](#sec-protein-alignment). Retention is lowest for NS1 at 97.37%
([Table 1](#cds-lengths-and-retention-by-protein)). The CDS length filter
accounts for most isolate exclusions for each protein.

<a id="cds-lengths-and-retention-by-protein"></a>

**Table 1. CDS lengths and isolate retention by segment.** The table gives the
number of distinct CDS lengths before filtering. “Isolates retained” counts
isolates whose complete CDS passes both the CDS length and protein gap-pattern
filters. The retention percentage uses all isolates with a complete CDS for
that protein as the denominator.

| Segment | Protein | Distinct CDS lengths | Isolates with a complete CDS | Isolates retained | Isolates retained % |
|---:|---|---:|---:|---:|---:|
| 1 | PB2 | 18 | 60,474 | 60,412 | 99.90% |
| 2 | PB1 | 18 | 56,093 | 56,040 | 99.91% |
| 3 | PA | 14 | 60,396 | 60,332 | 99.89% |
| 4 | HA | 10 | 60,282 | 59,807 | 99.21% |
| 5 | NP | 2 | 60,040 | 60,039 | >99.99% |
| 6 | NA | 16 | 59,856 | 59,129 | 98.79% |
| 7 | M1 | 2 | 60,566 | 60,565 | >99.99% |
| 8 | NS1 | 16 | 60,654 | 59,059 | 97.37% |

<!--
Equal CDS lengths can yield different gap patterns, and records of different
CDS lengths can share corresponding positions.
[Alignment findings](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
-->
In [Section "Protein Sequence Alignment and Codon Features"](#sec-protein-alignment)
we discuss two reasons for aligning proteins before building codon features.
The study data show how protein alignment identifies corresponding positions
and lets us retain sequences of different lengths in the same set of feature
columns ([Fig. 3](#fig-alignment-excerpts)). For both HA and NA, amino acid
sequences translated from CDSs of equal length can have gaps in
different alignment columns, as illustrated for HA in
[Fig. 3A](#fig-alignment-excerpts). Residues at the same position in two
unaligned sequences can fall in different alignment columns. For NS1, the final
alignment includes records with CDS lengths of 660 and 693 nucleotides. The
amino acid sequences translated from the shorter CDSs have gaps only at the end
of the alignment, so the shared portion uses the same codon feature columns
([Fig. 3B](#fig-alignment-excerpts)).

<!-- Figure report: ../results/flu/July_2025/runs/alignment_excerpt_figure_20261210_183419/report_info.json -->

<figure id="fig-alignment-excerpts">
  <img src="figs/fig_alignment_excerpts/alignment_excerpts.png" style="width: 700; height: auto;" alt="Two examples of protein alignments and the corresponding codon features. In HA, equal-length H3N2 and H1N1 proteins have internal gaps in different columns. In NS1, the shorter protein has trailing gaps, and the codon features place the stops in different columns.">
  <figcaption><strong>Figure 3. Protein alignment and codon features for HA and NS1.</strong>
  <strong>(A)</strong> Equal-length HA proteins have internal gaps in different
  columns, encoded as <code>GAP</code>. Across the study population, the
  H3- and H1-dominated patterns account for 52.82% and 42.48% of unique HA CDSs
  entering the gap-pattern filter, respectively.
  <strong>(B)</strong> The shorter NS1 form has trailing gaps. The 219- and
  230-residue forms account for 47.54% and 52.46% of retained unique NS1 CDSs,
  respectively, across the study population. The shorter form's stop occupies
  feature column 220, followed by <code>AFTER_STOP</code>. The longer form's
  stop occupies the added feature column 231, to the right of the dashed line.
  Darker blue marks a larger fraction of the six rows carrying the most common
  residue in a column, with gaps included in the denominator. Each feature strip
  shows the categories shared by the three rows above it. The stop codon shown
  is from a representative CDS.</figcaption>
</figure>


### 3.3. Dataset Sizes across Schema Pairs

<!-- Dataset sizes and the effect of the split feasibility check. -->
We built datasets for all 28 schema pairs. The number of distinct positives
across the five test folds ranges from 8,964 for M1-NS1 to 28,435 for PB2-PA.
The totals in [Fig. 4a](#fig-overall-auc-pr-matrix) are twice these counts
because the training, validation, and test sets in each fold together contain
all distinct positives and an equal number of matched negatives.
After applying the metadata group minimum, only two schema pairs lost a group
at the split feasibility check. PB1-NP lost Duck/H1N1/2012 and NP-M1 lost
Duck/H1N1/2014. Each exclusion removed 20 positives. The
[supplementary table](#supp-dataset-construction-counts) shows the counts at each
stage.


### 3.4. Classification Performance across Schema Pairs

<!-- AUC-PR summarizes ranking performance across decision thresholds. -->
We use AUC-PR as our primary measure of how well the classifiers rank observed
pairs above matched negatives. Throughout this study, AUC-PR refers to average
precision, which we computed with scikit-learn’s `average_precision_score`.
AUC-PR summarizes precision across recall levels as the decision threshold
varies. This is particularly useful when the relative costs of false
positives and false negatives depend on the application.

<!--
Overall multi-group AUC-PR across schema pairs.
Source: ../docs/plans/2026-11-24_paper_plan_v2.md, “Performance per schema pair”.
-->
Across the 28 schema pairs, mean overall test AUC-PR ranges from 0.804 for
M1-NS1 to 0.895 for PB2-PB1 ([Fig. 4b](#fig-overall-auc-pr-matrix)).
The 13 schema pairs involving M1 or NS1 occupy the bottom two rows of the
matrix. All 13 have lower mean AUC-PR than the other 15 schema pairs
(0.804–0.843 and 0.862–0.895, respectively). They also have the smallest
datasets ([Fig. 4a](#fig-overall-auc-pr-matrix)) and the fewest test pairs
([supplementary count table](#supp-test-pair-counts)).

<!-- How the same 13 schema pairs compare on the other four performance metrics. -->
The same 13 schema pairs have higher mean Brier scores, indicating larger
mean squared differences between predicted probabilities and observed labels
([Fig. 4c](#fig-overall-auc-pr-matrix)). At the common decision threshold of
0.5, the classifiers for these pairs identify a smaller fraction of the
observed pairs (lower recall), and a smaller fraction of their positive
predictions are correct (lower precision). F1 macro, which gives equal weight
to the F1 scores of the two classes, is also lower for all 13 schema pairs
([Fig. 4d–f](#fig-overall-auc-pr-matrix)). The
[supplementary performance table](#supp-performance-by-schema-pair)
reports all six metrics, including AUC-ROC.

<!--
Class balance and the proportion of positive predictions at the 0.5 threshold.
Source: ../results/flu/July_2025/runs/test_score_plots_20261214_235433/test_scores.csv
For each schema pair, average the five fold proportions. In each balanced
test fold, the proportion predicted positive equals 0.5 × recall / precision.
-->
Recall exceeds precision in all five folds for each of the 28 schema pairs.
Across schema pairs, the difference between mean recall and mean precision
ranges from 13.7 to 16.5 percentage points
([Fig. 4e,f](#fig-overall-auc-pr-matrix)). Although positive pairs account
for 50% of each test set, the mean percentage of test pairs that the
classifiers label as positive at the 0.5 threshold ranges from 58.4% to 61.0%.

<!-- AUC-PR matrix report: ../results/flu/July_2025/runs/multigroup_auc_pr_blues_20261211_093452/report_info.json -->
<!-- Count, Brier, and F1 macro matrices: ../results/flu/July_2025/runs/schema_pair_metric_matrices_20261214_135157/report_info.json -->
<!-- Precision and recall matrices: ../results/flu/July_2025/runs/precision_recall_labels_20261214_142030/report_info.json -->

<figure id="fig-overall-auc-pr-matrix">
  <table>
    <tr>
      <td valign="top"><strong>(a)</strong><br>
      <img src="figs/fig_dataset_sizes/schema_pair_dataset_sizes.png" width="425" alt="Panel a. Lower-triangle matrix of total labeled pairs per fold for all 28 schema pairs."></td>
      <td valign="top"><strong>(b)</strong><br>
      <img src="figs/fig_multi_group_performance/auc_pr_overall_matrix.png" width="420" alt="Panel b. Lower-triangle matrix of mean overall test AUC-PR and sample standard deviation for all 28 schema pairs."></td>
      <td valign="top"><strong>(c)</strong><br>
      <img src="figs/fig_multi_group_performance/brier_overall_matrix.png" width="420" alt="Panel c. Lower-triangle matrix of mean test Brier score and sample standard deviation for all 28 schema pairs."></td>
    </tr>
    <tr>
      <td valign="top"><strong>(d)</strong><br>
      <img src="figs/fig_multi_group_performance/f1_macro_overall_matrix.png" width="420" alt="Panel d. Lower-triangle matrix of mean test F1 macro and sample standard deviation for all 28 schema pairs."></td>
      <td valign="top"><strong>(e)</strong><br>
      <img src="figs/fig_multi_group_performance/precision_overall_matrix.png" width="420" alt="Panel e. Lower-triangle matrix of mean test precision and sample standard deviation for all 28 schema pairs."></td>
      <td valign="top"><strong>(f)</strong><br>
      <img src="figs/fig_multi_group_performance/recall_overall_matrix.png" width="420" alt="Panel f. Lower-triangle matrix of mean test recall and sample standard deviation for all 28 schema pairs."></td>
    </tr>
  </table>
  <figcaption><strong>Figure 4. Dataset size and overall multi-group model performance by schema pair.</strong>
  Each cell represents one schema pair. Columns identify the protein in slot A
  and rows identify the protein in slot B.
  <strong>(a)</strong> Total number of positive and negative pairs across the
  training, validation, and test sets in one fold. Each fold has the same
  total for a given schema pair.
  <strong>(b–f)</strong> Mean ± sample standard deviation of the overall test
  scores across the five folds. Each fold includes test pairs from all retained
  metadata groups for that schema pair. <strong>(b)</strong> AUC-PR and
  <strong>(c)</strong> Brier score use the predicted probabilities.
  <strong>(d)</strong> F1 macro, <strong>(e)</strong> precision, and
  <strong>(f)</strong> recall use a decision threshold of 0.5. Precision and
  recall refer to the positive class. Darker cells indicate larger values.
  Lower Brier scores and higher values of the other metrics indicate better
  performance.</figcaption>
</figure>

<!-- Similar differences between recall and precision can accompany different error rates. -->
[Figure 5](#fig-precision-recall-analysis) compares PB2-PB1 and PB2-M1.
Mean recall exceeds mean precision by 14.0 and 14.6 percentage points,
respectively. For both schema pairs, the orange area to the right of the
0.5 threshold (false positives)
is larger than the teal area to its left (false negatives)
([Fig. 5a,b](#fig-precision-recall-analysis)). The distributions of predicted
probabilities for the two classes overlap more for PB2-M1 than for PB2-PB1,
particularly near the threshold. Both error rates are higher for PB2-M1.
The false negative rate, for example, is more than twice as high for PB2-M1
as for PB2-PB1 (10.3% and 4.8%, respectively)
([Fig. 5e,f](#fig-precision-recall-analysis)).

<!-- How precision and recall vary across thresholds in the two examples. -->
For each schema pair, the precision–recall curves largely overlap across the
five folds ([Fig. 5c,d](#fig-precision-recall-analysis)). Precision drops
sharply as recall approaches 1.0. The curves are flatter to the left of the
purple circles marking the 0.5 threshold. For PB2-PB1, precision increases
from approximately 0.81 to 0.87 as recall decreases from 0.95 to 0.80.

<!-- Figure 5 report: ../results/flu/July_2025/runs/precision_recall_analysis_20261215_175143/report_info.json -->

<figure id="fig-precision-recall-analysis">
  <img src="figs/fig_precision_recall_analysis/precision_recall_analysis.png" width="900" alt="Predicted probability distributions, precision–recall curves, and confusion matrices for PB2-PB1 and PB2-M1. At the 0.5 threshold, false positives outnumber false negatives for both schema pairs. PB2-M1 has higher error rates for both classes.">
  <figcaption><strong>Figure 5. Predicted probabilities, precision–recall curves, and confusion matrices for the PB2-PB1 and PB2-M1 multi-group models.</strong>
  Positives are CDS pairs observed in the same isolate. Negatives are matched
  pairs absent from the source corpus.
  <strong>(a, b)</strong> Each bin shows the percentage of test pairs in each
  class that fall within the indicated probability interval, averaged across
  the five folds. The vertical dashed line marks the decision threshold of 0.5.
  <strong>(c, d)</strong> Each curve represents one test fold. The purple
  circles mark precision and recall at the 0.5 threshold and largely overlap
  across folds. The horizontal dashed line marks the baseline precision of
  0.5. The annotations show the mean AUC-PR, precision, and recall across
  the five folds.
  <strong>(e, f)</strong> Rows indicate the test labels and columns indicate
  the predictions at the 0.5 threshold. We calculated percentages within
  each row for each fold and averaged them across the five folds.</figcaption>
</figure>


### 3.5. Performance by Host and HN Subtype

<!-- Overall and host × HN subtype AUC-PR across schema pairs. -->
[Figure 6](#fig-multi-group-performance) shows the mean test AUC-PR for each
host × HN subtype combination. The rightmost column shows the overall scores
from [Fig. 4b](#fig-overall-auc-pr-matrix). Across the eight combinations and
28 schema pairs, mean test AUC-PR ranges from 0.662 for PA-NP in duck H3N2
to 0.922 for PB2-PA in swine H1N1. The median AUC-PR across schema pairs is
higher for each of the four human and swine combinations (0.857–0.892) than
for any of the four chicken and duck combinations (0.747–0.826).

<!-- Test-pair representation and variation in AUC-PR across folds. -->
Depending on the schema pair, the four human and swine combinations account
for 93.6% to 95.5% of all test pairs across the five folds
([supplementary count table](#supp-test-pair-counts)).
Swine H1N1 has the highest median AUC-PR (0.892), although its median number
of test pairs is less than half that of either human combination. AUC-PR
generally varies more across folds for combinations with fewer test pairs.
For example, duck H3N2 has 46–134 test pairs per schema pair across the five
folds, compared with 5,546–25,324 for human H3N2. The median fold-to-fold SD
of AUC-PR across schema pairs is 0.130 for duck H3N2 and 0.010 for human H3N2.

<!-- Figure data: ../results/flu/July_2025/runs/multigroup_auc_pr_blues_20261211_093452/auc_pr_by_host_subtype.csv -->
<!-- Figure report: ../results/flu/July_2025/runs/multigroup_auc_pr_blues_20261211_093452/report_info.json -->

<figure id="fig-multi-group-performance">
  <img src="figs/fig_multi_group_performance/auc_pr_by_host_subtype.png" width="800" alt="Heatmap of mean test AUC-PR and sample standard deviation for 28 schema pairs across eight host and HN subtype combinations, plus an Overall column and a Median row.">
  <figcaption><strong>Figure 6. Multi-group model performance across hosts and HN subtypes.</strong>
  The host × HN subtype columns pool test pairs across collection years within
  each fold. The Overall column includes test pairs from all retained metadata
  groups for that schema pair. Each schema-pair cell shows the mean test AUC-PR
  and sample standard deviation across the five folds. The Median row shows the
  median of the 28 schema-pair means in each column. The
  <a href="#supp-test-pair-counts">supplementary count table</a>
  gives the test-pair counts for each schema-pair cell.</figcaption>
</figure>


### 3.6. Performance on Human H3N2 Test Pairs from 2024

<!-- Direction and size of the paired AUC-PR differences. -->
On the shared Human/H3N2/2024 test pairs, the multi-group model has higher mean
AUC-PR for 23 of the 28 schema pairs ([Fig. 7](#fig-paired-model-comparison)).
The median absolute difference is 0.018. The largest mean advantage is 0.098
for the multi-group model on PA-NS1.

<!-- Variation in the paired AUC-PR differences across folds. -->
The model with the higher AUC-PR varies across folds for 17 schema pairs.
For PB1-NS1, the multi-group model scores 0.039 higher on average. The
single-group model scores 0.009 higher in one fold.

<!-- Figure data: ../results/flu/July_2025/runs/paired_model_auc_pr_no_sd_20261216_105335/paired_auc_pr.csv -->

<figure id="fig-paired-model-comparison">
  <img src="figs/fig_human_h3n2_2024_comparison/paired_auc_pr.png" width="800" alt="Connected dots show mean AUC-PR for the multi-group and single-group models on the same Human/H3N2/2024 test pairs. An aligned panel shows five fold differences and their mean for each schema pair.">
  <figcaption><strong>Figure 7. Model performance on the shared Human/H3N2/2024 test pairs.</strong>
  (a) Connected dots show mean test AUC-PR across five folds for each model.
  (b) Open circles show multi-group minus single-group AUC-PR in each fold,
  and diamonds show the mean difference. The vertical line marks zero.
  The <a href="#supp-paired-comparison">supplementary performance table</a>
  reports the scores, sample standard deviations, and shared test-pair counts.</figcaption>
</figure>


### 3.7. Sensitivity to the Choice of Training Negatives <!-- Task 1B -->
- ...
- ...


### 3.8. Temporal Evaluation

<!--
Task 3. The third scientific question concerns generalization across years.
TODO: Report the extent of sequence overlap between the test set and the
training and validation sets. Retain only the evaluations reported here.
-->
The first two analyses examine performance on unseen pairs within the study
population (Figs. 4–6) and compare multi-group and single-group models on
the same test pairs ([Fig. 7](#fig-paired-model-comparison)). We next ask
how well the classifiers generalize to collection years excluded from
training and validation.

<!-- Temporal extrapolation across schema pairs and later collection years. -->
For temporal extrapolation, AUC-PR for all test years combined ranges from
[minimum] to [maximum] across the [number] schema pairs. [Summarize the
main pattern across later collection years and any notable exception.]

<!-- Temporal interpolation across schema pairs and intervening collection years. -->
For temporal interpolation, [summarize performance across schema pairs and
intervening collection years].

<!-- [supp] Test-pair counts and scores for each temporal evaluation. -->
Supplementary Table [number] reports the number of test pairs and AUC-PR
for each schema pair by test year and for all test years combined.


### 3.9. [Optional or Supp] Feature Importance

- Gain, SHAP and permutation importance (`plot_site_importance.py`)
- Shuffle and refit: shuffle the top-N gain-ranked sites in train, val and test, retrain, and
  report the share of above-chance AUC-ROC lost (`plot_site_shuffle_refit.py`).



## 4. Discussion

<!-- Explain what the results mean and why they matter to a reader outside our field. -->

### 4.1. Variation in Performance across Schema Pairs, Hosts, and Subtypes

<!-- Overall ranking performance and the limits of the comparison across schema pairs. -->
Across all 28 schema pairs, the multi-group classifiers generally rank
observed pairs above matched negatives ([Fig. 4b](#fig-overall-auc-pr-matrix)).
The 13 schema pairs involving M1 or NS1 have both the lowest AUC-PR scores
and the smallest datasets. Because the proteins and the dataset sizes vary
together, this comparison alone cannot establish how much of the difference
in performance is attributable to dataset size.

<!-- Why recall exceeds precision despite equal numbers of positives and negatives. -->
Equal numbers of positive and negative test pairs do not imply equal precision
and recall. Both metrics count true positives in the numerator. At the 0.5
threshold, false positives outnumber false negatives for every schema pair.
Consequently, the number of predicted positives (the denominator for precision)
exceeds the number of observed pairs (the denominator for recall). For example,
the mean rates for PB2-PB1 ([Fig. 5e](#fig-precision-recall-analysis))
correspond to about 95 true positives and 22 false positives per 100 observed
pairs and 100 matched negatives. The classifier thus identifies 95 of the 100
observed pairs (recall ≈ 0.95), and 95 of its 117 positive predictions are
correct (precision ≈ 0.81).

<!-- The preferred balance between precision and recall depends on the application. -->
We used a threshold of 0.5 as a common reference across schema pairs.
The preferred threshold depends on the intended application. For example,
when reviewers can examine only a small number of predicted positives, they
may favor higher precision. When missing an observed pair is more costly
than reviewing additional candidates, they may favor higher recall. The
precision–recall curves show how much recall decreases for a given gain in
precision ([Fig. 5c,d](#fig-precision-recall-analysis)).

<!-- What the overall scores conceal and how test set size affects their interpretation. -->
Human and swine pairs make up most of the test population. Consequently, the
overall scores in [Fig. 4b](#fig-overall-auc-pr-matrix) give little indication
of the lower median AUC-PR for chicken and duck pairs
([Fig. 6](#fig-multi-group-performance)). When a test fold contains few
observed pairs, each carries more weight in the calculation of average
precision. This may help explain why AUC-PR varies more across folds for
duck H1N1 and H3N2. The greater variability alone does not explain why
these two combinations also have lower mean scores.

### 4.2. Training and Validation Data for Human H3N2 in 2024 <!-- Task 1 -->

Discuss why it matters that the multi-group model had higher mean F1 macro for
most schema pairs when both models scored the same Human/H3N2/2024 test pairs.
Once the Task 1B results are available, describe how much the single-group
model’s scores and individual predictions varied when only its training negatives
were redrawn.

### 4.3. Temporal Generalization

<!-- Interpret the temporal results within the study population. -->
[Explain what the results suggest about performance in later collection
years. If reported, discuss performance in the intervening years separately.]

<!-- Scope of the temporal evaluation and the role of cohort selection. -->
The temporal evaluation addresses generalization across collection years
within the study population. [Explain how the use of information from the
full collection period in dataset construction limits conclusions about
performance at an earlier point in time.] [Clarify what the observed
sequence overlap allows us to conclude about previously unseen sequences.]

### 4.4. Findings in Context

<!-- - Here we can go into more detail that we avoided putting in the Intro.
- Compare our results with other people's results (if applicable)
- Do our results confirm other's results or contrast it? -->

First, check whether studies of metagenomic binning in IAV or other
segmented viruses have addressed whether segments came from the same genome.
Use comparable studies to discuss how their questions and results relate to
ours, or draw on binning studies in bacteria and other organisms for context
if the search finds no direct comparison.

### 4.5. Strengths and Limitations

<!-- Explain which comparisons the study design supports and where uncertainty remains. -->

<!-- What a false positive means under the study's definition of a negative pair. -->
**Meaning of a negative label.** A negative label means that no isolate in the
source corpus contains both CDSs of the generated pair. We count a false
positive when a classifier labels such a pair as positive. Whether
the two CDSs are biologically compatible remains unknown.

**Population coverage.** Performance outside the study population remains
untested, including for H1N2 in swine and H9N2 in poultry
[@aphis-swine-influenza; @who-avian-influenza].

**What the comparisons establish.** Explain how matching negatives makes the
two endpoints agree on host, subtype and year for both labels. In Task 1A,
identical test pairs allow a direct comparison, while the size and composition
of the training and validation sets change together.

**Scope of the proof of concept.** Discuss what the study establishes for separate
classifiers trained on codon features from the protein alignments. Leave open whether one classifier
could serve all schema pairs and how scores would change with another sequence
representation, such as k-mers.

### 4.6. Future Work

<!--
Topic: Using the classifier to flag public records for curation.
TODO: State this as a possible application, not a demonstrated one. We have not
tested the classifier on records with known errors.
-->
A classifier that scores segment pairs could be used to flag public records for
review. A segment that does not match the rest of the genome may indicate a
mis-assembled record or mislabeled metadata. The classifier predicts whether two
segments came from the same isolate, and it does not predict the host, subtype or
collection year, so a low score marks a record to re-examine rather than naming
the field that is wrong.



## 5. Conclusion
<!-- - Restate our main findings
- Give a final take-home message -->

Close with what the study shows about using two coding sequences to recognize
an observed same-isolate pair, and why the schema pair matters when interpreting
a score.



## Supplementary Materials

- `[supp]` Additional alignment examples.

### S1. Illustrated Example of Protein Alignment and Codon Encoding

`[supp]` An illustration showing the process.

Consider showing:
1) A few raw CDS and protein seqs. It should include:
  1a) Several that are naturally aligned
  1b) Several that require alignment and a internal gap column `GAP`
  1c) Several that require alignment and insertion of column `AFTER_STOP`
2) Alignment results in Jalview. Probably for each of 1{a-c}
3) Use Jalview visuals to explain the concept of gap pattern
4) Visualize the mapping from aligned protein seqs to CDS, encoding of codon
    using GenSLM vocabulary, insertion of GAP and AFTER_STOP

This might be useful [Feature definitions](../docs/methods/glossary.md#per-site-features)

<!--
Supplementary material to consider: retention by metadata group and detailed
length and gap-pattern tables, including the PB2 example in the source report.
-->

<a id="supp-dataset-construction-counts"></a>

### S2. Dataset Construction Counts

`[supp]` Each row follows one schema pair from eligible isolates to distinct
test positives across the five folds. Unique positives count distinct CDS pairs
observed in eligible isolates. HK-selected positives use each CDS sequence at
most once per slot. The last two columns show the counts after applying the
metadata group minimum and after checking split feasibility, respectively.

| # | Pair ID | Schema pair | Eligible isolates | Unique positives | HK-selected positives | After group minimum | Test positives |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1-2 | PB2-PB1 | 55,903 | 44,382 | 28,203 | 27,769 | 27,769 |
| 2 | 1-3 | PB2-PA | 60,105 | 46,906 | 28,879 | 28,435 | 28,435 |
| 3 | 1-4 | PB2-HA | 59,606 | 46,455 | 28,485 | 28,028 | 28,028 |
| 4 | 1-5 | PB2-NP | 59,833 | 43,798 | 23,428 | 22,962 | 22,962 |
| 5 | 1-6 | PB2-NA | 58,960 | 44,568 | 25,635 | 25,346 | 25,346 |
| 6 | 1-7 | PB2-M1 | 60,307 | 40,737 | 13,506 | 13,049 | 13,049 |
| 7 | 1-8 | PB2-NS1 | 58,768 | 40,518 | 15,727 | 15,366 | 15,366 |
| 8 | 2-3 | PB1-PA | 55,833 | 43,798 | 27,372 | 26,891 | 26,891 |
| 9 | 2-4 | PB1-HA | 55,294 | 43,315 | 27,060 | 26,613 | 26,613 |
| 10 | 2-5 | PB1-NP | 55,615 | 40,991 | 22,475 | 22,012 | 21,992 |
| 11 | 2-6 | PB1-NA | 55,018 | 41,750 | 24,527 | 24,227 | 24,227 |
| 12 | 2-7 | PB1-M1 | 55,992 | 38,043 | 13,092 | 12,637 | 12,637 |
| 13 | 2-8 | PB1-NS1 | 54,421 | 37,803 | 15,148 | 14,788 | 14,788 |
| 14 | 3-4 | PA-HA | 59,492 | 45,769 | 27,650 | 27,163 | 27,163 |
| 15 | 3-5 | PA-NP | 59,728 | 42,912 | 22,982 | 22,496 | 22,496 |
| 16 | 3-6 | PA-NA | 58,932 | 43,739 | 25,064 | 24,746 | 24,746 |
| 17 | 3-7 | PA-M1 | 60,273 | 39,475 | 13,369 | 12,888 | 12,888 |
| 18 | 3-8 | PA-NS1 | 58,677 | 39,568 | 15,423 | 15,050 | 15,050 |
| 19 | 4-5 | HA-NP | 59,262 | 42,407 | 22,487 | 22,041 | 22,041 |
| 20 | 4-6 | HA-NA | 58,522 | 43,256 | 24,783 | 24,515 | 24,515 |
| 21 | 4-7 | HA-M1 | 59,675 | 38,856 | 13,017 | 12,587 | 12,587 |
| 22 | 4-8 | HA-NS1 | 58,246 | 38,986 | 15,115 | 14,762 | 14,762 |
| 23 | 5-6 | NP-NA | 58,767 | 39,902 | 20,786 | 20,509 | 20,509 |
| 24 | 5-7 | NP-M1 | 59,938 | 33,079 | 12,078 | 11,610 | 11,590 |
| 25 | 5-8 | NP-NS1 | 58,439 | 33,708 | 13,670 | 13,326 | 13,326 |
| 26 | 6-7 | NA-M1 | 59,083 | 35,431 | 12,366 | 12,109 | 12,109 |
| 27 | 6-8 | NA-NS1 | 57,839 | 36,087 | 14,298 | 14,016 | 14,016 |
| 28 | 7-8 | M1-NS1 | 58,905 | 26,157 | 9,296 | 8,964 | 8,964 |

<a id="supp-test-pair-counts"></a>

### S3. Test Pair Counts by Host and HN Subtype

`[supp]` Each row counts the test pairs for one schema pair across the five
folds. Each host × HN subtype column counts the test pairs with that host and
subtype across all collection years represented in the test folds. Overall
counts the test pairs from all retained metadata groups for the schema pair.
Each cell includes positives and negatives in a 1:1 ratio.

A retained metadata group contributes at least 40 test pairs across the five
folds because it must have at least 20 HK-selected positives, each with a
matched negative. The smallest host × HN subtype cells contained 46 test
pairs. Each came from one retained collection year with 23 positives and 23
negatives.

<!--
Source: metadata_group_counts.csv and test_metrics_by_metadata.csv for the
28-pair multi-group run documented in ../docs/plans/2026-11-24_paper_plan_v2.md.
-->

| # | Pair ID | Schema pair | Human H1N1 | Human H3N2 | Swine H1N1 | Swine H3N2 | Chicken H5N1 | Duck H1N1 | Duck H3N2 | Duck H5N1 | Overall |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1-2 | PB2-PB1 | 19,076 | 23,850 | 5,506 | 3,982 | 1,020 | 284 | 92 | 1,728 | 55,538 |
| 2 | 1-3 | PB2-PA | 19,074 | 25,184 | 5,498 | 3,936 | 1,052 | 202 | 134 | 1,790 | 56,870 |
| 3 | 1-4 | PB2-HA | 19,170 | 25,324 | 4,944 | 3,876 | 930 | 288 | 54 | 1,470 | 56,056 |
| 4 | 1-5 | PB2-NP | 14,642 | 19,596 | 5,296 | 3,676 | 922 | 192 | 52 | 1,548 | 45,924 |
| 5 | 1-6 | PB2-NA | 16,928 | 22,336 | 5,312 | 3,750 | 756 | 238 | 50 | 1,322 | 50,692 |
| 6 | 1-7 | PB2-M1 | 8,096 | 9,152 | 4,288 | 2,928 | 462 | 174 | 46 | 952 | 26,098 |
| 7 | 1-8 | PB2-NS1 | 9,314 | 12,272 | 4,338 | 2,964 | 542 | 138 | 52 | 1,112 | 30,732 |
| 8 | 2-3 | PB1-PA | 18,530 | 22,860 | 5,474 | 3,922 | 996 | 202 | 92 | 1,706 | 53,782 |
| 9 | 2-4 | PB1-HA | 18,570 | 23,106 | 4,956 | 3,908 | 892 | 282 | 54 | 1,458 | 53,226 |
| 10 | 2-5 | PB1-NP | 14,326 | 18,064 | 5,310 | 3,678 | 890 | 148 | 52 | 1,516 | 43,984 |
| 11 | 2-6 | PB1-NA | 16,628 | 20,570 | 5,288 | 3,732 | 730 | 192 | 48 | 1,266 | 48,454 |
| 12 | 2-7 | PB1-M1 | 7,968 | 8,512 | 4,250 | 2,932 | 460 | 174 | 48 | 930 | 25,274 |
| 13 | 2-8 | PB1-NS1 | 9,060 | 11,476 | 4,328 | 2,948 | 502 | 138 | 50 | 1,074 | 29,576 |
| 14 | 3-4 | PA-HA | 18,556 | 24,304 | 4,958 | 3,848 | 926 | 204 | 54 | 1,476 | 54,326 |
| 15 | 3-5 | PA-NP | 14,316 | 19,026 | 5,272 | 3,676 | 938 | 192 | 52 | 1,520 | 44,992 |
| 16 | 3-6 | PA-NA | 16,474 | 21,726 | 5,334 | 3,706 | 744 | 154 | 48 | 1,306 | 49,492 |
| 17 | 3-7 | PA-M1 | 7,950 | 8,976 | 4,316 | 2,924 | 488 | 134 | 46 | 942 | 25,776 |
| 18 | 3-8 | PA-NS1 | 9,030 | 11,942 | 4,388 | 2,962 | 540 | 138 | 50 | 1,050 | 30,100 |
| 19 | 4-5 | HA-NP | 14,320 | 19,022 | 4,722 | 3,644 | 822 | 232 | 54 | 1,266 | 44,082 |
| 20 | 4-6 | HA-NA | 16,574 | 21,780 | 4,780 | 3,702 | 706 | 240 | 50 | 1,198 | 49,030 |
| 21 | 4-7 | HA-M1 | 8,020 | 9,010 | 3,814 | 2,908 | 458 | 134 | 50 | 780 | 25,174 |
| 22 | 4-8 | HA-NS1 | 9,120 | 12,004 | 3,860 | 2,918 | 504 | 140 | 52 | 926 | 29,524 |
| 23 | 5-6 | NP-NA | 13,060 | 17,212 | 5,108 | 3,556 | 696 | 226 | 48 | 1,112 | 41,018 |
| 24 | 5-7 | NP-M1 | 6,730 | 7,858 | 4,270 | 2,872 | 444 | 92 | 46 | 868 | 23,180 |
| 25 | 5-8 | NP-NS1 | 7,600 | 10,204 | 4,254 | 2,914 | 500 | 136 | 50 | 994 | 26,652 |
| 26 | 6-7 | NA-M1 | 7,424 | 8,432 | 4,234 | 2,844 | 372 | 174 | 46 | 692 | 24,218 |
| 27 | 6-8 | NA-NS1 | 8,374 | 10,968 | 4,264 | 2,904 | 476 | 142 | 50 | 854 | 28,032 |
| 28 | 7-8 | M1-NS1 | 4,910 | 5,546 | 3,792 | 2,532 | 296 | 130 | 48 | 674 | 17,928 |

<a id="supp-performance-by-schema-pair"></a>

### S4. Performance by Schema Pair on All Test Pairs

`[supp]` Dataset size, codon feature count, and multi-group model performance by
schema pair.

“Test positives” counts distinct positives across the five test folds. Each
positive occurred in one test fold, and each fold had as many test negatives
as positives. “Features” counts the codon features from both slots combined.
Scores are the mean ± sample standard deviation across the five folds.

| # | Pair ID | Schema pair | Test positives | Features | F1 macro | Precision | Recall | AUC-ROC | AUC-PR | Brier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1-2 | PB2-PB1 | 27,769 | 1,519 | 0.865 ± 0.004 | 0.812 ± 0.005 | 0.952 ± 0.002 | 0.923 ± 0.004 | 0.895 ± 0.004 | 0.105 ± 0.003 |
| 2 | 1-3 | PB2-PA | 28,435 | 1,477 | 0.860 ± 0.005 | 0.806 ± 0.007 | 0.951 ± 0.001 | 0.919 ± 0.003 | 0.890 ± 0.004 | 0.108 ± 0.003 |
| 3 | 1-4 | PB2-HA | 28,028 | 1,342 | 0.868 ± 0.002 | 0.816 ± 0.002 | 0.953 ± 0.004 | 0.921 ± 0.002 | 0.890 ± 0.006 | 0.105 ± 0.002 |
| 4 | 1-5 | PB2-NP | 22,962 | 1,259 | 0.847 ± 0.005 | 0.792 ± 0.007 | 0.946 ± 0.006 | 0.906 ± 0.004 | 0.873 ± 0.007 | 0.118 ± 0.003 |
| 5 | 1-6 | PB2-NA | 25,346 | 1,254 | 0.857 ± 0.004 | 0.805 ± 0.007 | 0.943 ± 0.004 | 0.915 ± 0.003 | 0.883 ± 0.005 | 0.111 ± 0.003 |
| 6 | 1-7 | PB2-M1 | 13,049 | 1,013 | 0.797 ± 0.008 | 0.751 ± 0.009 | 0.897 ± 0.002 | 0.868 ± 0.005 | 0.836 ± 0.005 | 0.148 ± 0.005 |
| 7 | 1-8 | PB2-NS1 | 15,366 | 991 | 0.803 ± 0.006 | 0.752 ± 0.007 | 0.911 ± 0.006 | 0.874 ± 0.004 | 0.843 ± 0.003 | 0.143 ± 0.004 |
| 8 | 2-3 | PB1-PA | 26,891 | 1,476 | 0.863 ± 0.003 | 0.808 ± 0.004 | 0.956 ± 0.003 | 0.921 ± 0.003 | 0.891 ± 0.007 | 0.106 ± 0.002 |
| 9 | 2-4 | PB1-HA | 26,613 | 1,341 | 0.862 ± 0.006 | 0.807 ± 0.010 | 0.955 ± 0.003 | 0.918 ± 0.004 | 0.884 ± 0.003 | 0.107 ± 0.004 |
| 10 | 2-5 | PB1-NP | 21,992 | 1,258 | 0.849 ± 0.008 | 0.794 ± 0.010 | 0.946 ± 0.003 | 0.909 ± 0.005 | 0.875 ± 0.007 | 0.116 ± 0.005 |
| 11 | 2-6 | PB1-NA | 24,227 | 1,253 | 0.854 ± 0.005 | 0.800 ± 0.006 | 0.947 ± 0.003 | 0.912 ± 0.004 | 0.880 ± 0.007 | 0.112 ± 0.003 |
| 12 | 2-7 | PB1-M1 | 12,637 | 1,012 | 0.789 ± 0.007 | 0.741 ± 0.011 | 0.896 ± 0.010 | 0.861 ± 0.007 | 0.824 ± 0.010 | 0.151 ± 0.005 |
| 13 | 2-8 | PB1-NS1 | 14,788 | 990 | 0.808 ± 0.012 | 0.755 ± 0.013 | 0.920 ± 0.004 | 0.877 ± 0.007 | 0.843 ± 0.010 | 0.141 ± 0.006 |
| 14 | 3-4 | PA-HA | 27,163 | 1,299 | 0.864 ± 0.005 | 0.810 ± 0.007 | 0.954 ± 0.003 | 0.920 ± 0.003 | 0.888 ± 0.003 | 0.106 ± 0.004 |
| 15 | 3-5 | PA-NP | 22,496 | 1,216 | 0.847 ± 0.003 | 0.793 ± 0.003 | 0.944 ± 0.011 | 0.909 ± 0.002 | 0.876 ± 0.001 | 0.116 ± 0.001 |
| 16 | 3-6 | PA-NA | 24,746 | 1,211 | 0.852 ± 0.005 | 0.799 ± 0.007 | 0.944 ± 0.003 | 0.913 ± 0.005 | 0.880 ± 0.006 | 0.113 ± 0.005 |
| 17 | 3-7 | PA-M1 | 12,888 | 970 | 0.784 ± 0.009 | 0.737 ± 0.011 | 0.890 ± 0.005 | 0.857 ± 0.008 | 0.825 ± 0.009 | 0.156 ± 0.007 |
| 18 | 3-8 | PA-NS1 | 15,050 | 948 | 0.806 ± 0.009 | 0.755 ± 0.008 | 0.910 ± 0.008 | 0.877 ± 0.006 | 0.843 ± 0.007 | 0.140 ± 0.005 |
| 19 | 4-5 | HA-NP | 22,041 | 1,081 | 0.847 ± 0.007 | 0.792 ± 0.010 | 0.945 ± 0.002 | 0.904 ± 0.007 | 0.868 ± 0.012 | 0.119 ± 0.006 |
| 20 | 4-6 | HA-NA | 24,515 | 1,076 | 0.864 ± 0.005 | 0.808 ± 0.006 | 0.957 ± 0.002 | 0.919 ± 0.005 | 0.885 ± 0.007 | 0.106 ± 0.004 |
| 21 | 4-7 | HA-M1 | 12,587 | 835 | 0.790 ± 0.007 | 0.740 ± 0.008 | 0.901 ± 0.003 | 0.858 ± 0.007 | 0.819 ± 0.009 | 0.154 ± 0.006 |
| 22 | 4-8 | HA-NS1 | 14,762 | 813 | 0.798 ± 0.009 | 0.746 ± 0.010 | 0.910 ± 0.002 | 0.867 ± 0.004 | 0.827 ± 0.003 | 0.146 ± 0.004 |
| 23 | 5-6 | NP-NA | 20,509 | 993 | 0.839 ± 0.003 | 0.785 ± 0.003 | 0.937 ± 0.003 | 0.899 ± 0.003 | 0.862 ± 0.004 | 0.123 ± 0.002 |
| 24 | 5-7 | NP-M1 | 11,590 | 752 | 0.778 ± 0.013 | 0.730 ± 0.013 | 0.891 ± 0.009 | 0.854 ± 0.010 | 0.823 ± 0.011 | 0.156 ± 0.007 |
| 25 | 5-8 | NP-NS1 | 13,326 | 730 | 0.788 ± 0.008 | 0.738 ± 0.008 | 0.901 ± 0.007 | 0.866 ± 0.006 | 0.831 ± 0.008 | 0.148 ± 0.004 |
| 26 | 6-7 | NA-M1 | 12,109 | 747 | 0.781 ± 0.003 | 0.735 ± 0.006 | 0.886 ± 0.012 | 0.851 ± 0.007 | 0.814 ± 0.009 | 0.158 ± 0.003 |
| 27 | 6-8 | NA-NS1 | 14,016 | 725 | 0.803 ± 0.006 | 0.753 ± 0.007 | 0.907 ± 0.003 | 0.872 ± 0.007 | 0.836 ± 0.010 | 0.145 ± 0.003 |
| 28 | 7-8 | M1-NS1 | 8,964 | 484 | 0.756 ± 0.005 | 0.713 ± 0.007 | 0.864 ± 0.006 | 0.834 ± 0.007 | 0.804 ± 0.008 | 0.166 ± 0.003 |

<a id="supp-paired-comparison"></a>

### S5. Paired Comparison on Human H3N2 Test Pairs from 2024

`[supp]` Both models scored the same Human/H3N2/2024 test pairs in each fold.
Test-pair counts sum over all five folds and include positives and negatives in
a 1:1 ratio. SG denotes the single-group model, and MG denotes the multi-group
model. Values are the mean ± sample standard deviation across the five folds.
We calculated paired differences as the multi-group score minus the
single-group score within each fold.

<!--
AUC-PR source: ../results/flu/July_2025/runs/paired_model_auc_pr_no_sd_20261216_105335/paired_auc_pr.csv
Other metrics: ../results/flu/July_2025/runs/task2_28p_aligned_codon_matched_20261126_101242_lgbm_20261126_103606_metadata_report/task1a_paired_summary.csv
The source reports SG minus MG for F1 macro and AUC-ROC. Negate the mean differences for this table.
-->

| # | Pair ID | Schema pair | Test pairs | SG AUC-PR | MG AUC-PR | Paired AUC-PR difference | SG F1 macro | MG F1 macro | Paired F1 macro difference | Paired AUC-ROC difference |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1-2 | PB2-PB1 | 2,650 | 0.917 ± 0.017 | 0.933 ± 0.012 | +0.016 ± 0.013 | 0.888 ± 0.016 | 0.890 ± 0.021 | +0.002 ± 0.023 | +0.008 ± 0.008 |
| 2 | 1-3 | PB2-PA | 3,790 | 0.886 ± 0.019 | 0.875 ± 0.017 | −0.010 ± 0.011 | 0.832 ± 0.014 | 0.802 ± 0.011 | −0.029 ± 0.017 | −0.017 ± 0.007 |
| 3 | 1-4 | PB2-HA | 3,822 | 0.921 ± 0.011 | 0.927 ± 0.013 | +0.006 ± 0.010 | 0.891 ± 0.015 | 0.888 ± 0.012 | −0.003 ± 0.010 | +0.002 ± 0.008 |
| 4 | 1-5 | PB2-NP | 2,762 | 0.866 ± 0.027 | 0.886 ± 0.019 | +0.019 ± 0.018 | 0.815 ± 0.020 | 0.820 ± 0.012 | +0.005 ± 0.021 | +0.006 ± 0.013 |
| 5 | 1-6 | PB2-NA | 3,218 | 0.895 ± 0.018 | 0.911 ± 0.019 | +0.016 ± 0.011 | 0.871 ± 0.018 | 0.879 ± 0.010 | +0.008 ± 0.021 | +0.012 ± 0.012 |
| 6 | 1-7 | PB2-M1 | 1,246 | 0.807 ± 0.037 | 0.817 ± 0.047 | +0.010 ± 0.034 | 0.752 ± 0.041 | 0.767 ± 0.032 | +0.015 ± 0.030 | +0.013 ± 0.027 |
| 7 | 1-8 | PB2-NS1 | 1,742 | 0.772 ± 0.035 | 0.784 ± 0.029 | +0.012 ± 0.032 | 0.696 ± 0.042 | 0.708 ± 0.030 | +0.012 ± 0.057 | +0.011 ± 0.033 |
| 8 | 2-3 | PB1-PA | 2,514 | 0.899 ± 0.023 | 0.895 ± 0.014 | −0.004 ± 0.022 | 0.844 ± 0.025 | 0.840 ± 0.017 | −0.004 ± 0.024 | −0.001 ± 0.019 |
| 9 | 2-4 | PB1-HA | 2,610 | 0.925 ± 0.010 | 0.923 ± 0.011 | −0.002 ± 0.013 | 0.899 ± 0.014 | 0.900 ± 0.017 | +0.002 ± 0.014 | +0.001 ± 0.006 |
| 10 | 2-5 | PB1-NP | 1,926 | 0.873 ± 0.026 | 0.865 ± 0.011 | −0.008 ± 0.035 | 0.807 ± 0.051 | 0.807 ± 0.019 | −0.001 ± 0.057 | +0.002 ± 0.035 |
| 11 | 2-6 | PB1-NA | 2,280 | 0.889 ± 0.034 | 0.901 ± 0.037 | +0.012 ± 0.012 | 0.872 ± 0.020 | 0.880 ± 0.014 | +0.007 ± 0.013 | +0.010 ± 0.005 |
| 12 | 2-7 | PB1-M1 | 864 | 0.735 ± 0.032 | 0.795 ± 0.036 | +0.060 ± 0.008 | 0.696 ± 0.021 | 0.748 ± 0.013 | +0.052 ± 0.021 | +0.057 ± 0.012 |
| 13 | 2-8 | PB1-NS1 | 1,238 | 0.788 ± 0.038 | 0.827 ± 0.027 | +0.039 ± 0.028 | 0.700 ± 0.035 | 0.738 ± 0.032 | +0.038 ± 0.050 | +0.035 ± 0.034 |
| 14 | 3-4 | PA-HA | 3,586 | 0.894 ± 0.014 | 0.894 ± 0.029 | −0.0004 ± 0.0181 | 0.834 ± 0.003 | 0.849 ± 0.015 | +0.015 ± 0.014 | +0.001 ± 0.010 |
| 15 | 3-5 | PA-NP | 2,650 | 0.855 ± 0.031 | 0.859 ± 0.014 | +0.004 ± 0.029 | 0.768 ± 0.048 | 0.772 ± 0.009 | +0.003 ± 0.055 | +0.007 ± 0.037 |
| 16 | 3-6 | PA-NA | 3,134 | 0.870 ± 0.014 | 0.893 ± 0.012 | +0.023 ± 0.025 | 0.807 ± 0.028 | 0.831 ± 0.012 | +0.024 ± 0.032 | +0.021 ± 0.027 |
| 17 | 3-7 | PA-M1 | 1,190 | 0.739 ± 0.037 | 0.769 ± 0.018 | +0.030 ± 0.034 | 0.649 ± 0.052 | 0.676 ± 0.023 | +0.027 ± 0.042 | +0.027 ± 0.033 |
| 18 | 3-8 | PA-NS1 | 1,652 | 0.681 ± 0.028 | 0.779 ± 0.030 | +0.098 ± 0.044 | 0.579 ± 0.016 | 0.699 ± 0.030 | +0.120 ± 0.025 | +0.106 ± 0.036 |
| 19 | 4-5 | HA-NP | 2,666 | 0.883 ± 0.031 | 0.887 ± 0.023 | +0.003 ± 0.026 | 0.813 ± 0.036 | 0.806 ± 0.009 | −0.007 ± 0.033 | −0.003 ± 0.020 |
| 20 | 4-6 | HA-NA | 3,110 | 0.911 ± 0.020 | 0.915 ± 0.021 | +0.004 ± 0.008 | 0.883 ± 0.025 | 0.891 ± 0.012 | +0.007 ± 0.019 | +0.004 ± 0.010 |
| 21 | 4-7 | HA-M1 | 1,220 | 0.768 ± 0.037 | 0.807 ± 0.031 | +0.039 ± 0.024 | 0.711 ± 0.056 | 0.769 ± 0.038 | +0.058 ± 0.043 | +0.037 ± 0.041 |
| 22 | 4-8 | HA-NS1 | 1,672 | 0.755 ± 0.023 | 0.811 ± 0.028 | +0.056 ± 0.039 | 0.682 ± 0.032 | 0.744 ± 0.015 | +0.063 ± 0.040 | +0.064 ± 0.043 |
| 23 | 5-6 | NP-NA | 2,326 | 0.859 ± 0.033 | 0.877 ± 0.024 | +0.019 ± 0.027 | 0.791 ± 0.038 | 0.812 ± 0.018 | +0.022 ± 0.026 | +0.018 ± 0.019 |
| 24 | 5-7 | NP-M1 | 1,062 | 0.673 ± 0.031 | 0.706 ± 0.053 | +0.033 ± 0.037 | 0.610 ± 0.056 | 0.661 ± 0.061 | +0.051 ± 0.045 | +0.041 ± 0.039 |
| 25 | 5-8 | NP-NS1 | 1,418 | 0.697 ± 0.025 | 0.749 ± 0.021 | +0.052 ± 0.027 | 0.611 ± 0.044 | 0.660 ± 0.025 | +0.049 ± 0.038 | +0.047 ± 0.026 |
| 26 | 6-7 | NA-M1 | 1,100 | 0.781 ± 0.026 | 0.811 ± 0.029 | +0.030 ± 0.024 | 0.732 ± 0.024 | 0.776 ± 0.026 | +0.043 ± 0.020 | +0.035 ± 0.029 |
| 27 | 6-8 | NA-NS1 | 1,476 | 0.761 ± 0.036 | 0.797 ± 0.024 | +0.035 ± 0.021 | 0.691 ± 0.031 | 0.716 ± 0.021 | +0.026 ± 0.034 | +0.029 ± 0.019 |
| 28 | 7-8 | M1-NS1 | 730 | 0.666 ± 0.049 | 0.729 ± 0.012 | +0.062 ± 0.046 | 0.575 ± 0.040 | 0.668 ± 0.018 | +0.093 ± 0.041 | +0.065 ± 0.057 |

<a id="supp-lightgbm-settings"></a>

### S6. LightGBM Settings

`[supp]` Settings shared by the multi-group and single-group models.

| Setting | Value |
|---|---:|
| Learning rate | 0.05 |
| Maximum leaves per tree | 31 |
| Minimum samples per leaf | 20 |
| Fraction of features sampled per tree | 0.25 |
| Fraction of training rows sampled each boosting round | 0.70 |
| L1 regularization | 0.1 |
| L2 regularization | 0.1 |
