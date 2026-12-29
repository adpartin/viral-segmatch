---
bibliography: references.bib
reference-section-title: References
---

# Paper: Segment Matching 

<a id="sec-notes"></a>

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

<a id="sec-writing-style-and-rules"></a>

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



<a id="sec-introduction"></a>

## 1. Introduction

<!--
1) Background (known info)
2) Knowledge gap (unknown info)
3) Background to the suggested solution (known info) - 
4) Hypothesis, question, aim, purpose statement
5) Approach, plan of attack, proposed solution
-->

`Paragraph 1. Background (known info).`
<!-- 
- [JD] Why IAV is bad?
- [JD] What is being done to monitor IAV?
- [JD] Explain that it has 8 segments.
- [JD] Explain that H and N typing is done from segs 4 and 6.
-->

<!--
Biological background and importance of segment association.
TODO:
- Should we mention metadata?
- Should we mention public databases with IAV data?
- Should we mention the lack of enfocring standartization in terms of how people upload data into these databases? 
- Should we mention vaccine development?
- The placement of info should make sense. For example, the "The IAV genome consists of" placed in the right place?
-->

Influenza A viruses (IAVs) cause seasonal epidemics in humans and recurrent outbreaks in animals worldwide.
The IAV genome consists of eight single-stranded RNA segments ([Fig. 1a](#fig-study-overview)).
Genomic surveillance of IAVs has generated large collections of nucleotide sequences and associated metadata that are available through public databases [cite BV-BRC and GenBank].
These data enable researchers to investigate genetic variation in individual segments and across entire viral genomes.

`Paragraph 2. Knowledge gap (unknown info).`
<!--
- [JD] How wastewater monitoring is being done for flu?
- [JD] What can and cannot be done?
-->

<!-- What is a sample in Bevins et al 2014?
In Bevins study, a sample is biological material collected from an individual bird.
A bird can be infected with multiple IAVs simultaneously, a condition referred to
as coinfection. Consequently, a single sample can contain genetic material from
multiple viruses.

Suppose a sample contains genetic material from two viruses, and we identify the
following subtypes.
- HA — H1 and H3
- NA — N1 and N2
There are two possible assignments: 
Possibility 1. Virus A: H1N1, and virus B H3N2
Possibility 2. Virus A: H1N2, and virus B H3N1

Both assignments are consistent with the observed H and N subtypes. The subtype
information alone cannot distinguish between them.
-->

<!-- Coinfection vs. Wastewater surveillance
| Feature | Coinfection | Wastewater surveillance |
| ---     | ---         | ---                     |
| Source | A single host | Potentially numerous hosts |
| Origin of the mixture | Multiple viruses infect the same host | Genetic material from different hosts enters the same wastewater system |
| Is coinfection required? | Yes, by definition | No |
| Number of contributing viruses | Potentially small | Potentially large |
| Biological context | Individual-level surveillance | Population-level surveillance |
| Supporting literature | Bevins et al. (2014) journals.plos.org | Farkas et al. (2024), John et al. (2025) |
-->

<!-- A sample from a bird infected with two IAVs may contain genetic material from both viruses.
In municipal wastewater, different IAVs may originate from different individuals.
In either case, detecting two segments in the same sample does not establish that they belong to the same virus.
Consider segments 4 and 6, which carry the genes for hemagglutinin (HA) and
neuraminidase (NA), respectively. The combination of HA and NA subtypes defines
the subtype of an IAV. Suppose that H1 and H3 are detected along with N1 and N2
in a sample containing two IAVs. The two viruses could be H1N1 and H3N2 or H1N2
and H3N1. A similar ambiguity can arise within a subtype because two H3N2 viruses
can differ in both their HA and NA gene sequences. -->

<!-- Refs:
1. Why are HA and NA of particular interest?
Five main reasons:
- Subtype classification. IAV subtypes are defined by HA and NA.
- Viral infection. HA facilitates attachment to and entry into host cells, whereas NA facilitates the release of newly produced viral particles.
- Immune recognition and vaccine development. HA and NA are major targets of antibodies generated following infection or vaccination. Monitoring changes in their antigenic properties, particularly those of HA, informs the selection of strains for seasonal influenza vaccines. https://pmc.ncbi.nlm.nih.gov/articles/PMC6452307/
- Antiviral development. NA is the target of several antiviral drugs, including oseltamivir, which inhibit its enzymatic activity. This mechanism is independent of the antibody response. https://www.cdc.gov/flu/hcp/antivirals/

For our manuscript, I recommend including the first bullet and omitting the second. Vaccine selection provides a concrete explanation of why studying these proteins is important. Introducing antiviral drugs would further expand the biological background.

https://www.cdc.gov/flu/php/viruses/genetic-characterization.html

2. Are the other six segments of interest?
- PB2. Viral RNA transcription and replication
- PB1. Viral RNA synthesis
- PA. Viral RNA transcription; antiviral drug target
- NP. Viral RNA binding and organization
- M. Viral structure, assembly and uncoating
- NS. Regulation of host immune response and viral RNA export

While HA and NA are particularly informative about subtype and antigenic characteristics,
the other segments provide complementary information about viral replication, evolution,
immune interactions and antiviral susceptibility.

3. What applications require information from multiple segments?
- Subtype identification. HA and NA. Both are needed to establish the complete HxNy subtype.
- Reassortment detection. Multiple or all eight. Comparing segment-specific evolutionary histories can reveal exchanges of genetic material.
- Genomic epidemiology. Multiple or all eight. Provides greater resolution when investigating genetic relatedness and transmission among isolates.
- Evolutionary analysis. Multiple or all eight. Different segments can have different evolutionary histories.
- Antiviral resistance surveillance. NA, PA, M. Different classes of antiviral drugs target proteins encoded by different segments.
- Genome reconstruction. All eight. Characterizing a complete viral genome requires establishing which segments belong together.

Meinel et al. (2018). https://pubmed.ncbi.nlm.nih.gov/29086356/
- Topic: Genomic epidemiology (investigate outbreaks)
- Scientific question: Are viruses collected from different individuals genetically consistent with a common outbreak?
- Quote:   "Whole genome sequencing (WGS) was superior in resolution compared to analysis of single segments or partial segment analysis."
- Context: The authors analyzed 50 H3N2 viruses collected during the 2014–2015 influenza season in Bavaria, Germany. Their dataset included specimens from three suspected transmission clusters. They used sequence identity to identify outbreak-associated samples. This directly supports the value of analyzing multiple segments for outbreak investigations. We should be cautious about using this study to support a broad claim about tracking viral transmission.

Rambaut et al. (2008) https://www.pure.ed.ac.uk/ws/portalfiles/portal/7615814/NIH_2008_Rambaut.pdf
- Topic: Evolutionary analysis (study viral evolution)
- Scientific question: How do individual genome segments evolve over time, and how similar are their evolutionary histories?
- Quote:   "We used multivariate statistics to summarize the differences in phylogenetic history among segments for A/H3N2 viruses from New York state."
- Context: The authors found substantial differences in the evolutionary histories of individual segments, particularly between HA and NA. They also observed similarities between the evolutionary histories of several other segments. This is a particularly good reference for motivating our interest in examining associations across different segment pairs.
-->

Among the eight IAV genome segments, segments 4 and 6, which carry the genes for hemagglutinin (HA) and neuraminidase (NA), respectively, have received particular attention in influenza surveillance [cite CDC].
These two surface proteins form the basis of IAV subtype classification (McHardy and Adams, 2009) and are major targets of the antibody response following infection or vaccination (Crowe, 2019). Assessing how well these antibodies recognize the HA of circulating viruses helps guide the selection of strains for seasonal influenza vaccines (CDC, 2024).
More broadly, analyses of all eight genome segments have provided insights into the evolutionary histories of individual segments (Rambaut et al., 2008) and improved the resolution of outbreak investigations (Meinel et al., 2018).
These analyses rely on knowing which segment sequences belong to the same virus.
Establishing these associations can be challenging when a sample contains genetic material from multiple IAVs, as may occur in coinfected hosts (Bevins et al., 2014) or in municipal wastewater (John et al., 2025).

`Paragraph 3.`
<!--
- [JD] What has been done in the past for metagenomic binning of segmented viruses?
- [JD] If nothing has been done, explain what people do for bacteria and other organisms.
- [JD] Why this won't work is because its usually done based on conserved
  genes ... of which IAV has ~10.
-->

<!-- Prior work, existing approaches, their limitations, and the knowledge gap. -->

<!--
- Guo et al. demonstrate the feasibility of learning sequence pairing relationships through binary classification in another biological system.
- Wang et al. demonstrate that predictive relationships between IAV sequences can be learned computationally. mdpi.com
Together, they motivate investigating whether sequence-based pair classification is feasible for IAV genome segments.
-->

Can genome sequences alone predict whether two segments could be observed in the same virus?
In the context of antibody research, Guo et al. (2026) demonstrated that machine learning (ML) models can use the amino acid sequences of antibody heavy and light chains to distinguish observed pairs from randomly generated pairs.
In IAVs, Wang et al. (2022) used ML to predict the amino acid sequence of HA from that of NA and vice versa.
Together, these findings motivate investigating whether ML can predict associations between IAV genome segments based on sequence information alone.
Predicting these associations might be particularly challenging when negative pairs are constructed from different viruses of the same subtype and host species.
It remains unclear how accurately ML models can predict whether two segment sequences were observed together in an isolate and how predictive performance varies across pairs of IAV genome segments.

`Paragraph 4. Proposed solution.`
<!--
- [JD] This is the setup.
- [JD] In this study we designed a ML experiment to: 1) determine if segments from
  the flu could be identified as belonging to the same genome or not.  
- [AP] **Message**: We propose a simple ML approach. For each schema pair, we ask
  whether a classifier can distinguish CDS pairs observed in the same isolate from
  generated pairs unobserved in the corpus.
-->

In this study, we investigated whether ML models could distinguish pairs of IAV coding sequences (CDSs) observed together in an isolate from matched negatives.
We used CDSs to retain nucleotide sequence variation that would otherwise be lost upon translation into amino acid sequences.
We evaluated this approach using publicly available IAV isolate records for which segment associations were known.
We examined all 28 pairs of IAV genome segments and assessed how predictive performance varied across segment pairs, hosts, and viral subtypes.


<figure id="fig-study-overview">
  <table>
    <tr>
      <td valign="top"><img src="figs/fig_study_overview/fig_1a_iav_genome.svg" width="425" alt="Panel a. The eight IAV genome segments and the protein selected to represent each segment."></td>
      <td valign="top"><img src="figs/fig_study_overview/fig_1b_source_dataset.svg" width="300" alt="Panel b. Sequences, quality information, and metadata for one isolate in the GTO collection."></td>
      <td valign="top"><img src="figs/fig_study_overview/fig_1c_scoring_one_pair.svg" width="300" alt="Panel c. Predicted probability and class label for a PB1–HA pair."></td>
    </tr>
  </table>
  <figcaption><strong>Figure 1. IAV genome organization, source data, and prediction task.</strong>
  <strong>(a)</strong> The eight genome segments of influenza A virus (IAV)
  and the protein selected to represent each segment.
  <strong>(b)</strong> One isolate record from the July 2025 collection of
  Genome Typed Object (GTO) files. The record includes contig sequences,
  protein sequences, quality information, and metadata.
  <strong>(c)</strong> In the PB1–HA example, the LightGBM classifier
  outputs the predicted probability of the positive class. Positives are
  pairs of coding sequences observed together in an isolate. Negatives
  are matched pairs absent from the source corpus. The classifier assigns
  a positive label (1) when the probability exceeds 0.5 and a negative
  label (0) otherwise.</figcaption>
</figure>


<a id="sec-methods"></a>

## 2. Methods

<a id="sec-study-population"></a>

### 2.1. Source Data and Study Population

<!--
Source of the July 2025 GTO collection and contents of an isolate record.
TODO:
  * Confirm with Jim how the collection was assembled and curated and which
    source to cite.
  * Check how the CDSs were derived from the contigs before expanding this
    description.
-->
Our source corpus consists of the full July 2025 collection of Genome Typed
Object (GTO) files. Each file represents one IAV isolate and contains its
contig sequences, protein sequences, quality information, and metadata
([Fig. 1b](#fig-study-overview)). The coding sequences (CDSs) used in this
study were derived from the contig sequences.

<!--
The study population consists of distinct isolates.
Results: Section 3.1 and Fig. 4 report coverage by host, HN subtype, and year.
-->
We included IAV isolates collected from humans, swine, chickens, and ducks
during 2010–2025. We restricted the analysis to three HN subtypes (H1N1, H3N2,
and H5N1). These isolates form the study population. We counted each distinct
isolate once.

<!-- Rationale for the choice of hosts and subtypes. -->
We selected these hosts and subtypes to evaluate classification performance
across mammalian and avian hosts. H1N1 and H3N2 are the two seasonal human
IAV subtypes, and both also circulate in swine [@cdc-flu-types;
@aphis-swine-influenza]. H5N1 is associated with recurrent outbreaks in
poultry [@who-avian-influenza].


<a id="sec-protein-alignment"></a>

### 2.2. Protein Sequence Alignment and Codon Features

<!--
Alignment establishes positional correspondence and accommodates length variants.
Results: Section 3.2 and Fig. 5 illustrate both points.
-->
For each of the eight proteins ([Fig. 1a](#fig-study-overview)), we aligned
the amino acid sequences translated from complete CDSs in the study
population. Even in sequences of equal length, residues at the same
position before alignment can fall in different alignment columns. We used
the alignment to place codons for corresponding residues in the same feature
column. Alignment also allowed us to retain sequences of different lengths
in the same dataset.

<!--
The two filters use different sets of unique CDSs as their denominators.
Results: Table 1 reports isolate retention after both filters.
-->
We applied two filters to the CDS records for each protein
([Fig. 2](#fig-codon-features)). For both filters, we counted each distinct
CDS once, regardless of how many isolates carried it. We first retained CDS
lengths that accounted for more than 2% of the unique complete CDSs for
that protein.

<!-- The gap-pattern filter applies to CDSs that passed the length filter. -->
We used MAFFT to align the distinct amino acid sequences translated from
the retained CDSs. A *gap pattern* is the set of columns in which an aligned
sequence has a gap. Sequences without gaps share one pattern. We retained
gap patterns that accounted for more than 2% of the unique CDSs that passed
the length filter. If we excluded any patterns, we realigned the remaining
protein sequences.

<!--
How the final protein alignment determines the codon features.
Source: ../docs/results/2026-11-09_protein_alignment.md#method
-->
Each column of the final protein alignment corresponds to one codon feature.
For each retained CDS, we placed the original codon for each residue in the
corresponding alignment column. Two CDSs can therefore have different codons
in the same feature column even when the corresponding amino acids are
identical. We added one column beyond the alignment to accommodate terminal
stop codons. We encoded empty positions before each record’s stop codon as
`GAP` and those after it as `AFTER_STOP` ([Section 3.2](#sec-alignment-results)).

<figure id="fig-codon-features">
  <img src="figs/fig_cds_to_codon_features/cds-to-codon-features-flowchart-chatgpt.png" width="700" alt="Flowchart showing the CDS length and gap-pattern filters for one protein and the correspondence between alignment columns and codon features.">
  <figcaption><strong>Figure 2. From complete CDSs to codon features for one protein.</strong>
  The length filter uses all unique complete CDSs for the protein. The gap-pattern
  filter uses only the unique CDSs that passed the length filter.
  The final alignment determines the feature columns for all retained CDS
  records. <a href="#sec-alignment-results">Section 3.2</a> shows examples
  for HA and NS1.</figcaption>
</figure>


<a id="sec-dataset-construction"></a>

### 2.3. Dataset Construction for a Schema Pair

<!-- The eight proteins define 28 schema pairs, each with its own dataset. -->
We considered all 28 combinations of two distinct proteins from the eight
described in [Section 2.2](#sec-protein-alignment). A *schema pair* specifies
which protein occupies each of the two CDS slots. For example, in PB1–HA,
PB1 occupies slot A and HA occupies slot B. We built one dataset for each
schema pair. The flowchart in
[Fig. 3](#fig-dataset-build) describes this process. First, we listed all
PB1–HA CDS pairs observed together in any isolate in the source corpus
(step 1). Only pairs absent from this list were allowed as negatives. We
applied this rule in the feasibility check (step 8) and the matched negative
draw (step 9), both described below.

<!-- Isolate eligibility, deduplication, and positive pair selection. -->
From the study population defined in [Section 2.1](#sec-study-population),
we identified the isolates eligible for each schema pair (steps 2 and 3).
For PB1–HA, an isolate is eligible if both its PB1 and HA CDS records pass
the length and gap-pattern filters for their respective proteins
([Section 2.2](#sec-protein-alignment)). The two CDSs from each eligible
isolate formed a positive pair. When multiple isolates contributed the same
pair of nucleotide sequences, we kept the first occurrence in the input
and used that isolate’s metadata for the pair (step 4). We used
Hopcroft–Karp (HK) matching to select the largest set of distinct positive
pairs in which each CDS occurred at most once in its respective slot (step 5).

<!-- Metadata group definition, minimum group size, and stratification. -->
A *metadata group* corresponds to one combination of host, HN subtype, and
collection year. For example, human H3N2 pairs from 2024 form one group
and human H3N2 pairs from 2023 form another. For each schema pair, we kept
groups with at least 20 HK-selected positives (step 6). We assigned each
positive to one of five test folds (step 7). Within each fold, we divided
the remaining positives into training and validation splits. We stratified
both assignments by metadata group.

<!--
Feasibility check, matched negatives, and assembly of the final splits.
Results: Section 3.3 and Table S1 report exclusions at step 8.
-->
A *matched negative* consists of two CDSs from the same metadata group
that do not occur together in any isolate in the source corpus (step 1).
We checked whether each group could supply one matched negative per
positive in every split (step 8). If a group failed this check in even one
split, we removed it from all splits of all five folds for that schema pair.
The other groups kept their assignments. We then drew the matched negatives
within each retained group and split (step 9). Each CDS used in a positive
appears exactly once among the negatives in the same slot. We combined the
positives and negatives in each split (step 10).

<!--
Figure 3 uses PB1–HA as the example. The slide and PNG are in figs/fig_dataset_build/.
-->
<figure id="fig-dataset-build">
  <img src="figs/fig_dataset_build/workflow.png" width="800" alt="Dataset construction for PB1–HA, from the source corpus and study population to the training, validation, and test splits.">
  <figcaption><strong>Figure 3. Dataset construction for one schema pair.</strong>
  The flowchart uses PB1–HA as an example. Step 1 covers the entire source
  corpus. Step 2 defines the study population by host, HN subtype, and
  collection year.
  <a href="#tab-supp-dataset-construction-counts">Table S1</a> gives the
  counts at successive stages for all 28 schema pairs.</figcaption>
</figure>

<!-- Source: “Dataset construction and size” in paper plan v2. -->


<a id="sec-model-training"></a>

### 2.4. Model Training and Evaluation

<!-- Model inputs, training data, and early stopping for each classifier. -->
In each of the five cross-validation folds, we fitted a separate LightGBM
classifier for each of the 28 schema pairs. The training and validation
sets included pairs from all metadata groups retained for that schema pair.
For each CDS pair, we concatenated the aligned codon features from slots A
and B ([Fig. 1c](#fig-study-overview)). LightGBM treated each feature as
categorical. We used validation AUC-ROC for early stopping. We capped
training at 5,000 boosting rounds and allowed 50 rounds without improvement
before stopping. [Table S6](#tab-supp-lightgbm-settings) lists the model
settings.

<!-- Test metrics and the decision threshold. -->
We used the predicted probabilities to calculate AUC-PR, AUC-ROC, and the
Brier score. Our primary test metric, AUC-PR, refers to average precision,
which we computed with scikit-learn’s `average_precision_score`. To calculate
F1 macro, precision, and recall, we classified a pair as positive when its
predicted probability exceeded 0.5 and as negative otherwise.

<!-- Classification outcomes and threshold-dependent metrics. Results: Figs. 6 and 7. -->
For observed pairs, positive predictions are true positives (TPs) and
negative predictions are false negatives (FNs). For matched negatives,
positive predictions are false positives (FPs) and negative predictions
are true negatives (TNs). Precision is the fraction of positive predictions
that are correct, TP/(TP + FP). Recall is the fraction of observed pairs
that the classifier identifies as positive, TP/(TP + FN). F1 macro is the
mean of the F1 scores for the two classes.

<!--
Two summaries of the same test predictions.
Results: Sections 3.4 and 3.5 report performance by schema pair and by
host–subtype combination, respectively (Figs. 6–8).
-->
We calculated test scores separately for each schema pair and fold. We used
all test pairs in the fold to calculate the six metrics. We also used the
same predictions to calculate AUC-PR for each host–subtype combination.
For this analysis, we pooled the predictions and labels for each combination
across collection years within the fold. We report the mean and sample
standard deviation (SD) across the five folds for both analyses.


<a id="sec-human-h3n2-2024"></a>

### 2.5. Analysis of Human H3N2 in 2024

<!--
Why we selected this group and what the comparison addresses.
The training and validation sets differ in both size and composition.
Source: ../docs/plans/2026-11-24_paper_plan_v2.md (Task 1A).
-->
We selected human H3N2 isolates collected in 2024 because they form the
largest metadata group by isolate count in the study population. We asked
how well the classifiers performed when we restricted training, validation,
and testing to this group. We also asked whether including pairs from other
groups in training and validation changed performance on the same test pairs.

<!--
The human H3N2 pairs from 2024 retain their original split assignments.
Results: Table S4 reports the shared test-pair counts for each schema pair.
-->
For each schema pair, we extracted the positive pairs and matched negatives
for human H3N2 in 2024 from the training, validation, and test splits of all
five folds. Each pair kept its original label, fold, and split assignment.

<!-- The two classifiers differ in the data used for training and validation. -->
In each fold, we fitted a second classifier using only the training and
validation pairs from this group (single-group model). The classifier
described in [Section 2.4](#sec-model-training) used those same pairs plus
pairs from the other retained groups (multi-group model). The training and
validation sets therefore differ in both size and composition. Both models
used the same settings. Each used its own validation split for early stopping.

<!--
Shared test pairs and direction of the paired difference.
Results: Section 3.6 and Fig. 9 compare AUC-PR across the five folds.
-->
We evaluated both models on the same human H3N2 test pairs from 2024.
Within each fold, we subtracted the single-group score from the multi-group
score. For each schema pair,
[Table S4](#tab-supp-paired-comparison) reports the mean and sample SD of the
five paired differences for AUC-PR, F1 macro, and AUC-ROC.


<a id="sec-training-negative-sensitivity"></a>

### 2.6. Sensitivity to the Choice of Training Negatives

<!-- Task 1B. Motivation and study population. Results: Section 3.7. -->
The training negatives in each fold represent one sample of the possible
matched negatives. We asked how much test performance varies when only
the choice of training negatives changes. To limit the computational cost
of fitting each classifier repeatedly, we restricted this analysis to the
smaller datasets for human H3N2 in 2024 described in
[Section 2.5](#sec-human-h3n2-2024).

<!-- Ten new draws for each schema pair and fold. Results: Table S5. -->
For each of the 28 schema pairs and each of the five folds, we drew ten
new sets of matched training negatives. Within each fold, we held the
training positives, validation pairs, test pairs, LightGBM settings, and
model seed fixed. We fitted one classifier per draw, for a total of 1,400
classifiers. We used the original single-group scores from
[Section 2.5](#sec-human-h3n2-2024) only as a reference.

<!-- Variation in test performance across draws within each fold. Results: Fig. 10 and Table S5. -->
For each schema pair and fold, we calculated the mean and sample SD of
test AUC-PR and F1 macro across the ten draws. We measured variation
within each fold because the training, validation, and test pairs also
change across folds. For each metric, we calculated the median,
interquartile range (IQR), and range of the 140 within-fold SDs
(28 schema pairs × 5 folds).

<!-- Comparisons across folds and between sets of schema pairs. Results: Fig. 10. -->
For each schema pair, we compared its five within-fold SDs of test AUC-PR
with the SD of the five original single-group scores
([Table S4](#tab-supp-paired-comparison)). We also compared the median
within-fold SD of test AUC-PR for the 13 schema pairs involving M1 or NS1
(65 SDs) with that for the other 15 schema pairs (75 SDs).

<!-- Variation in individual predictions by test label. Results: Table S5. -->
For each test pair, we calculated the sample SD of its ten predicted
probabilities. Within each schema pair and fold, we calculated the median
of these SDs separately for positive and negative test pairs. We then
subtracted the median for positive pairs from the median for negative
pairs. For each class, we calculated the median of the 140 class-specific
values. We also calculated the median of the 140 paired differences.


<!-- ### 2.7. Temporal Evaluation -->

<!--
Task 3. Generalization across years.

I exclude temporal evaluation because it introduces a separate scientific question.

Including temporal evaluation requires addressing additional methodological questions
concerning:

* Selection of training and test periods.
* Sequence overlap across periods.
* Changes in population composition over time.
* Interpretation of temporal interpolation versus extrapolation.
-->

<!--
The temporal evaluation addresses how well the classifiers distinguish
observed pairs from matched negatives in collection years excluded from
training and validation. The chronological order of the training and test
periods distinguishes the two evaluations. In *temporal extrapolation*, all
test years follow the last training year. In *temporal interpolation*, the
test years fall between two training periods.
-->

<!-- Dataset construction and collection years for each split.

[Describe which steps in [Fig. 3](#fig-dataset-build) applied to the entire
study population and which depended on the temporal split.] For temporal
extrapolation, we used [years] for training, [years] for validation, and
[later years] for testing. For temporal interpolation, we used [two periods]
for training, [years] for validation, and [intervening years] for testing.
-->

<!-- Test scores for a single temporal holdout.

Each temporal evaluation uses a single test set. For each schema pair, we
report AUC-PR for each test year and for all test years combined.
[Describe how the combined score was calculated.] Each evaluation yields
one score per schema pair for each period, so there is no fold-to-fold SD.
-->


<a id="sec-results"></a>

## 3. Results

<a id="sec-population-coverage"></a>

### 3.1. Population Coverage

<!--
Size of the study population after the metadata filters.
The denominator counts distinct assembly_id values in protein_final.parquet.
An isolate with several protein records is counted once.
[Population count record](../results/flu/July_2025/population_counts/Chicken+Duck+Human+Swine-H1N1+H3N2+H5N1-yr2010-2025/population_counts_manifest.json)
TODO: should we reveal 60,751 (56.0%) so bluntly? Should we omit the 108,530 number and report 60,751 w/o 56.0%?
-->
The July 2025 collection contains protein sequences from 108,530 distinct IAV
isolates. Of these, 60,751 (56.0%) meet the inclusion criteria for the study
population ([Section 2.1](#sec-study-population)).

<!--
Why 12 host–subtype combos appear in Fig. 4a but only 8 in Fig. 8.
[Population coverage in paper plan v2](../docs/plans/2026-11-24_paper_plan_v2.md#population-and-labels)
-->
The study population includes all 12 host–subtype combinations
([Fig. 4a](#fig-population-coverage)).
Human H3N2 accounts for the largest number of isolates (29,467).
Four combinations have relatively few isolates across all years combined
(2 chicken H1N1, 17 chicken H3N2, 37 human H5N1, and 16 swine H5N1).
For these four combinations, no individual year meets the minimum of 20
HK-selected positives for any schema pair ([Fig. 3](#fig-dataset-build),
step 6). The remaining eight combinations contribute test pairs to the
analysis in [Section 3.5](#sec-host-subtype-performance).

<!--
Variation in annual isolate counts and partial coverage of 2025.
[Counts underlying Fig 4](../results/flu/July_2025/population_counts/Chicken+Duck+Human+Swine-H1N1+H3N2+H5N1-yr2010-2025/isolate_counts.csv)
TODO:
* Check if the decline is due to the COVID-19 effects: lower monitoring, less people interaction, masks, etc. If so, find the evidence/references and cite.
* Instead of providing exact numbers such as 5,268 (which depend on our filters) consider focusing on trends and more around numbers.
-->
Annual isolate counts decline from 5,268 in 2019 to 1,540 in 2021 and
peak at 11,108 in 2024 ([Fig. 4b,c](#fig-population-coverage)).
The July 2025 release covers only part of 2025.

<!--
Figure 4 report: ../results/flu/July_2025/runs/manuscript_figure_labels_20261216_134753/report_info.json
TODO:
* Explain what's "eligibility check", or provide the section where it's described, or both. For example: "... 60,751 distinct isolates before the eligibility check for each schema pair (step 3 in Fig. 3)."
* 
-->

<figure id="fig-population-coverage">
  <table>
    <tr>
      <td rowspan="2" valign="middle"><strong>(a)</strong><br><img src="figs/fig_population_coverage/host_by_subtype.png" width="400" alt="Panel a. Isolate counts for the 12 host–subtype combinations across all collection years."></td>
      <td><strong>(b)</strong><br><img src="figs/fig_population_coverage/year_by_subtype.png" width="500" alt="Panel b. Annual isolate counts by HN subtype."></td>
    </tr>
    <tr>
      <td><strong>(c)</strong><br><img src="figs/fig_population_coverage/year_by_host.png" width="500" alt="Panel c. Annual isolate counts by host."></td>
    </tr>
  </table>
  <figcaption><strong>Figure 4. Study population by host, HN subtype, and collection year.</strong>
  Each panel counts the same 60,751 distinct isolates before the eligibility
  check for each schema pair.
  <strong>(a)</strong> Isolate counts by host and HN subtype pooled across 2010–2025.
  <strong>(b, c)</strong> Annual isolate counts by HN subtype and host,
  respectively. The number above each bar gives the annual total.
  The July 2025 release covers only part of 2025.</figcaption>
</figure>

<!--
<img src="../docs/results/figs/2026-11-12_full_population_isolates_per_year.png" width="600" alt="Study population isolates by collection year, 2010–2025">
-->


<a id="sec-alignment-results"></a>

### 3.2. CDS Lengths and Protein Alignment

<!--
How much CDS length varied before filtering and how many isolates with a
complete CDS for each protein were retained.
[Study-population counts](../docs/results/2026-11-09_protein_alignment.md#summary-across-proteins)
-->
The number of distinct lengths among complete CDSs ranges from 2 for NP and
M1 to 18 for PB2 and PB1 ([Table 1](#tab-cds-lengths-and-retention-by-protein)).
For each protein, the CDS length and gap-pattern filters, described in
[Section 2.2](#sec-protein-alignment), retain more than 97% of isolates with
a complete CDS for that protein. Retention is lowest for NS1 (97.37%).

<a id="tab-cds-lengths-and-retention-by-protein"></a>

**Table 1. CDS lengths and isolate retention by segment.** The count of distinct
CDS lengths considers complete CDSs before filtering. “Isolates retained” counts
isolates whose CDS passes both the length and gap-pattern filters
([Section 2.2](#sec-protein-alignment)). The percentage is relative to all
isolates with a complete CDS for that protein.

| Segment | Protein | Distinct CDS lengths | Isolates with a complete CDS | Isolates retained | Isolates retained (%) |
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
In [Section 2.2](#sec-protein-alignment), we discuss two reasons for aligning
proteins before encoding codons as features. [Figure 5](#fig-alignment-excerpts)
illustrates how alignment identifies corresponding residues and allows us to
retain sequences of different lengths. The HA sequences from H3N2 and H1N1
isolates in [Fig. 5a](#fig-alignment-excerpts) each have 566 residues before
alignment (1,701 nucleotides per CDS, including the stop codon), yet the
positions of their 15 internal gaps differ in the 581 column alignment.
In contrast, the NS1 sequences in [Fig. 5b](#fig-alignment-excerpts) comprise
two forms with 219 and 230 residues, translated from CDSs of 660 and 693
nucleotides, respectively. Both forms align without gaps through residue 219.
The shorter sequences have 11 trailing gaps in columns 220–230.

<!--
Figure 5 data: ../results/flu/July_2025/runs/alignment_excerpt_figure_20261210_183419/alignment_excerpt_cells.csv
Figure 5 report: ../results/flu/July_2025/runs/manuscript_figure_labels_20261216_134753/report_info.json
TODO:
* what does strip refer to?
* read the caption one more time.
-->

<figure id="fig-alignment-excerpts">
  <img src="figs/fig_alignment_excerpts/alignment_excerpts.png" width="700" alt="Two examples of protein alignments and the corresponding codon features. In HA, equal-length H3N2 and H1N1 proteins have internal gaps in different columns. In NS1, the shorter protein has trailing gaps, and the codon features place the stops in different columns.">
  <figcaption><strong>Figure 5. Protein alignment and codon features for HA and NS1.</strong>
  <strong>(a)</strong> Each HA sequence contains 566 residues before alignment.
  In the full 581-column alignment, each sequence has 15 internal gaps
  (<code>GAP</code>). The H3N2 and H1N1 sequences differ in the positions
  of these gaps. Across the study population defined in
  <a href="#sec-study-population">Section 2.1</a>, these two patterns
  account for 52.82% and 42.48%, respectively, of the unique HA CDSs
  entering the gap-pattern filter.
  <strong>(b)</strong> The 230- and 219-residue forms of NS1 account for 52.46%
  and 47.54%, respectively, of the retained unique NS1 CDSs across the study
  population. The longer form's stop codon occupies the added feature
  column 231, to the right of the dashed line. The shorter form has
  trailing gaps. Its stop codon occupies feature column 220, followed by
  <code>AFTER_STOP</code>.
  In each panel, darker blue indicates greater agreement among the six
  sequences at a given alignment column. Each strip shows the feature
  categories shared by the three sequences above it. The stop codon shown is
  from a representative CDS.</figcaption>
</figure>


<a id="sec-dataset-sizes"></a>

### 3.3. Dataset Sizes across Schema Pairs

<!-- Total dataset size in one fold and distinct positives across test folds. -->
We built datasets for all 28 schema pairs. The total number of pairs in the
training, validation, and test sets of each fold ranges from 17,928 for
M1–NS1 to 56,870 for PB2–PA ([Fig. 6a](#fig-overall-auc-pr-matrix)).
Each dataset contains equal numbers of positives and matched negatives, and
each positive appears in exactly one test fold.
[Table S1](#tab-supp-dataset-construction-counts) summarizes the number of
isolates and positive pairs at successive stages of dataset construction
for each schema pair.

<!-- Additional exclusions at the split feasibility check. -->
Only two schema pairs lost a metadata group at the split feasibility check
([Fig. 3](#fig-dataset-build), step 8). We excluded the Duck/H1N1/2012
metadata group for PB1–NP and the Duck/H1N1/2014 metadata group for
NP–M1. Each exclusion removed 20 positives.


<a id="sec-performance-by-schema-pair"></a>

### 3.4. Classification Performance across Schema Pairs

<!-- AUC-PR summarizes ranking performance across decision thresholds. -->
AUC-PR summarizes the trade-off between precision and recall across different
decision threshold values. The preferred decision threshold may vary across
applications depending on the consequences associated with false positives and
false negatives.

<!--
AUC-PR across schema pairs using all test pairs in each fold.
Source: ../docs/plans/2026-11-24_paper_plan_v2.md, “Performance per schema pair”.
-->
Across the 28 schema pairs, mean test AUC-PR ranges from 0.804 for M1–NS1 to
0.895 for PB2–PB1 ([Fig. 6b](#fig-overall-auc-pr-matrix)). The bottom two
rows of the matrix contain the 13 schema pairs involving M1 or NS1. All 13
have lower mean AUC-PR than the other 15 schema pairs (0.804–0.843 and
0.862–0.895, respectively). These 13 schema pairs also have the smallest
datasets ([Fig. 6a](#fig-overall-auc-pr-matrix)).

<!-- How the same 13 schema pairs compare on the other four performance metrics. -->
The same 13 schema pairs have higher mean Brier scores, indicating larger
mean squared differences between predicted probabilities and observed labels
([Fig. 6c](#fig-overall-auc-pr-matrix)). At the decision threshold of 0.5,
the classifiers for these 13 schema pairs also have lower precision,
recall, and F1 macro ([Fig. 6d–f](#fig-overall-auc-pr-matrix)).
[Table S3](#tab-supp-performance-by-schema-pair) reports all six metrics,
including AUC-ROC.

<!--
Class balance and the proportion of positive predictions at the 0.5 threshold.
Source: ../results/flu/July_2025/runs/test_score_plots_20261214_235433/test_scores.csv
For each schema pair, average the five fold proportions. In each balanced
test fold, the proportion predicted positive equals 0.5 × recall / precision.
TODO:
* Is it necessary to say every time "matched" when we refer to negatives?
-->
Each test set contains equal numbers of positives and negatives.
At the 0.5 threshold, the mean percentage of test pairs that the classifiers
label as positive ranges from 58.4% to 61.0% across schema pairs.
In all five folds for every schema pair, FPs outnumber FNs, and therefore
recall exceeds precision.
The difference between mean recall and mean precision ranges from 13.7 to 16.5
percentage points ([Fig. 6e,f](#fig-overall-auc-pr-matrix)).

<!-- AUC-PR matrix report: ../results/flu/July_2025/runs/multigroup_auc_pr_blues_20261211_093452/report_info.json -->
<!-- Count, Brier, and F1 macro matrices: ../results/flu/July_2025/runs/schema_pair_metric_matrices_20261214_135157/report_info.json -->
<!-- Precision and recall matrices: ../results/flu/July_2025/runs/precision_recall_labels_20261214_142030/report_info.json -->

<figure id="fig-overall-auc-pr-matrix">
  <table>
    <tr>
      <td valign="top"><strong>(a)</strong><br>
      <img src="figs/fig_dataset_sizes/schema_pair_dataset_sizes.png" width="425" alt="Panel a. Lower-triangle matrix of total labeled pairs per fold for all 28 schema pairs."></td>
      <td valign="top"><strong>(b)</strong><br>
      <img src="figs/fig_multi_group_performance/auc_pr_overall_matrix.png" width="420" alt="Panel b. Lower-triangle matrix of mean test AUC-PR and sample standard deviation for all 28 schema pairs."></td>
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
  <figcaption><strong>Figure 6. Dataset size and classification performance by schema pair.</strong>
  Each cell below the diagonal represents one schema pair.
  The columns and rows identify the proteins in slots A and B, respectively.
  <strong>(a)</strong> Total number of positives and matched negatives in
  the training, validation, and test sets combined. For a given schema pair,
  this total is the same in every fold.
  <strong>(b–f)</strong> We calculated each score using all test pairs in
  a fold. Cells show the mean ± sample standard deviation across five folds.
  <strong>(b)</strong> AUC-PR (average precision) and <strong>(c)</strong>
  Brier score use predicted probabilities. <strong>(d)</strong> F1 macro,
  <strong>(e)</strong> precision, and <strong>(f)</strong> recall use a
  decision threshold of 0.5. Precision and recall refer to the positive class.
  Lower Brier scores and higher values of the other metrics indicate better
  performance.</figcaption>
</figure>

<!--
Similar differences between recall and precision can accompany different error rates.
TODO:
* Check if it makes sense to define FPR and FNR.
-->
To better understand the difference between recall and precision, we took
a closer look at PB2–PB1 and PB2–M1 ([Fig. 7](#fig-precision-recall-analysis)).
For both schema pairs, recall exceeds precision by approximately 14 percentage points.
In [Fig. 7a,b](#fig-precision-recall-analysis), the orange area to the right
of the 0.5 threshold (FPs) is larger than the teal area to its left (FNs).

<!-- Differences in class overlap and error rates at the same threshold. -->
Despite the similar gaps between recall and precision, the predicted
probability distributions for the two classes overlap more for PB2–M1
than for PB2–PB1, particularly near the threshold. Both the false positive
and false negative rates are higher for PB2–M1. For example, the false
negative rate is more
than twice as high for PB2–M1 (10.3%) as for PB2–PB1 (4.8%)
([Fig. 7e,f](#fig-precision-recall-analysis)).

<!-- How precision and recall vary across thresholds in the two examples. -->
For both schema pairs, the precision–recall curves largely overlap across the
five folds ([Fig. 7c,d](#fig-precision-recall-analysis)). Precision drops
sharply as recall approaches 1.0. The curves are flatter to the left of the
purple circles, which mark the 0.5 threshold. For PB2–PB1, increasing
precision from approximately 0.81 to 0.87 comes at the cost of decreasing
recall from 0.95 to 0.80. A different decision threshold can bring
precision and recall closer together.

<!-- Figure 7 report: ../results/flu/July_2025/runs/precision_recall_analysis_20261215_175143/report_info.json -->

<figure id="fig-precision-recall-analysis">
  <img src="figs/fig_precision_recall_analysis/precision_recall_analysis.png" width="900" alt="Predicted probabilities, precision–recall curves, and confusion matrices for PB2–PB1 and PB2–M1. At the 0.5 threshold, false positives outnumber false negatives for both schema pairs. PB2–M1 has higher error rates for both classes.">
  <figcaption><strong>Figure 7. Predicted probabilities, precision–recall curves, and confusion matrices for PB2–PB1 and PB2–M1.</strong>
  The left and right columns include all test pairs for PB2–PB1 and PB2–M1,
  respectively. Positives (Pos) are CDS pairs observed in the same isolate.
  Negatives (Neg) are matched pairs absent from the source corpus.
  <strong>(a, b)</strong> Each bin shows the percentage of each class in
  that probability interval, averaged across the five test folds. The
  vertical dashed line marks the decision threshold of 0.5.
  <strong>(c, d)</strong> Each curve represents one fold. Purple circles
  mark precision and recall at the 0.5 threshold. The horizontal dashed
  line marks the baseline precision of 0.5. The annotations give the mean
  AUC-PR (average precision) and the mean precision and recall at the 0.5
  threshold across the five folds.
  <strong>(e, f)</strong> Rows indicate the test labels and columns indicate
  the predictions at the 0.5 threshold. From left to right, the top row
  shows true negatives (TNs) and false positives (FPs), and the bottom row
  shows false negatives (FNs) and true positives (TPs). We calculated
  percentages within each row for each fold. Each cell shows the mean
  percentage across the five folds.</figcaption>
</figure>


<a id="sec-host-subtype-performance"></a>

### 3.5. Performance by Host and HN Subtype

<!-- TODO: Read (I skipped it) -->

<!-- The same test predictions summarized by host and HN subtype. -->
To examine how predictive performance varies across hosts and HN subtypes,
we analyzed the test predictions used in [Fig. 6b](#fig-overall-auc-pr-matrix)
separately for each host–subtype combination. For each schema pair and fold,
the classifier that generated these predictions used pairs from all retained
metadata groups for training and validation. Each of the first eight columns
in [Fig. 8](#fig-multi-group-performance) reports performance on test pairs
from a single host–subtype combination, pooled across collection years.
The rightmost column repeats the scores for all test pairs shown in
[Fig. 6b](#fig-overall-auc-pr-matrix).

<!-- Range of scores and median performance across schema pairs. -->
Across the eight host–subtype combinations and 28 schema pairs, mean test
AUC-PR ranges from 0.662 for PA–NP in duck H3N2 to 0.922 for PB2–PA in
swine H1N1. The bottom row of [Fig. 8](#fig-multi-group-performance) shows
the median AUC-PR across schema pairs for each combination. All four human
and swine combinations have higher medians (0.857–0.892) than any of the
four chicken and duck combinations (0.747–0.826).

<!-- Representation of human and swine pairs in the test sets. -->
Depending on the schema pair, human and swine pairs account for 93.6% to
95.5% of all test pairs across the five folds
([Table S2](#tab-supp-test-pair-counts)).
Swine H1N1 has the highest median AUC-PR (0.892), although its median
number of test pairs is less than half that of either human combination.

<!-- Variation in AUC-PR across folds in relation to the number of test pairs. -->
AUC-PR generally varies more across folds for combinations with fewer test
pairs. For example, duck H3N2 has 46–134 test pairs per schema pair across
the five folds, compared with 5,546–25,324 for human H3N2. Across the 28
schema pairs, the median fold-to-fold SD of AUC-PR is 0.130 for duck H3N2
and 0.010 for human H3N2
([Fig. 8](#fig-multi-group-performance)).

<!-- Figure data: ../results/flu/July_2025/runs/host_subtype_auc_pr_20261218_061248/auc_pr_by_host_subtype.csv -->
<!-- Figure report: ../results/flu/July_2025/runs/host_subtype_auc_pr_20261218_061248/report_info.json -->

<figure id="fig-multi-group-performance">
  <img src="figs/fig_multi_group_performance/auc_pr_by_host_subtype.png" width="800" alt="Mean test AUC-PR and sample standard deviation for 28 schema pairs by host and HN subtype. The All test pairs column repeats the scores from Figure 6b. The bottom row shows the median across schema pairs.">
  <figcaption><strong>Figure 8. Test AUC-PR by host and HN subtype.</strong>
  For each schema pair and fold, all columns use predictions from the same
  classifier, trained and validated using pairs from all retained metadata
  groups. Each of the first eight columns includes only test pairs from the
  indicated host–subtype combination across collection years. For the last
  column (“All test pairs”), we calculated AUC-PR using all test predictions
  and labels in the fold (<a href="#fig-overall-auc-pr-matrix">Fig. 6b</a>).
  Each schema-pair cell shows the mean AUC-PR ± sample standard deviation
  across the five folds. Schema pairs are ordered by decreasing mean
  AUC-PR in the “All test pairs” column. The thin horizontal line separates
  the 13 schema pairs involving M1 or NS1 (below the line) from the other 15.
  The row below the thicker line gives the median of the 28 means in each
  column.
  <a href="#tab-supp-test-pair-counts">Table S2</a> gives the corresponding
  test-pair counts.</figcaption>
</figure>


<a id="sec-human-h3n2-2024-performance"></a>

### 3.6. Performance on Human H3N2 Test Pairs from 2024

<!-- Change the training and validation data while holding the test pairs fixed. -->
The "human H3N2" column in [Fig. 8](#fig-multi-group-performance) includes
test pairs from multiple collection years. Next, we focused on test pairs
derived from human H3N2 isolates collected in 2024.
We asked whether adding pairs from other metadata groups to the training and
validation sets would change performance on these test pairs.
For each schema pair and fold, we compared two classifiers on the same
test pairs. The classifier in [Fig. 8](#fig-multi-group-performance) used
all retained metadata groups for training and validation (*multi-group*
model). The second classifier used only pairs from this group
(*single-group* model).

<!-- Performance within the selected group and differences between models. -->
Across the 28 schema pairs, mean test AUC-PR for the single-group model
ranges from 0.666 for M1–NS1 to 0.925 for PB1–HA
([Fig. 9a](#fig-paired-model-comparison) and
[Table S4](#tab-supp-paired-comparison)). On the same test pairs, the
multi-group model has higher mean AUC-PR for 23 schema pairs.
The median absolute difference in mean AUC-PR is 0.018.
The largest differences favoring the multi-group and single-group models are
0.098 for PA–NS1 and 0.010 for PB2–PA,
respectively.

<!-- The 13 schema pairs involving M1 or NS1 in the two evaluations.
TODO:
* Do we really need the openning "On human H3N2 test pairs from 2024" as this entire
  section discusses this population?
* Should we rank the pairs similar to Fig 9, so that this would be more visible?
-->
On human H3N2 test pairs from 2024, the multi-group model has higher mean
AUC-PR for all 13 schema pairs involving M1 or NS1
([Fig. 9a](#fig-paired-model-comparison)). These same 13 schema pairs rank
lowest by mean AUC-PR on all test pairs
([Fig. 6b](#fig-overall-auc-pr-matrix)).

<!-- Similar mean differences can vary in direction across folds.
TODO:
* This para should start with a gentler into to what Fig. 9b is.
-->
For 17 of the 28 schema pairs, each model scores higher in at least one fold
([Fig. 9b](#fig-paired-model-comparison)). For example, the multi-group
model scores 0.039 higher on average for both HA–M1 and PB1–NS1. For HA–M1,
all five circles lie to the right of zero, indicating higher AUC-PR for the
multi-group model in every fold. For PB1–NS1, one circle lies to the left
of zero. In that fold, the single-group model scores 0.009 higher.

<!-- Figure data: ../results/flu/July_2025/runs/paired_model_auc_pr_no_sd_20261218_061248/paired_auc_pr.csv -->

<figure id="fig-paired-model-comparison">
  <img src="figs/fig_human_h3n2_2024_comparison/paired_auc_pr.png" width="800" alt="Mean AUC-PR on the same human H3N2 test pairs from 2024 for models trained and validated with or without additional metadata groups. The second panel shows the five paired differences and their mean for each schema pair.">
  <figcaption><strong>Figure 9. Performance on human H3N2 test pairs from 2024.</strong>
  For each schema pair and fold, both models scored the same test pairs.
  The single-group model used only human H3N2 pairs from 2024 for training
  and validation. The multi-group model used the same training and validation
  pairs plus pairs from all other retained metadata groups.
  <strong>(a)</strong> Connected circles show mean test AUC-PR across
  the five folds for the single-group model (open orange circles) and
  multi-group model (filled blue circles).
  <strong>(b)</strong> Open circles show the AUC-PR difference in each
  fold (multi-group − single-group). Diamonds show the mean difference.
  Values to the right of zero favor the multi-group model.
  Both panels follow the schema-pair order in
  <a href="#fig-multi-group-performance">Fig. 8</a>. The horizontal line
  separates the 13 schema pairs involving M1 or NS1 (below the line)
  from the other 15.
  <a href="#tab-supp-paired-comparison">Table S4</a> reports the scores,
  sample standard deviations, and shared test-pair counts.</figcaption>
</figure>


<a id="sec-training-negative-sensitivity-results"></a>

### 3.7. Sensitivity to the Choice of Training Negatives <!-- Task 1B -->

<!-- Variation across draws of training negatives and comparison with the original folds. -->
We examined how much test AUC-PR varies across draws of training negatives
for human/H3N2/2024. Across the 28 schema pairs and five folds,
the 140 within-fold SDs range from 0.0029 (for HA–NA) to 0.0547 (for M1–NS1),
with a median of 0.0138. The five blue circles in each row of
[Fig. 10](#fig-training-negative-sensitivity) represent the within-fold SDs
for one schema pair. Within each fold, only the training negatives change.
To put this variation in context, the orange diamonds show the SD across
the five original folds, where the training, validation, and test pairs
all change. For 27 of the 28 schema pairs, the across-fold SD exceeds the
within-fold SD in at least four of the five folds.

<!-- Figure data: ../results/flu/July_2025/runs/training_negative_sensitivity_20261218_061248/auc_pr_sensitivity.csv -->
<figure id="fig-training-negative-sensitivity">
  <img src="figs/fig_training_negative_sensitivity/auc_pr_sensitivity.png" width="700" alt="Five blue circles per schema pair show the SD of test AUC-PR across ten draws in each fold. The 13 schema pairs involving M1 or NS1 appear below the horizontal line and generally have larger SDs.">
  <figcaption><strong>Figure 10. Sensitivity of test AUC-PR to the choice of training negatives.</strong>
  Each row shows one schema pair. Each of the five blue circles shows the
  sample SD of test AUC-PR across ten draws within one fold
  (<a href="#tab-supp-training-negative-sensitivity">Table S5</a>).
  Overlapping circles appear darker.
  The filled diamond shows the SD of test AUC-PR across the five original
  folds for the single-group model, as reported in
  <a href="#tab-supp-paired-comparison">Table S4</a>.
  The right column gives the mean test AUC-PR across all 50 fits
  (5 folds × 10 draws). Schema pairs follow the same order as in
  <a href="#fig-multi-group-performance">Fig. 8</a>. The horizontal line
  separates the 13 schema pairs involving M1 or NS1 (below the line)
  from the other 15.</figcaption>
</figure>

<!-- The 13 schema pairs with the lowest mean AUC-PR also show greater variation across draws. -->
The 13 schema pairs involving M1 or NS1 have the lowest mean AUC-PR in
both [Fig. 6b](#fig-overall-auc-pr-matrix) and
[Fig. 10](#fig-training-negative-sensitivity). The median within-fold SD
of AUC-PR for these 13 schema pairs is approximately 2.5 times that for
the other 15 schema pairs (0.0201 vs. 0.0082).

<!-- Variation in predicted probabilities for positive and negative test pairs. -->
[Table S5](#tab-supp-training-negative-sensitivity) reports the median SD
of individual predicted probabilities for each class within each schema
pair and fold. Across the 140 rows, the median is 0.0386 for positive
test pairs and 0.0474 for negative test pairs. The median SD is higher
for negative pairs in 131 of the 140 comparisons (93.6%). The median
paired difference (negative minus positive) is 0.0064.


<!-- ### 3.8. Temporal Evaluation -->

<!--
Task 3. The third scientific question concerns generalization across years.

At this point, I exclude this. See the rationale in the Methods comment
on generalization across years.
-->

<!-- Temporal extrapolation across schema pairs and later collection years.

For temporal extrapolation, AUC-PR for all test years combined ranges from
[minimum] to [maximum] across the [number] schema pairs. [Summarize the
main pattern across later collection years and any notable exception.]
-->

<!-- Temporal interpolation across schema pairs and intervening collection years.

For temporal interpolation, [summarize performance across schema pairs and
intervening collection years].
-->

<!-- [supp] Test-pair counts and scores for each temporal evaluation.

Supplementary Table [number] reports the number of test pairs and AUC-PR
for each schema pair by test year and for all test years combined.
-->


<!--
### 3.9. [Optional or Supp] Feature Importance

- Gain, SHAP and permutation importance (`plot_site_importance.py`)
- Shuffle and refit: shuffle the top-N gain-ranked sites in train, val and
  test, retrain, and report the share of above-chance AUC-ROC lost
  (`plot_site_shuffle_refit.py`).
-->



<a id="sec-discussion"></a>

## 4. Discussion

<!-- Explain what the results mean and why they matter to a reader outside our field. -->

<a id="sec-variation-in-performance"></a>

### 4.1. Variation in Performance across Schema Pairs, Hosts, and Subtypes

<!-- Overall ranking performance and the limits of the comparison across schema pairs. -->
Across all 28 schema pairs, the classifiers generally rank observed pairs
above matched negatives ([Fig. 6b](#fig-overall-auc-pr-matrix)).
The 13 schema pairs involving M1 or NS1 have both the lowest AUC-PR scores
and the smallest datasets. Because the proteins and the dataset sizes vary
together, this comparison alone cannot establish how much of the difference
in performance is attributable to dataset size.

<!-- Why recall exceeds precision despite equal numbers of positives and negatives. -->
Equal numbers of positive and negative test pairs do not imply equal precision
and recall. Both metrics have the same numerator (TP). At the 0.5 threshold,
FPs outnumber FNs for every schema pair. Consequently, the denominator for
precision (TP + FP) exceeds the denominator for recall (TP + FN). For example,
the mean rates for PB2–PB1 ([Fig. 7e](#fig-precision-recall-analysis))
correspond to about 95 TPs and 5 FNs per 100 observed pairs and 22 FPs and
78 TNs per 100 matched negatives. The classifier thus identifies 95 of the 100
observed pairs (recall ≈ 0.95), and 95 of its 117 positive predictions are
correct (precision ≈ 0.81).

<!-- The preferred balance between precision and recall depends on the application. -->
We used a threshold of 0.5 as a common reference across schema pairs.
Although adjusting the decision threshold can bring precision and recall
closer together, the preferred balance depends on the application and the
consequences associated with FPs and FNs. For example, when reviewers
can examine only a small number of predicted positives, they
may favor higher precision. When missing an observed pair is more costly
than reviewing additional candidates, they may favor higher recall. The
precision–recall curves show how much recall decreases for a given gain in
precision ([Fig. 7c,d](#fig-precision-recall-analysis)).

<!-- What the overall scores conceal and how test set size affects their interpretation. -->
Most test pairs come from human and swine isolates
([Table S2](#tab-supp-test-pair-counts)). Consequently, the scores for all
test pairs in [Fig. 6b](#fig-overall-auc-pr-matrix) give little indication
of the lower median AUC-PR for chicken and duck pairs
([Fig. 8](#fig-multi-group-performance)). When a test fold contains few
observed pairs, each carries more weight in the calculation of average
precision. This may help explain why AUC-PR varies more across folds for
duck H1N1 and H3N2. The greater variability alone does not explain why
these two combinations also have lower mean scores.

<a id="sec-human-h3n2-2024-training-and-validation"></a>

### 4.2. Training and Validation Data for Human H3N2 in 2024 <!-- Task 1 -->

<!-- Task 1A. Keep the AUC-PR and F1 macro comparisons separate. -->
[Discuss the differences in mean AUC-PR on human H3N2 test pairs from
2024 ([Fig. 9](#fig-paired-model-comparison)). Cite
[Table S4](#tab-supp-paired-comparison) for any comparison of F1 macro.]

<!-- Task 1B. Interpret the sensitivity results in Section 3.7 and Fig. 10. -->
[Discuss the variation in scores and individual predictions when only the
training negatives changed.]

<!-- Temporal Generalization -->

<!-- Interpret the temporal results within the study population.

[Explain what the results suggest about performance in later collection
years. If reported, discuss performance in the intervening years separately.]
-->

<!-- Scope of the temporal evaluation and the role of cohort selection.

The temporal evaluation addresses generalization across collection years
within the study population. [Explain how the use of information from the
full collection period in dataset construction limits conclusions about
performance at an earlier point in time.] [Clarify what the observed
sequence overlap allows us to conclude about previously unseen sequences.]
-->

<a id="sec-findings-in-context"></a>

### 4.3. Findings in Context

<!-- - Here we can go into more detail that we avoided putting in the Intro.
- Compare our results with other people's results (if applicable)
- Do our results confirm other's results or contrast it? -->

First, check whether studies of metagenomic binning in IAV or other
segmented viruses have addressed whether segments came from the same genome.
Use comparable studies to discuss how their questions and results relate to
ours, or draw on binning studies in bacteria and other organisms for context
if the search finds no direct comparison.

<a id="sec-strengths-and-limitations"></a>

### 4.4. Strengths and Limitations

<!-- Explain which comparisons the study design supports and where uncertainty remains. -->

<!-- What a false positive means under the study's definition of a negative pair. -->
**Meaning of a negative label.** A negative label means that no isolate in the
source corpus contains both CDSs of the generated pair. We count a false
positive when a classifier labels such a pair as positive. Whether
the two CDSs are biologically compatible remains unknown.

**Population coverage.** Performance outside the study population remains
untested, including for H1N2 in swine and H9N2 in poultry
[@aphis-swine-influenza; @who-avian-influenza].

**Generalization to later years.** We stratified the cross-validation splits
by host, HN subtype, and collection year. For example, both models evaluated
on human H3N2 test pairs from 2024 ([Fig. 9](#fig-paired-model-comparison))
also used human H3N2 pairs from 2024 for training and validation. Our results
therefore leave open how well classifiers trained and validated on earlier
years alone would perform on isolates collected in later years.

**What the comparisons establish.** Explain how matching negatives makes the
two endpoints agree on host, HN subtype, and collection year for both labels.
In [Fig. 9](#fig-paired-model-comparison), identical test pairs allow a
direct comparison, while the size and composition of the training and
validation sets change together.

**Scope of the proof of concept.** Discuss what the study establishes for separate
classifiers trained on codon features from the protein alignments. Leave open whether one classifier
could serve all schema pairs and how scores would change with another sequence
representation, such as k-mers.

<a id="sec-future-work"></a>

### 4.5. Future Work

For genomic surveillance, an important question is how predictive performance
changes over time as new isolates are collected. Future studies could
restrict training and validation to isolates collected through a given
year and evaluate the same classifiers separately for each subsequent
collection year.

<!--
Topic: Using the classifier to flag public records for curation.

Refs:
- https://www.ncbi.nlm.nih.gov/labs/virus/vssi/docs/help/. "Submitters can support the creation of accurate groups by ensuring that the appropriate metadata fields match exactly among all the segments submitted from the same sample."
- https://academic.oup.com/nar/article/45/D1/D482/2605702. "descriptors that provide information about the source of nucleotide sequences are notoriously inconsistent." The authors subsequently describe their efforts to standardize metadata extracted from GenBank records.
- 
-->

<!-- v1 -->
A classifier that scores segment pairs could be used to flag public records for
review. A segment that does not match the rest of the genome may indicate a
mis-assembled record or mislabeled metadata. The classifier predicts whether two
segments came from the same isolate, and it does not predict the host, subtype or
collection year, so a low score marks a record to re-examine rather than naming
the field that is wrong.

<!-- v2 -->
NCBI Virus groups influenza genome segments from the same sample by matching
metadata across sequence records (NCBI Virus, “Virus Segment Grouping”).
Inconsistent descriptions of the source of a sequence have been documented in
GenBank (Hatcher et al., 2017).
Future work could evaluate whether scores for pairs of coding sequences help
curators identify records that warrant review when the metadata are inconsistent.
This evaluation would require records with independently verified segment
assignments. A low score alone would be insufficient to establish that two
segments were incorrectly grouped.

<a id="sec-conclusion"></a>

## 5. Conclusion
<!-- - Restate our main findings
- Give a final take-home message -->

Close with what the study shows about using two coding sequences to recognize
an observed same-isolate pair, and why the schema pair matters when interpreting
a score.



<a id="sec-supplementary-materials"></a>

## Supplementary Materials

<!--
Supplementary material to consider: retention by metadata group and detailed
length and gap-pattern tables, including the PB2 example in the source report.
-->

<a id="sec-supp-dataset-construction-counts"></a>

### S1. Dataset Construction Counts

<a id="tab-supp-dataset-construction-counts"></a>

<!-- Schema-pair numbers remain fixed when the display order changes. -->
`[supp]` **Table S1. Isolates and positive pairs at each stage of dataset construction.**
Each schema pair has the same number (#) in
Tables [S1](#tab-supp-dataset-construction-counts)–[S5](#tab-supp-training-negative-sensitivity)
and in [Fig. 8](#fig-multi-group-performance),
[Fig. 9](#fig-paired-model-comparison), and [Fig. 10](#fig-training-negative-sensitivity).
“Pair ID” gives the segment numbers in slot order. For example, 2-4 denotes
PB1–HA ([Table 1](#tab-cds-lengths-and-retention-by-protein)).

<!-- Counts at successive stages of dataset construction for each schema pair. -->
Each row follows one schema pair from eligible isolates to test positives
across the five folds ([Fig. 3](#fig-dataset-build)). “Distinct positives”
counts each observed CDS pair once. Among the positives selected by
Hopcroft–Karp (HK) matching, each CDS occurs at most once in its respective
slot. The last two columns give the numbers of positives remaining after
the metadata group minimum and the split feasibility check, respectively.
Each retained positive appears in exactly one test fold. Because each
dataset contains equal numbers of positive pairs and matched negatives,
the total number of pairs shown in [Fig. 6a](#fig-overall-auc-pr-matrix)
is twice the number of test positives reported in the last column.

| # | Pair ID | Schema pair | Eligible isolates | Distinct positives | HK-selected positives | After group minimum | Test positives |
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

<a id="sec-supp-test-pair-counts"></a>

### S2. Test Pair Counts by Host and HN Subtype

<a id="tab-supp-test-pair-counts"></a>

<!-- Counts corresponding to the scores in Fig. 8. -->
`[supp]` **Table S2. Test-pair counts by schema pair, host, and HN subtype.**
Each row gives the number of test pairs for one schema pair across
the five folds. Each host–subtype column combines counts across collection years.
The “Total” column sums the eight counts in each row and corresponds to
the “All test pairs” column in [Fig. 8](#fig-multi-group-performance).
Each count includes equal numbers of positives and matched negatives, so
the total is twice the number of test positives in
[Table S1](#tab-supp-dataset-construction-counts).

<!-- How the metadata group minimum relates to the smallest counts. -->
Each retained metadata group contributes at least 40 test pairs across the
five folds because it includes at least 20 HK-selected positives and one
matched negative per positive. The smallest counts in the table are 46 test
pairs for duck H3N2. In each case, all 23 positives and 23 matched negatives
come from a single collection year (2011).

<!--
Source: metadata_group_counts.csv and test_metrics_by_metadata.csv for the
28-pair run documented in ../docs/plans/2026-11-24_paper_plan_v2.md.
-->

| # | Pair ID | Schema pair | Human H1N1 | Human H3N2 | Swine H1N1 | Swine H3N2 | Chicken H5N1 | Duck H1N1 | Duck H3N2 | Duck H5N1 | Total |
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

<a id="sec-supp-performance-by-schema-pair"></a>

### S3. Performance by Schema Pair on All Test Pairs

<a id="tab-supp-performance-by-schema-pair"></a>

<!-- Scores for all test pairs in each fold, including AUC-ROC. -->
`[supp]` **Table S3. Classification metrics across the five test folds for each schema pair.**
This table reports the five metrics in
[Fig. 6b–f](#fig-overall-auc-pr-matrix) and AUC-ROC. For each schema pair,
we calculated the scores using all test pairs in each fold. Values are
means ± sample standard deviations across the five folds. F1 macro,
precision, and recall use a decision threshold of 0.5. Precision and
recall refer to the positive class.

<!-- What the test and feature counts include. -->
“Test positives” counts distinct positives across the five test folds.
[Table S2](#tab-supp-test-pair-counts) gives the total number of test pairs,
including matched negatives. “Features” counts the codon features from
both slots combined.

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

<a id="sec-supp-paired-comparison"></a>

### S4. Paired Comparison on Human H3N2 Test Pairs from 2024

<a id="tab-supp-paired-comparison"></a>

<!-- Training and validation data for the two models and their shared test pairs. -->
`[supp]` **Table S4. Model scores and paired differences on human H3N2 test pairs from 2024.**
Both models scored the same human H3N2 test pairs from 2024 in each
fold ([Fig. 9](#fig-paired-model-comparison)). The single-group model (SG)
used only human H3N2 pairs from 2024 for training and validation. The
multi-group model (MG) used the same training and validation pairs plus
pairs from all other retained metadata groups. Test-pair counts sum over
the five folds and include equal numbers of positives and matched negatives.

<!-- Direction and precision of the paired differences. -->
For AUC-PR, F1 macro, and AUC-ROC, we subtracted the SG score from the MG
score within each fold before rounding. Positive differences favor the
multi-group model. Scores and differences are means ± sample standard
deviations across the five folds. F1 macro uses a decision threshold of
0.5. For PA–HA, both mean AUC-PR values round to 0.894, although the mean
paired difference is −0.0004.

<!--
AUC-PR source: ../results/flu/July_2025/runs/paired_model_auc_pr_no_sd_20261216_105335/paired_auc_pr.csv
Other metrics: ../results/flu/July_2025/runs/task2_28p_aligned_codon_matched_20261126_101242_lgbm_20261126_103606_metadata_report/task1a_paired_summary.csv
The source reports SG minus MG for F1 macro and AUC-ROC. Negate the mean differences for this table.
-->

| # | Pair ID | Schema pair | Test pairs | SG AUC-PR | MG AUC-PR | AUC-PR difference | SG F1 macro | MG F1 macro | F1 macro difference | AUC-ROC difference |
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

<a id="sec-supp-training-negative-sensitivity"></a>

### S5. Sensitivity to the Choice of Training Negatives

<a id="tab-supp-training-negative-sensitivity"></a>

<!-- One row per schema pair and fold. Source: ../results/flu/July_2025/runs/training_negative_redraw_20261217_192109/redraw_by_pair_fold.csv -->
`[supp]` **Table S5. Variation across ten draws of training negatives for human H3N2 in 2024.**
Each row corresponds to one blue circle in
[Fig. 10](#fig-training-negative-sensitivity). Test AUC-PR and F1 macro
are means ± sample SDs across the ten draws within a fold. The last two
columns give the median SD of individual predicted probabilities for
positive and negative test pairs, respectively. We used unrounded values
for all comparisons.

<!-- Distribution of the within-fold SDs of F1 macro. -->
Across all 140 rows, the median within-fold SD of test F1 macro is
0.0187 (IQR, 0.0109–0.0260). The SDs range from 0.0053 to 0.0559.

| # | Pair ID | Schema pair | Fold | AUC-PR | F1 macro | Median SD, positive pairs | Median SD, negative pairs |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1-2 | PB2-PB1 | 0 | 0.9107 ± 0.0088 | 0.8749 ± 0.0120 | 0.0544 | 0.0648 |
| 1 | 1-2 | PB2-PB1 | 1 | 0.9103 ± 0.0055 | 0.8926 ± 0.0086 | 0.0789 | 0.0944 |
| 1 | 1-2 | PB2-PB1 | 2 | 0.9130 ± 0.0171 | 0.9023 ± 0.0259 | 0.0938 | 0.1096 |
| 1 | 1-2 | PB2-PB1 | 3 | 0.9015 ± 0.0078 | 0.8967 ± 0.0062 | 0.0461 | 0.0494 |
| 1 | 1-2 | PB2-PB1 | 4 | 0.9554 ± 0.0031 | 0.9090 ± 0.0093 | 0.0667 | 0.0815 |
| 2 | 1-3 | PB2-PA | 0 | 0.9153 ± 0.0055 | 0.8551 ± 0.0133 | 0.0543 | 0.0628 |
| 2 | 1-3 | PB2-PA | 1 | 0.8896 ± 0.0068 | 0.8235 ± 0.0109 | 0.0452 | 0.0499 |
| 2 | 1-3 | PB2-PA | 2 | 0.8613 ± 0.0133 | 0.8081 ± 0.0196 | 0.0634 | 0.0719 |
| 2 | 1-3 | PB2-PA | 3 | 0.8753 ± 0.0041 | 0.8278 ± 0.0118 | 0.0385 | 0.0440 |
| 2 | 1-3 | PB2-PA | 4 | 0.8747 ± 0.0177 | 0.8102 ± 0.0305 | 0.0692 | 0.0807 |
| 3 | 1-4 | PB2-HA | 0 | 0.9118 ± 0.0119 | 0.8925 ± 0.0226 | 0.0836 | 0.0968 |
| 3 | 1-4 | PB2-HA | 1 | 0.9320 ± 0.0043 | 0.8960 ± 0.0092 | 0.0431 | 0.0478 |
| 3 | 1-4 | PB2-HA | 2 | 0.9153 ± 0.0092 | 0.8974 ± 0.0072 | 0.0522 | 0.0532 |
| 3 | 1-4 | PB2-HA | 3 | 0.9169 ± 0.0110 | 0.8672 ± 0.0219 | 0.0661 | 0.0753 |
| 3 | 1-4 | PB2-HA | 4 | 0.9203 ± 0.0067 | 0.8957 ± 0.0075 | 0.0618 | 0.0639 |
| 4 | 1-5 | PB2-NP | 0 | 0.8497 ± 0.0084 | 0.8113 ± 0.0078 | 0.0468 | 0.0683 |
| 4 | 1-5 | PB2-NP | 1 | 0.8536 ± 0.0158 | 0.7943 ± 0.0164 | 0.0654 | 0.0884 |
| 4 | 1-5 | PB2-NP | 2 | 0.9069 ± 0.0139 | 0.8372 ± 0.0166 | 0.0711 | 0.0970 |
| 4 | 1-5 | PB2-NP | 3 | 0.8335 ± 0.0073 | 0.7850 ± 0.0117 | 0.0394 | 0.0585 |
| 4 | 1-5 | PB2-NP | 4 | 0.8910 ± 0.0094 | 0.8349 ± 0.0173 | 0.0727 | 0.0956 |
| 5 | 1-6 | PB2-NA | 0 | 0.8997 ± 0.0089 | 0.8805 ± 0.0056 | 0.0618 | 0.0731 |
| 5 | 1-6 | PB2-NA | 1 | 0.8916 ± 0.0233 | 0.8510 ± 0.0340 | 0.0992 | 0.1278 |
| 5 | 1-6 | PB2-NA | 2 | 0.9066 ± 0.0131 | 0.8752 ± 0.0175 | 0.0723 | 0.0865 |
| 5 | 1-6 | PB2-NA | 3 | 0.8690 ± 0.0147 | 0.8625 ± 0.0168 | 0.1000 | 0.1209 |
| 5 | 1-6 | PB2-NA | 4 | 0.8887 ± 0.0081 | 0.8623 ± 0.0079 | 0.0598 | 0.0685 |
| 6 | 1-7 | PB2-M1 | 0 | 0.8006 ± 0.0174 | 0.7399 ± 0.0265 | 0.0332 | 0.0614 |
| 6 | 1-7 | PB2-M1 | 1 | 0.8212 ± 0.0276 | 0.7584 ± 0.0333 | 0.0420 | 0.0556 |
| 6 | 1-7 | PB2-M1 | 2 | 0.7826 ± 0.0359 | 0.7394 ± 0.0474 | 0.0539 | 0.0785 |
| 6 | 1-7 | PB2-M1 | 3 | 0.7645 ± 0.0200 | 0.6984 ± 0.0327 | 0.0326 | 0.0519 |
| 6 | 1-7 | PB2-M1 | 4 | 0.8294 ± 0.0161 | 0.7666 ± 0.0242 | 0.0306 | 0.0455 |
| 7 | 1-8 | PB2-NS1 | 0 | 0.7770 ± 0.0356 | 0.6879 ± 0.0421 | 0.0282 | 0.0368 |
| 7 | 1-8 | PB2-NS1 | 1 | 0.8026 ± 0.0165 | 0.7286 ± 0.0210 | 0.0234 | 0.0299 |
| 7 | 1-8 | PB2-NS1 | 2 | 0.7665 ± 0.0250 | 0.6911 ± 0.0260 | 0.0271 | 0.0410 |
| 7 | 1-8 | PB2-NS1 | 3 | 0.7901 ± 0.0202 | 0.7171 ± 0.0219 | 0.0236 | 0.0270 |
| 7 | 1-8 | PB2-NS1 | 4 | 0.7057 ± 0.0215 | 0.6234 ± 0.0162 | 0.0204 | 0.0240 |
| 8 | 2-3 | PB1-PA | 0 | 0.8991 ± 0.0091 | 0.8301 ± 0.0128 | 0.0426 | 0.0507 |
| 8 | 2-3 | PB1-PA | 1 | 0.9009 ± 0.0052 | 0.8439 ± 0.0070 | 0.0376 | 0.0473 |
| 8 | 2-3 | PB1-PA | 2 | 0.8599 ± 0.0089 | 0.8148 ± 0.0096 | 0.0411 | 0.0457 |
| 8 | 2-3 | PB1-PA | 3 | 0.9142 ± 0.0162 | 0.8583 ± 0.0242 | 0.0579 | 0.0659 |
| 8 | 2-3 | PB1-PA | 4 | 0.8976 ± 0.0071 | 0.8611 ± 0.0081 | 0.0463 | 0.0526 |
| 9 | 2-4 | PB1-HA | 0 | 0.9304 ± 0.0055 | 0.9103 ± 0.0084 | 0.0353 | 0.0394 |
| 9 | 2-4 | PB1-HA | 1 | 0.9318 ± 0.0052 | 0.8969 ± 0.0053 | 0.0392 | 0.0407 |
| 9 | 2-4 | PB1-HA | 2 | 0.9339 ± 0.0043 | 0.9042 ± 0.0064 | 0.0414 | 0.0430 |
| 9 | 2-4 | PB1-HA | 3 | 0.9166 ± 0.0093 | 0.8923 ± 0.0155 | 0.0797 | 0.0922 |
| 9 | 2-4 | PB1-HA | 4 | 0.9227 ± 0.0059 | 0.9102 ± 0.0146 | 0.0649 | 0.0746 |
| 10 | 2-5 | PB1-NP | 0 | 0.8580 ± 0.0166 | 0.7683 ± 0.0246 | 0.0384 | 0.0551 |
| 10 | 2-5 | PB1-NP | 1 | 0.8591 ± 0.0128 | 0.7707 ± 0.0145 | 0.0416 | 0.0521 |
| 10 | 2-5 | PB1-NP | 2 | 0.8668 ± 0.0120 | 0.8231 ± 0.0123 | 0.0548 | 0.0723 |
| 10 | 2-5 | PB1-NP | 3 | 0.9010 ± 0.0153 | 0.8194 ± 0.0234 | 0.0790 | 0.0909 |
| 10 | 2-5 | PB1-NP | 4 | 0.8632 ± 0.0088 | 0.8177 ± 0.0129 | 0.0382 | 0.0451 |
| 11 | 2-6 | PB1-NA | 0 | 0.8560 ± 0.0171 | 0.8503 ± 0.0196 | 0.0672 | 0.0787 |
| 11 | 2-6 | PB1-NA | 1 | 0.9082 ± 0.0067 | 0.8848 ± 0.0067 | 0.0364 | 0.0467 |
| 11 | 2-6 | PB1-NA | 2 | 0.9259 ± 0.0052 | 0.8953 ± 0.0114 | 0.0958 | 0.1091 |
| 11 | 2-6 | PB1-NA | 3 | 0.9046 ± 0.0082 | 0.8883 ± 0.0055 | 0.0583 | 0.0641 |
| 11 | 2-6 | PB1-NA | 4 | 0.8718 ± 0.0110 | 0.8819 ± 0.0098 | 0.0474 | 0.0464 |
| 12 | 2-7 | PB1-M1 | 0 | 0.7508 ± 0.0256 | 0.6705 ± 0.0211 | 0.0195 | 0.0249 |
| 12 | 2-7 | PB1-M1 | 1 | 0.7770 ± 0.0124 | 0.6957 ± 0.0169 | 0.0267 | 0.0318 |
| 12 | 2-7 | PB1-M1 | 2 | 0.7449 ± 0.0143 | 0.6994 ± 0.0190 | 0.0147 | 0.0189 |
| 12 | 2-7 | PB1-M1 | 3 | 0.6900 ± 0.0179 | 0.6962 ± 0.0342 | 0.0252 | 0.0363 |
| 12 | 2-7 | PB1-M1 | 4 | 0.7653 ± 0.0150 | 0.6991 ± 0.0182 | 0.0166 | 0.0233 |
| 13 | 2-8 | PB1-NS1 | 0 | 0.7685 ± 0.0211 | 0.7038 ± 0.0358 | 0.0301 | 0.0361 |
| 13 | 2-8 | PB1-NS1 | 1 | 0.7926 ± 0.0516 | 0.7214 ± 0.0507 | 0.0319 | 0.0355 |
| 13 | 2-8 | PB1-NS1 | 2 | 0.7870 ± 0.0089 | 0.7087 ± 0.0157 | 0.0148 | 0.0192 |
| 13 | 2-8 | PB1-NS1 | 3 | 0.7476 ± 0.0118 | 0.6740 ± 0.0249 | 0.0237 | 0.0243 |
| 13 | 2-8 | PB1-NS1 | 4 | 0.7464 ± 0.0321 | 0.6588 ± 0.0239 | 0.0188 | 0.0212 |
| 14 | 3-4 | PA-HA | 0 | 0.8738 ± 0.0056 | 0.8223 ± 0.0122 | 0.0411 | 0.0416 |
| 14 | 3-4 | PA-HA | 1 | 0.8856 ± 0.0081 | 0.8235 ± 0.0152 | 0.0488 | 0.0518 |
| 14 | 3-4 | PA-HA | 2 | 0.8837 ± 0.0067 | 0.8388 ± 0.0064 | 0.0433 | 0.0441 |
| 14 | 3-4 | PA-HA | 3 | 0.9132 ± 0.0048 | 0.8382 ± 0.0079 | 0.0366 | 0.0404 |
| 14 | 3-4 | PA-HA | 4 | 0.9072 ± 0.0094 | 0.8451 ± 0.0097 | 0.0444 | 0.0469 |
| 15 | 3-5 | PA-NP | 0 | 0.8871 ± 0.0180 | 0.7999 ± 0.0233 | 0.0533 | 0.0569 |
| 15 | 3-5 | PA-NP | 1 | 0.8521 ± 0.0139 | 0.7734 ± 0.0210 | 0.0530 | 0.0576 |
| 15 | 3-5 | PA-NP | 2 | 0.8134 ± 0.0385 | 0.7180 ± 0.0307 | 0.0511 | 0.0556 |
| 15 | 3-5 | PA-NP | 3 | 0.8759 ± 0.0142 | 0.8081 ± 0.0197 | 0.0511 | 0.0614 |
| 15 | 3-5 | PA-NP | 4 | 0.8382 ± 0.0209 | 0.7421 ± 0.0378 | 0.0538 | 0.0714 |
| 16 | 3-6 | PA-NA | 0 | 0.8780 ± 0.0081 | 0.8281 ± 0.0086 | 0.0669 | 0.0808 |
| 16 | 3-6 | PA-NA | 1 | 0.8670 ± 0.0045 | 0.8024 ± 0.0096 | 0.0407 | 0.0452 |
| 16 | 3-6 | PA-NA | 2 | 0.8769 ± 0.0078 | 0.8124 ± 0.0134 | 0.0489 | 0.0555 |
| 16 | 3-6 | PA-NA | 3 | 0.8821 ± 0.0058 | 0.7996 ± 0.0135 | 0.0421 | 0.0485 |
| 16 | 3-6 | PA-NA | 4 | 0.8825 ± 0.0075 | 0.8290 ± 0.0144 | 0.0594 | 0.0710 |
| 17 | 3-7 | PA-M1 | 0 | 0.7139 ± 0.0110 | 0.6408 ± 0.0141 | 0.0205 | 0.0220 |
| 17 | 3-7 | PA-M1 | 1 | 0.7676 ± 0.0094 | 0.6841 ± 0.0200 | 0.0204 | 0.0251 |
| 17 | 3-7 | PA-M1 | 2 | 0.7448 ± 0.0139 | 0.6877 ± 0.0100 | 0.0140 | 0.0168 |
| 17 | 3-7 | PA-M1 | 3 | 0.6306 ± 0.0340 | 0.5268 ± 0.0259 | 0.0157 | 0.0154 |
| 17 | 3-7 | PA-M1 | 4 | 0.7217 ± 0.0080 | 0.6668 ± 0.0188 | 0.0247 | 0.0247 |
| 18 | 3-8 | PA-NS1 | 0 | 0.7064 ± 0.0318 | 0.6028 ± 0.0280 | 0.0164 | 0.0170 |
| 18 | 3-8 | PA-NS1 | 1 | 0.7276 ± 0.0175 | 0.6285 ± 0.0459 | 0.0180 | 0.0225 |
| 18 | 3-8 | PA-NS1 | 2 | 0.6942 ± 0.0196 | 0.5921 ± 0.0370 | 0.0178 | 0.0213 |
| 18 | 3-8 | PA-NS1 | 3 | 0.7104 ± 0.0262 | 0.6291 ± 0.0187 | 0.0184 | 0.0197 |
| 18 | 3-8 | PA-NS1 | 4 | 0.6835 ± 0.0271 | 0.5772 ± 0.0308 | 0.0204 | 0.0236 |
| 19 | 4-5 | HA-NP | 0 | 0.8608 ± 0.0091 | 0.8133 ± 0.0100 | 0.0499 | 0.0569 |
| 19 | 4-5 | HA-NP | 1 | 0.8924 ± 0.0060 | 0.8267 ± 0.0097 | 0.0422 | 0.0516 |
| 19 | 4-5 | HA-NP | 2 | 0.8783 ± 0.0096 | 0.8142 ± 0.0138 | 0.0549 | 0.0690 |
| 19 | 4-5 | HA-NP | 3 | 0.8825 ± 0.0046 | 0.8019 ± 0.0120 | 0.0486 | 0.0478 |
| 19 | 4-5 | HA-NP | 4 | 0.9208 ± 0.0081 | 0.8664 ± 0.0112 | 0.0499 | 0.0563 |
| 20 | 4-6 | HA-NA | 0 | 0.9092 ± 0.0071 | 0.8825 ± 0.0059 | 0.0462 | 0.0365 |
| 20 | 4-6 | HA-NA | 1 | 0.9378 ± 0.0062 | 0.9055 ± 0.0063 | 0.0619 | 0.0709 |
| 20 | 4-6 | HA-NA | 2 | 0.9143 ± 0.0064 | 0.8894 ± 0.0077 | 0.0459 | 0.0442 |
| 20 | 4-6 | HA-NA | 3 | 0.8923 ± 0.0029 | 0.8589 ± 0.0098 | 0.0509 | 0.0575 |
| 20 | 4-6 | HA-NA | 4 | 0.8870 ± 0.0086 | 0.8761 ± 0.0107 | 0.0718 | 0.0806 |
| 21 | 4-7 | HA-M1 | 0 | 0.8345 ± 0.0098 | 0.8140 ± 0.0147 | 0.0300 | 0.0361 |
| 21 | 4-7 | HA-M1 | 1 | 0.7536 ± 0.0136 | 0.7158 ± 0.0196 | 0.0287 | 0.0383 |
| 21 | 4-7 | HA-M1 | 2 | 0.7732 ± 0.0186 | 0.7311 ± 0.0188 | 0.0387 | 0.0486 |
| 21 | 4-7 | HA-M1 | 3 | 0.8085 ± 0.0159 | 0.7345 ± 0.0224 | 0.0379 | 0.0529 |
| 21 | 4-7 | HA-M1 | 4 | 0.7952 ± 0.0339 | 0.7736 ± 0.0559 | 0.0516 | 0.0652 |
| 22 | 4-8 | HA-NS1 | 0 | 0.7778 ± 0.0245 | 0.7089 ± 0.0242 | 0.0360 | 0.0475 |
| 22 | 4-8 | HA-NS1 | 1 | 0.7456 ± 0.0146 | 0.6514 ± 0.0248 | 0.0169 | 0.0215 |
| 22 | 4-8 | HA-NS1 | 2 | 0.7476 ± 0.0222 | 0.6795 ± 0.0234 | 0.0277 | 0.0311 |
| 22 | 4-8 | HA-NS1 | 3 | 0.7802 ± 0.0198 | 0.7221 ± 0.0264 | 0.0354 | 0.0526 |
| 22 | 4-8 | HA-NS1 | 4 | 0.7271 ± 0.0161 | 0.6577 ± 0.0187 | 0.0196 | 0.0209 |
| 23 | 5-6 | NP-NA | 0 | 0.8705 ± 0.0108 | 0.7829 ± 0.0105 | 0.0376 | 0.0483 |
| 23 | 5-6 | NP-NA | 1 | 0.9062 ± 0.0069 | 0.8338 ± 0.0108 | 0.0413 | 0.0574 |
| 23 | 5-6 | NP-NA | 2 | 0.8282 ± 0.0047 | 0.8028 ± 0.0082 | 0.0379 | 0.0544 |
| 23 | 5-6 | NP-NA | 3 | 0.8415 ± 0.0155 | 0.7630 ± 0.0148 | 0.0355 | 0.0471 |
| 23 | 5-6 | NP-NA | 4 | 0.8662 ± 0.0068 | 0.7985 ± 0.0146 | 0.0557 | 0.0696 |
| 24 | 5-7 | NP-M1 | 0 | 0.6889 ± 0.0249 | 0.6210 ± 0.0333 | 0.0169 | 0.0165 |
| 24 | 5-7 | NP-M1 | 1 | 0.6452 ± 0.0267 | 0.5904 ± 0.0476 | 0.0164 | 0.0175 |
| 24 | 5-7 | NP-M1 | 2 | 0.6672 ± 0.0293 | 0.6131 ± 0.0263 | 0.0197 | 0.0205 |
| 24 | 5-7 | NP-M1 | 3 | 0.6495 ± 0.0121 | 0.5453 ± 0.0107 | 0.0126 | 0.0129 |
| 24 | 5-7 | NP-M1 | 4 | 0.6892 ± 0.0177 | 0.6620 ± 0.0222 | 0.0105 | 0.0135 |
| 25 | 5-8 | NP-NS1 | 0 | 0.7053 ± 0.0201 | 0.6349 ± 0.0290 | 0.0222 | 0.0246 |
| 25 | 5-8 | NP-NS1 | 1 | 0.6483 ± 0.0255 | 0.5658 ± 0.0251 | 0.0183 | 0.0176 |
| 25 | 5-8 | NP-NS1 | 2 | 0.6997 ± 0.0291 | 0.6301 ± 0.0366 | 0.0152 | 0.0177 |
| 25 | 5-8 | NP-NS1 | 3 | 0.6301 ± 0.0252 | 0.5671 ± 0.0345 | 0.0185 | 0.0202 |
| 25 | 5-8 | NP-NS1 | 4 | 0.6515 ± 0.0487 | 0.5726 ± 0.0291 | 0.0175 | 0.0184 |
| 26 | 6-7 | NA-M1 | 0 | 0.7524 ± 0.0077 | 0.7309 ± 0.0243 | 0.0213 | 0.0300 |
| 26 | 6-7 | NA-M1 | 1 | 0.8111 ± 0.0154 | 0.7601 ± 0.0254 | 0.0363 | 0.0539 |
| 26 | 6-7 | NA-M1 | 2 | 0.7787 ± 0.0135 | 0.7052 ± 0.0152 | 0.0292 | 0.0449 |
| 26 | 6-7 | NA-M1 | 3 | 0.7950 ± 0.0145 | 0.7288 ± 0.0256 | 0.0273 | 0.0305 |
| 26 | 6-7 | NA-M1 | 4 | 0.8015 ± 0.0191 | 0.7405 ± 0.0333 | 0.0447 | 0.0832 |
| 27 | 6-8 | NA-NS1 | 0 | 0.7665 ± 0.0289 | 0.6736 ± 0.0369 | 0.0207 | 0.0258 |
| 27 | 6-8 | NA-NS1 | 1 | 0.6751 ± 0.0246 | 0.6166 ± 0.0280 | 0.0184 | 0.0206 |
| 27 | 6-8 | NA-NS1 | 2 | 0.7594 ± 0.0209 | 0.6607 ± 0.0358 | 0.0200 | 0.0271 |
| 27 | 6-8 | NA-NS1 | 3 | 0.7887 ± 0.0317 | 0.7323 ± 0.0310 | 0.0307 | 0.0519 |
| 27 | 6-8 | NA-NS1 | 4 | 0.8004 ± 0.0193 | 0.7013 ± 0.0254 | 0.0221 | 0.0266 |
| 28 | 7-8 | M1-NS1 | 0 | 0.6128 ± 0.0153 | 0.5544 ± 0.0259 | 0.0051 | 0.0073 |
| 28 | 7-8 | M1-NS1 | 1 | 0.6400 ± 0.0547 | 0.5734 ± 0.0535 | 0.0105 | 0.0121 |
| 28 | 7-8 | M1-NS1 | 2 | 0.7260 ± 0.0443 | 0.6504 ± 0.0408 | 0.0064 | 0.0064 |
| 28 | 7-8 | M1-NS1 | 3 | 0.5849 ± 0.0204 | 0.5374 ± 0.0274 | 0.0087 | 0.0090 |
| 28 | 7-8 | M1-NS1 | 4 | 0.6201 ± 0.0378 | 0.5373 ± 0.0521 | 0.0093 | 0.0078 |

<a id="sec-supp-lightgbm-settings"></a>

### S6. LightGBM Settings

<a id="tab-supp-lightgbm-settings"></a>

<!-- Settings shared by the classifiers in Sections 2.4 and 2.5. -->
`[supp]` **Table S6. LightGBM settings shared by both analyses.**
We used the same LightGBM settings for the primary analysis
([Section 2.4](#sec-model-training)) and the paired comparison on human
H3N2 test pairs from 2024 ([Section 2.5](#sec-human-h3n2-2024)).

| Setting | Value |
|---|---:|
| Learning rate | 0.05 |
| Maximum leaves per tree | 31 |
| Minimum samples per leaf | 20 |
| Fraction of features sampled per tree | 0.25 |
| Fraction of training rows sampled each boosting round | 0.70 |
| L1 regularization | 0.1 |
| L2 regularization | 0.1 |
