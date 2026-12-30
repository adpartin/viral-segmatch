# SegMatch reference inventory

[Manuscript](paper.md) · [Bibliography](references.bib) · 30 December 2026

## Citations already linked to the bibliography

[references.bib](references.bib) contains 11 journal articles and 6 web references. Entries 16 and 17 are cited in the [LaTeX Introduction](../../segmatch-arxiv-v1/sections/01-intro.tex).

| # | Type | Source | Where cited | Why it fits |
| ---: | --- | --- | --- | --- |
| 1 | `@misc` | [CDC, Influenza Virus Genome Sequencing and Genetic Characterization](https://www.cdc.gov/flu/php/viruses/genetic-characterization.html) (2026) · `cdc-genetic-characterization` | [§1](paper.md#sec-intro), 161 | CDC explains why it examines HA and NA particularly closely during surveillance. |
| 2 | `@misc` | [CDC, Antigenic Characterization](https://www.cdc.gov/flu/php/viruses/antigenic.html) (2024) · `cdc-antigenic-characterization` | [§1](paper.md#sec-intro), 162 | CDC describes how antibody recognition of HA informs seasonal vaccine selection. |
| 3 | `@misc` | [CDC, Types of Influenza Viruses](https://www.cdc.gov/flu/about/viruses-types.html) (2025) · `cdc-flu-types` | [§2.1](paper.md#sec-study-population), 251–252 | CDC identifies A(H1N1) and A(H3N2) as the influenza A subtypes routinely circulating in people. |
| 4 | `@article` | [Hatcher et al., Virus Variation Resource](https://doi.org/10.1093/nar/gkw1065) (2017) · `hatcher-2017-virus-variation` | [§4.5](paper.md#sec-future-work), 1165–1166 | The authors document inconsistent source descriptions in GenBank records. Retain the citation when combining the drafts. |
| 5 | `@misc` | [USDA APHIS, Swine Influenza](https://www.aphis.usda.gov/livestock-poultry-disease/swine/influenza-a-virus) (2026) · `aphis-swine-influenza` | [§2.1](paper.md#sec-study-population), 252–253 and [§4.4](paper.md#sec-strengths-and-limitations), 1111–1113 | Swine subtype examples. Verify both uses in Pass 4B. |
| 6 | `@misc` | [WHO, Influenza (avian and other zoonotic)](https://www.who.int/news-room/fact-sheets/detail/influenza-(avian-and-other-zoonotic)) (2026) · `who-avian-influenza` | [§2.1](paper.md#sec-study-population), 253–254 and [§4.4](paper.md#sec-strengths-and-limitations), 1111–1113 | Poultry examples. Verify both uses in Pass 4B. |
| 7 | `@article` | [McHardy and Adams (2009)](https://doi.org/10.1371/journal.ppat.1000566) · `mchardy-2009-genomics` | [§1](paper.md#sec-intro), 162 | Explains how HA and NA define influenza A subtypes. |
| 8 | `@article` | [Crowe (2019)](https://doi.org/10.1093/infdis/jiz010) · `crowe-2019-immunity` | [§1](paper.md#sec-intro), 162 | Identifies HA and NA as major antibody targets. |
| 9 | `@article` | [Rambaut et al. (2008)](https://doi.org/10.1038/nature06945) · `rambaut-2008-evolution` | [§1](paper.md#sec-intro), 163 | Compares the evolutionary histories of individual segments. |
| 10 | `@article` | [Meinel et al. (2018)](https://doi.org/10.1007/s15010-017-1091-3) · `meinel-2018-genomics` | [§1](paper.md#sec-intro), 163 | Compares whole-genome and single-segment resolution in outbreak investigations. |
| 11 | `@article` | [Bevins et al. (2014)](https://doi.org/10.1371/journal.pone.0104360) · `bevins-2014-surveillance` | [§1](paper.md#sec-intro), 165 | Reports mixed infections in samples from wild birds. |
| 12 | `@article` | [John et al. (2025)](https://doi.org/10.1016/j.watres.2025.124453) · `john-2025-wastewater` | [§1](paper.md#sec-intro), 165 | Figure 3 reports the relative abundance of two influenza A lineages in municipal wastewater. |
| 13 | `@article` | [Guo et al. (2026)](https://doi.org/10.1038/s41592-025-02913-x) · `guo-2026-immunomatch` | [§1](paper.md#sec-intro), 180 | Supports the comparison of observed and random antibody chain pairs. |
| 14 | `@article` | [Wang et al. (2022)](https://doi.org/10.3390/v14030469) · `wang-2022-sequence-matching` | [§1](paper.md#sec-intro), 181 | Describes the prior HA and NA study discussed in paragraph 3. |
| 15 | `@misc` | [NCBI Virus, Virus Segment Grouping (2026)](https://www.ncbi.nlm.nih.gov/labs/virus/vssi/docs/help/) · `ncbi-virus-segment-grouping` | [§4.5](paper.md#sec-future-work), 1163–1164 | Documents how NCBI Virus groups segments using matching sample metadata. Cited in version 2. |
| 16 | `@article` | [Olson et al. (2023), BV-BRC](https://doi.org/10.1093/nar/gkac1003) · `olson-2023-bvbrc` | §1, paragraph 1 · `sections/01-intro.tex`, 20–22 | Describes how BV-BRC integrates the Influenza Research Database and standardizes metadata for viral sequences. |
| 17 | `@article` | [Sayers et al. (2025), GenBank](https://doi.org/10.1093/nar/gkae1114) · `sayers-2025-genbank` | §1, paragraph 1 · `sections/01-intro.tex`, 20–22 | Describes public access to nucleotide sequences and their associated metadata in GenBank. |

## Explicit placeholders

| Location | Manuscript text | Action |
| --- | --- | --- |
| §1, paragraph 1 · `sections/01-intro.tex`, 18–19 | `[cite]` | Opening claim about seasonal epidemics in humans and recurring outbreaks in animals. Placeholder added in LaTeX only. |
| [§2.1](paper.md#sec-study-population), 234–235 | `[cite GTO]` | Await Jim’s preferred citation or release identifier for the July 2025 GTO collection shown in [Fig. 1b](paper.md#fig-study-overview). |

## References written as prose

No unresolved prose citations remain. Add any future cases below.

| Location | Citation as identified in the draft | What it supports | Lead or unresolved detail |
| --- | --- | --- | --- |

## Software and methods without citations

Use `[cite RESOURCE]` for unresolved citations throughout the manuscript. For software and methods, put the placeholder immediately after the first relevant mention in Methods. Once the source is verified and added to the bibliography, replace the placeholder with its citation key in the form `[@key]`.

| Location | Resource | Placeholder | Recommended treatment |
| --- | --- | --- | --- |
| [§2.2](paper.md#sec-protein-alignment), 284 | MAFFT | `[cite MAFFT]` | Check the appropriate software citation for the version used. |
| [§2.3](paper.md#sec-dataset-construction), 339 | Hopcroft–Karp matching | `[cite HK]` | Identify the original algorithm reference. The method also appears in [§S1](paper.md#sec-supp-dataset-construction-counts). |
| [§2.4](paper.md#sec-model-training), 386–387 | LightGBM | `[cite LightGBM]` | The inherited files use `ke_lightgbm_2017` and `keLightGBMHighlyEfficient2017` for the same work. Use a single record for Methods, [Fig. 1c](paper.md#fig-study-overview), and [Table S6](paper.md#tab-supp-lightgbm-settings). |
| [§2.4](paper.md#sec-model-training), 398 | Brier score | `[cite Brier]` | Optional historical or methodological citation. Decide alongside the other standard metrics. |
| [§2.4](paper.md#sec-model-training), 399 | scikit-learn and `average_precision_score` | `[cite scikit-learn]` | Check the package citation. Consider the function documentation if a separate source for the metric definition is useful. |

## Potentially missing citations

**Recommended** means the current text would benefit from a citation. **Optional** means a source could add context. **Conditional** means a citation is needed only if the proposed claim is included.

| Location | Item | Recommendation | When to add a source |
| --- | --- | --- | --- |
| [§1](paper.md#sec-intro), 121–131 | Genome organization in the second sentence | Recommended | Check whether the source for the opening sentence also covers the eight RNA segments. If needed, cite a separate source here. |
| §1, comments 121–126, 135–139 | Database submission standards, vaccine development, and limits of wastewater monitoring | Conditional | If the Introduction expands on these topics, revisit the evidence. Farkas et al. (2024) appears only in a comment. |
| §1, comment 146 | [CDC antiviral drugs page](https://www.cdc.gov/flu/hcp/antivirals/) | Conditional | Leave out unless the manuscript discusses antivirals. |
| §1, 168–184 and [§4.3](paper.md#sec-findings-in-context), 1091–1097 | Comparison with metagenomic binning | Conditional | Omit by default. Revisit only if a study addresses the same question about which segments came from the same virus. Prioritize the directly relevant pairing literature. |
| [§3.1](paper.md#sec-population-coverage), 554–564 | Possible pandemic-related explanation for the decline in annual isolate counts | Conditional | The study supplies the counts. Cite independent evidence if the draft proposes a cause. |
| [§4.1](paper.md#sec-variation-in-performance), 1063–1072 | Interpretation of variation in average precision | Optional | A methods reference could help readers interpret the observed variation. The study’s own results support the observation. |

The remaining figure and table provenance notes point to project reports, data files, scripts, or plans. Keep those paths with the manuscript for traceability. The papers in the writing-style notes are examples of prose. Neither group was counted as external citations.
