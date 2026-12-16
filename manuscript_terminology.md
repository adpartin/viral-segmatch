# Simplifying terminology in the manuscript

The goal is for readers to understand the study population, experimental setting,
and scope of each result from its immediate context, without having to recall
terminology defined several sections earlier.

The main issue is that **the manuscript introduces two models as parallel
concepts, although one represents the primary analysis and the other serves a
specific comparison.** This forces readers to maintain a distinction that is
irrelevant throughout much of the manuscript.

## 1. Let the manuscript structure establish the context

I would organize the relevant sections as follows.

| Methods | Results |
|---|---|
| Dataset Construction for a Schema Pair | Dataset Sizes across Schema Pairs |
| Model Training and Evaluation | Performance across Hosts and HN Subtypes |
| Analysis of Human/H3N2/2024 | Model Performance on Human/H3N2/2024 |
| Temporal Evaluation | Temporal Evaluation |

The important structural change is moving **Model Training and Evaluation**
before the Human/H3N2/2024 section.

This allows us to describe the primary analysis completely before introducing
the additional analysis and explaining how it differs.

## 2. Treat the primary analysis as the default

Throughout Methods, Results, and Discussion, we could generally use
*the classifiers*, *the models*, or simply describe the performance.

For example, the current sentence reads

> Across the 28 schema pairs, mean overall test AUC-PR ranges from 0.804 for
> M1-NS1 to 0.895 for PB2-PB1.

I would write

> Across the 28 schema pairs, mean test AUC-PR ranges from 0.804 for M1-NS1
> to 0.895 for PB2-PB1.

The preceding Methods section and Figure 4 caption would establish which test
pairs contribute to these scores.

When transitioning to Figure 6, we explicitly introduce the change in perspective.

> We next examined how performance varies across host × HN subtype combinations.

This also preserves the distinction between evaluating the same classifiers on
different subsets and training separate classifiers for each subset.

## 3. Introduce the model distinction locally

The Human/H3N2/2024 section is where the distinction becomes scientifically relevant.

For example, the Results could open with

> We examined whether including pairs from other metadata groups in training
> and validation improves performance on Human/H3N2/2024. Both models were
> evaluated on the same test pairs.

We could then occasionally use *single-group* and *multi-group* within this
section, particularly when discussing Figure 7.

I would retain these labels in Figure 7 itself. They are concise and useful
when two models appear side by side. The caption should make the figure
self-contained.

## 4. Treat “Overall” as a local figure label

I see little reason to introduce *Overall* as a recurring manuscript concept.
However, it remains a useful column heading in Figure 6 and the corresponding
supplementary count table.

The caption can explain exactly which observations contribute to that column.
Elsewhere, we can use natural descriptions such as *across all retained metadata
groups* when clarification is necessary.

## 5. Simplify figure captions and headings

| Current | Suggested |
|---|---|
| Dataset size and overall multi-group model performance by schema pair | Dataset size and model performance by schema pair |
| Multi-group model performance across hosts and HN subtypes | Model performance across hosts and HN subtypes |
| Multi-Group and Single-Group Models on Human/H3N2/2024 | Model Performance on Human/H3N2/2024 |
| Overall Performance of the Multi-Group Models | Model Performance across Schema Pairs |

## 6. Which terminology should remain?

I would distinguish between terminology that readers need to understand the
methodology and terminology that merely identifies an analysis.

| Term | Recommendation |
|---|---|
| Schema pair | Retain and define |
| Metadata group | Retain and define |
| Matched negative | Retain and define |
| Multi-group | Use locally when comparing models |
| Single-group | Use locally when comparing models |
| Overall | Retain primarily as a column heading |

**My strongest recommendation is to restructure Methods first.** The current
organization introduces the Human/H3N2/2024 analysis before describing model
training, which creates much of the dependency on these labels. Addressing
that structural issue should make the subsequent terminology simplification
considerably easier.
