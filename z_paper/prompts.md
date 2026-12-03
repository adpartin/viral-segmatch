# Prompt: Fig_1a, The IAV genome.

Create panel a of a scientific figure titled "The IAV genome." The panel shows how the eight RNA segments of one influenza A virus (IAV) isolate correspond to the eight proteins used to name segment pairs in this study.

## Output
- One self-contained SVG, plus PDF and 600 dpi PNG exports.
- Final size: 255 × 148 pt (90 × 52 mm), half the width of a 180 mm double-column journal figure.
- White background, flat schematic.
- Font: Arial (fallback Liberation Sans, Helvetica). Use 7 pt for all labels and column headers, 8 pt bold for the title and 9 pt bold for the panel letter "a".

## Colors
- Accent: #006d91.
- Text and stack strokes: #33373b.
- Wavy segments inside the virion: #52616c.
- Fan lines: #a9b4ba. Horizontal rules: #9A9A9A, 0.5 pt.
- Virion colors are given under "Virion" below.

## Layout, top to bottom
1. **Title line:** bold "a" at x = 0, then "The IAV genome" at x = 11.
2. **Column headers (bold, #33373b)**, bottom-aligned at y = 31, with a full-width rule at y = 35:
   - "Virion", centered at x = 40.
   - "RNA segment", at x = 92.
   - "Protein used / in this study" on two lines at x = 204.
3. **Segment stack:** eight rows, starting at y = 46 and 11 pt apart. Each row has:
   - the segment number, centered at x = 97;
   - a horizontal stroke from x = 105, 3 pt wide with round caps. Length is 84 pt × (segment nt ÷ 2341), using approximate A/PR/8 lengths: 2341, 2341, 2233, 1778, 1565, 1413, 1027, 890;
   - the protein name at x = 204.
   - Use exactly this mapping: 1 PB2, 2 PB1, 3 PA, 4 HA, 5 NP, 6 NA, 7 M1, 8 NS1.
4. **Highlight:** draw rows 2 (PB1) and 4 (HA) in the accent color with bold number and protein name. Add a filled accent dot (r = 2.1) at x = 198 in each of those rows. Other rows are #33373b, normal weight. Do not connect the two highlighted rows in any way.
5. **Virion:** center (40, 84.5). Draw it in local coordinates inside `<g transform="translate(40 84.5) scale(1.25)">`, in this order:
   - **Spikes:** fill #d5dce0, stroke #7e8a92, stroke width 0.72, round joins. Each spike is one path rotated by its angle:
     - Box cap, at 20°, 95°, 172°, 252° and 330°:
       `M 20.7,-0.7 L 24.8,-0.8 L 24.9,-1.7 Q 25.1,-2.3 26,-2.3 H 27 Q 28.2,-2.3 28.2,-1 V 1 Q 28.2,2.3 27,2.3 H 26 Q 25.1,2.3 24.9,1.7 L 24.8,0.8 L 20.7,0.7 Z`
     - Bulb cap, at 44°, 69°, 120°, 146°, 199°, 225°, 278°, 304° and 348°:
       `M 20.7,-0.7 L 24.3,-1.0 C 25.0,-1.2 25.4,-2.4 26.5,-2.6 C 27.7,-2.8 29.0,-1.6 29.0,0 C 29.0,1.6 27.7,2.8 26.5,2.6 C 25.4,2.4 25.0,1.2 24.3,1.0 L 20.7,0.7 Z`
   - **Outer envelope:** circle r = 21.45, fill #eef2f4, stroke #77848c, 0.88.
   - **Inner ring:** circle r = 18.8, fill #f8fafb, stroke #b6c2c8, 0.7.
   - Do not label the spikes or draw any proteins in the virion.
6. **Packaged segments (unscaled, on top of the virion):** eight horizontal sine-wave lines inside the inner ring, ordered 1 to 8 from top to bottom.
   - Vertical spacing 5.2 pt, centered on y = 84.5.
   - Length 25 pt × (segment nt ÷ 2341).
   - Amplitude 0.95 pt, wavelength 5.2 pt, stroke 1.45 pt, round caps and joins.
   - Horizontal offsets from x = 40, for segments 1–8: −1.5, 1.0, −0.5, 2.0, −2.0, 1.5, −1.0, 2.5.
   - Phases in radians, for segments 1–8: 0.0, 1.3, 2.6, 0.7, 2.0, 3.3, 1.0, 2.3.
   - Segments 2 and 4 are the accent color; the rest are #52616c.
7. **Fan:** eight lines (0.45 pt, #a9b4ba), one per row.
   - Start: sy = 84.5 + 0.62 × (row y − 84.5), and sx = 40 + √(38.25² − (sy − 84.5)²), which is just outside the spike tips.
   - End: (90, row y).
   - All lines are the same gray.
8. **Bottom:** a full-width rule at y = 132, then at baseline y = 141 an accent dot (r = 2.1) at x = 5, then at x = 11: "**PB1-HA**: one of 28 schema pairs", with "PB1-HA" in bold accent and the rest in #33373b.

## Checks before delivering
- Render the PNG and inspect it. All eight waves stay inside the inner ring, fan lines do not touch any spike, no text overlaps, all text is 7 pt or larger at final size, and the mapping is exactly as listed.
- Confirm 28 = C(8,2).



-----------------------------------------------------------------
# Prompt: Fig_1b, Source Dataset.

Create panel b of a scientific figure for a manuscript on influenza A virus (IAV). The panel shows that the source dataset is a collection of about 108,000 GTO files and that one file represents one viral isolate. The main point is the link between the collection and the single expanded record.

## Output
- One self-contained SVG, plus PDF and 600 dpi PNG exports.
- Final size: 170 × 140 pt (60 × 49 mm), one-third of a 180 mm double-column journal figure.
- White background, flat schematic.
- Font: Arial (fallback Liberation Sans, Helvetica). Use 7 pt for all labels, 8 pt bold for the title and 9 pt bold for the panel letter "b".

## Colors
- Accent: #006d91. Light accent fill: #e3eff4.
- Text: #33373b.
- Back files: fill #eef2f4, stroke #77848c.
- Section boxes: fill #f8fafb, stroke #b6c2c8.
- Field boxes: stroke #77848c; solid boxes filled #eef2f4, dashed boxes filled white.

## File shape
Every file is a rectangle with a folded top-right corner: path `M x,y H x+w−e L x+w,y+e V y+h H x Z`, plus the fold line `M x+w−e,y V y+e H x+w`, with round joins.

## Layout
1. **Title line:** bold "b" at (0, 9), then bold "Source dataset" at (11, 9).
2. **File stack (left):** four files, each 24 × 31 pt with a 6 pt fold.
   - **Front file:** the rightmost one, at (9.6, 54.75). Fill #e3eff4, stroke #006d91, 1.0 pt.
   - **Back files:** three files, each stepped 3 pt up and 3 pt left of the one in front, at (6.6, 51.75), (3.6, 48.75) and (0.6, 45.75). Fill #eef2f4, stroke #77848c, 0.7 pt. Draw them back to front, so the front file is drawn last.
   - **Text lines on the front file:** three horizontal accent lines, 0.9 pt with round caps, starting at x = 14.6:
     - at y = 67.75, 11 pt long;
     - at y = 72.25, 14 pt long;
     - at y = 76.75, 9.5 pt long.
3. **Stack label:** centered under the stack at x = 17.1. Bold "~108,000" at baseline y = 95.8, then "GTO files" at y = 104.2.
4. **Zoom wedge:** a quadrilateral from the front file's right edge to the record's left edge, drawn behind everything else.
   - Corners: (33.6, 60.75), (52, 16), (52, 135.5), (33.6, 85.75). The first corner is just below the front file's fold; the last is the front file's bottom-right corner.
   - Fill #e3eff4 at 60% opacity, no stroke.
   - Two accent edge lines, 0.5 pt: from (33.6, 60.75) to (52, 16), and from (33.6, 85.75) to (52, 135.5).
   - The label must not touch the wedge.
5. **Expanded record (right):** one file from (52, 16) to (169, 135.5) with a 7 pt fold. Fill white, stroke #006d91, 1.0 pt.
   - **Header:** bold accent "One IAV isolate" at (57, 26).
6. **Sections:** four rounded boxes (rx 1.5, stroke 0.6 pt) at x = 57, 107 pt wide. Each label is bold #33373b, inset 4 pt.
   - **Contig sequences:** y = 31, 12 pt tall, label baseline 39.4.
   - **Protein sequences:** y = 46, 12 pt tall, label baseline 54.4.
   - **Quality information:** y = 61, 12 pt tall, label baseline 69.4.
   - **Isolate metadata:** y = 76, 54.5 pt tall, title baseline 85.
   - Put no icons or sequence drawings inside the first three sections.
7. **Metadata fields:** field names only, no values or percentages, and no group labels. Each field is a pill-shaped box (9 pt tall, rx 4.5, stroke 0.6 pt, 3 pt text padding, 3 pt gap between boxes), with text in #33373b at 6.6 pt below the box top. Starting at x = 61:
   - Row 1, y = 89.5: **Host**, **HN subtype**. Solid outline, fill #eef2f4.
   - Row 2, y = 101.5: **Collection date**. Solid outline, fill #eef2f4.
   - Row 3, y = 116.5: **Passage**, **Location**. Dashed outline (dash 1.6, gap 1.1), white fill.
   - The extra 3 pt above row 3 separates the solid group (commonly recorded fields) from the dashed group (less commonly recorded fields).

## Checks before delivering
- Render the PNG and inspect it. No text overlaps the wedge, no box spills out of the metadata section, no outline is cut off at the panel edge, all text is 7 pt or larger at final size, and the field names are spelled and capitalized exactly as listed.



-----------------------------------------------------------------
# ML Modeling Approach. [Fig_1c]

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

# Prompt: Panel c, Scoring one pair (v3)

Create panel c of a study-overview figure for an influenza A virus (IAV) manuscript. The panel shows how the classifier scores one pair of coding sequences (CDS), using PB1-HA as the example. Keep it to a single prediction: how training pairs were built is shown in a separate dataset-generation flowchart.

## Output
- One self-contained SVG, plus PDF and 600 dpi PNG exports.
- Final size: 170 × 176 pt (60 × 62 mm), one-third of a 180 mm double-column journal figure.
- White background, flat schematic, simple arrows.
- Font: Arial (fallback Liberation Sans, Helvetica). Use 7 pt for all labels, 8 pt bold for the title and 9 pt bold for the panel letter "c". The only exception is the 5.5 pt subscripts in the concatenation label.

## Colors (shared with panels a and b, plus one slot color)
- Slot A: #006d91, light fill #e3eff4.
- Slot B: #c8741a, light fill #f8ead9.
- Text: #33373b.
- Arrows and heavy outlines: #77848c.
- Light boxes: fill #f8fafb, stroke #b6c2c8.
- Slot colors mark input position only. Use them nowhere else in the panel.

## Arrows
Each arrow is a 0.8 pt line ending in a filled triangle head, 3 pt long and 3.6 pt wide, in the arrow's color. Shorten the line so it ends at the base of the head.

## Layout, top to bottom
1. **Title line:** bold "c" at (0, 9), then bold "Scoring one pair" at (11, 9).
2. **Inputs:** two rounded boxes side by side, each 80 × 13 pt (rx 1.5, stroke 1.0 pt), at y = 16. Labels are bold #33373b, centered, at baseline y = 25.
   - Left box at x = 1: "Slot A · PB1 CDS". Fill #e3eff4, stroke #006d91. Column center x = 41.
   - Right box at x = 89: "Slot B · HA CDS". Fill #f8ead9, stroke #c8741a. Column center x = 129.
   - From each box, a short arrow in that slot's color runs straight down from y = 29 to y = 36.8.
3. **Feature rows:** under each input, a row of 8 square tiles at y = 38.
   - Each tile is 7 × 7 pt, rx 0.8, 1.2 pt apart, so a row is 64.4 pt wide and centered on its column.
   - Tiles are filled with the slot color at varying opacity, with a 0.5 pt outline in the same color.
   - Slot A opacities, left to right: 0.95, 0.45, 0.75, 0.3, 0.85, 0.55, 0.35, 0.7.
   - Slot B opacities, left to right: 0.5, 0.9, 0.35, 0.7, 1.0, 0.4, 0.65, 0.8.
   - The shades are schematic only. They do not represent real feature values.
   - Under each row, regular-weight "Aligned codon features", centered on its column, at baseline y = 53.5.
4. **Converging arrows** in the slot colors:
   - Slot A: from (41, 56) to (52.2, 65.3), the middle of the left half of the joined vector.
   - Slot B: from (129, 56) to (117.8, 65.3), the middle of the right half.
5. **Concatenated vector:** 16 tiles in one row at y = 66.5, starting at x = 20, with the same size and spacing as above.
   - The 8 Slot A tiles come first, then the 8 Slot B tiles, with no extra gap between the two groups.
   - Reuse exactly the same opacities, so the vector visibly is the two rows joined in order.
6. **Concatenation label:** bold, centered at x = 85, baseline y = 82.5: "Concatenate [x_A, x_B]".
   - x_A is in Slot A color and x_B in Slot B color. The brackets and comma are #33373b.
   - The A and B subscripts are 5.5 pt, shifted 1.6 pt down.
   - Make sure a visible space follows the comma (for example, offset x_B by 2.2 pt).
7. **Prediction path:** one vertical column of four boxes, each 148 × 13 pt (rx 1.5) at x = 11, centered on x = 85. A gray arrow of about 8 pt joins each step, starting with one from below the label (y = 85.5) to the first box.
   - **LightGBM classifier**, y = 94.5. Solid fill #33373b, stroke #33373b 1.2 pt, bold white text. This is the only solid box: it marks the model.
   - **Predicted probability of a positive pair**, y = 116.5. Fill #f8fafb, stroke #b6c2c8 0.6 pt, regular-weight #33373b text.
   - **Decision threshold: 0.5**, y = 138.5. Same style as the box above.
   - **Predicted label: 1 or 0**, y = 160.5. Fill #f8fafb, stroke #77848c 1.2 pt, bold #33373b text.
   - Text baselines sit 9 pt below each box's top.

## Checks before delivering
- Render the PNG and inspect it.
- The two tile rows and the joined vector use identical opacities in the same order.
- No text overflows its box, no outline is cut off at the panel edge, and all text except the subscripts is 7 pt or larger at final size.
- Labels are spelled exactly as listed.



-----------------------------------------------------------------
# Dataset Generation Flowchart (with Task 2 filters)

Create one editable PowerPoint slide from the step descriptions below. Use one short action label per step and preserve the step numbers cited in Methods. Show the ≥20 selected positives per group at step 6 and connect the whole-corpus observed pairs in step 1 to steps 8 and 9. Keep a single line for the final split counts. The Input, Action, and Output lines below are design notes. Use native PowerPoint shapes and connectors, with text readable at manuscript width.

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
