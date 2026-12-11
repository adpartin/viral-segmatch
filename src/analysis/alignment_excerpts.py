"""Write small FASTA excerpts from the final protein alignments for figure panels.

Each excerpt holds a few aligned sequences from each of two gap patterns of one
protein, so that a viewer such as Jalview shows where their gaps differ. The
alignments come from `site.alignment_dirs`, the same directories the codon
features are built from.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

from src.analysis.aggregate_allpairs_results import write_report_info
from src.utils.experiment_utils import file_sha256

SITE_CONFIG = Path('conf/site/aligned_4host_3subtype_2010_2025.yaml')
SEQUENCES_PER_PATTERN = 3
LINE_WIDTH = 60

# One entry per output file. `patterns` names the two gap patterns to contrast, in the order
# they appear in the file. `filters` restricts the records a pattern may be drawn from.
# `exclude` names proteins to pass over when a panel would otherwise show a sequence that
# distracts from what the panel is for; each entry says which protein and why.
PANELS = (
    {
        'name': 'ha_equal_length_internal_gaps',
        'protein': 'HA',
        'patterns': ('gap_pat001', 'gap_pat002'),
        'filters': {'host': 'Human', 'year': 2024},
    },
    {
        'name': 'ns1_trailing_gaps',
        'protein': 'NS1',
        'patterns': ('gap_pat001', 'gap_pat002'),
        'filters': {'host': 'Human', 'hn_subtype': 'H1N1', 'year': 2019},
        # This 230-residue protein differs from the other five sequences at five of the ten
        # alignment columns the panel shows as shared, which is the opposite of the panel's
        # point. It is carried by 16 isolates against 14 for the protein taken in its place.
        'exclude': ('464b85b58d6185f97dcb86e81f390f26',),
    },
    {
        'name': 'na_equal_length_trailing_gap',
        'protein': 'NA',
        'patterns': ('gap_pat001', 'gap_pat002'),
        'filters': {'host': 'Human', 'year': 2024},
    },
)


def read_alignment(path: Path) -> dict:
    """Read an aligned FASTA keyed by protein hash.

    Args:
        path: `aligned_proteins.fasta` from a final alignment directory.

    Returns:
        Aligned sequence for each protein hash, gaps included.

    Raises:
        ValueError: the file holds no records, a hash repeats, or the rows differ in width.
    """
    sequences = {}
    name = None
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            name = line[1:].strip()
            if name in sequences:
                raise ValueError(f'{path} holds {name} more than once.')
            sequences[name] = []
        elif line.strip():
            sequences[name].append(line.strip())
    joined = {name: ''.join(parts) for name, parts in sequences.items()}
    widths = {len(sequence) for sequence in joined.values()}
    if not joined or len(widths) != 1:
        raise ValueError(f'{path} holds {len(joined)} records with widths {sorted(widths)}.')
    return joined


def load_records(alignment_dir: Path) -> pd.DataFrame:
    """Join the selected CDS records to their gap pattern and unknown-residue columns.

    Args:
        alignment_dir: final alignment directory for one protein.

    Returns:
        One row per isolate, with `gap_pattern` and `x_columns` added.

    Raises:
        ValueError: a selected record has no gap pattern.
    """
    records = pd.read_parquet(alignment_dir / 'selected_cds.parquet')
    gaps = pd.read_csv(alignment_dir / 'gap_locations.csv', keep_default_na=False)
    joined = records.merge(gaps[['prot_hash', 'gap_pattern', 'x_columns']], on='prot_hash',
                           how='left', validate='many_to_one')
    if joined['gap_pattern'].isna().any():
        missing = int(joined['gap_pattern'].isna().sum())
        raise ValueError(f'{missing} records in {alignment_dir} have no gap pattern.')
    return joined


def choose_proteins(records: pd.DataFrame, pattern: str, filters: dict, count: int,
                    exclude: Sequence[str] = ()) -> pd.DataFrame:
    """Choose the most widely carried unambiguous proteins of one gap pattern.

    Proteins holding an unknown residue are skipped, because an X in the panel would read as
    a sequencing artifact rather than a gap. The rest are ranked by how many isolates carry
    them, so the panel shows common forms, and ties are broken by protein hash. Each chosen
    protein also gets one representative CDS, because many coding sequences encode the same
    protein and the codon features differ between them.

    Args:
        records: rows returned by `load_records`.
        pattern: gap pattern to draw from.
        filters: column values every chosen record must have.
        count: how many proteins to choose.
        exclude: protein hashes to pass over.

    Returns:
        One row per chosen protein, with its isolate count, an example assembly, and the
        `cds_dna_hash` of the coding sequence that the most isolates carry for it.

    Raises:
        ValueError: fewer than `count` proteins match.
    """
    chosen = records.loc[records['gap_pattern'] == pattern]
    for column, value in filters.items():
        chosen = chosen.loc[chosen[column] == value]
    chosen = chosen.loc[chosen['x_columns'] == '']
    chosen = chosen.loc[~chosen['prot_hash'].isin(list(exclude))]
    grouped = chosen.groupby('prot_hash').agg(
        isolates=('assembly_id', 'nunique'),
        cds_length=('cds_length', 'first'),
        example_assembly=('assembly_id', 'min'),
        hn_subtype=('hn_subtype', 'first'),
    ).reset_index()
    if len(grouped) < count:
        raise ValueError(f'Only {len(grouped)} proteins of {pattern} match {filters}; '
                         f'{count} are needed.')
    ranked = grouped.sort_values(['isolates', 'prot_hash'], ascending=[False, True])
    return ranked.head(count).merge(representative_cds(chosen), on='prot_hash',
                                    validate='one_to_one').reset_index(drop=True)


def representative_cds(records: pd.DataFrame) -> pd.DataFrame:
    """Pick the coding sequence that the most isolates carry for each protein.

    Ties are broken by CDS hash, so the choice does not depend on row order.

    Args:
        records: rows returned by `load_records`, already restricted to one panel group.

    Returns:
        One row per protein hash, with its `cds_dna_hash` and that CDS's isolate count.
    """
    counted = records.groupby(['prot_hash', 'cds_dna_hash']).agg(
        cds_isolates=('assembly_id', 'nunique'),
    ).reset_index()
    ranked = counted.sort_values(['prot_hash', 'cds_isolates', 'cds_dna_hash'],
                                ascending=[True, False, True])
    return ranked.drop_duplicates('prot_hash').reset_index(drop=True)


def build_panel(panel: dict, alignment_dir: Path) -> tuple[str, pd.DataFrame]:
    """Build one panel's FASTA text and the table describing its records.

    Args:
        panel: a `PANELS` entry.
        alignment_dir: final alignment directory for the panel's protein.

    Returns:
        The FASTA text and one row per sequence written.
    """
    alignment = read_alignment(alignment_dir / 'aligned_proteins.fasta')
    records = load_records(alignment_dir)
    shares = pd.read_csv(alignment_dir / 'gap_pattern_shares.csv', keep_default_na=False)
    gap_columns = shares.set_index('gap_pattern')['gap_columns'].to_dict()

    lines, rows = [], []
    for pattern in panel['patterns']:
        selected = choose_proteins(records, pattern, panel['filters'], SEQUENCES_PER_PATTERN,
                                   panel.get('exclude', ()))
        for number, row in enumerate(selected.itertuples(index=False), start=1):
            sequence = alignment[row.prot_hash]
            residues = len(sequence) - sequence.count('-')
            label = (f'{panel["protein"]}|{pattern}|{row.hn_subtype}|'
                     f'{residues}aa|{number:02d}')
            lines.append(f'>{label}')
            lines.extend(sequence[start:start + LINE_WIDTH]
                         for start in range(0, len(sequence), LINE_WIDTH))
            rows.append({'panel': panel['name'], 'label': label, 'protein': panel['protein'],
                         'gap_pattern': pattern, 'gap_columns': gap_columns[pattern],
                         'alignment_width': len(sequence), 'amino_acids': residues,
                         'cds_length': int(row.cds_length), 'hn_subtype': row.hn_subtype,
                         'isolates': int(row.isolates), 'example_assembly': row.example_assembly,
                         'prot_hash': row.prot_hash, 'cds_dna_hash': row.cds_dna_hash,
                         'cds_isolates': int(row.cds_isolates)})
    return '\n'.join(lines) + '\n', pd.DataFrame(rows)


def main() -> None:
    """Write every panel's FASTA and a table recording the sequences it holds.

    Returns:
        None. Exits non-zero when an alignment or a requested gap pattern is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fasta_dir', required=True, type=Path,
                        help='directory for the FASTA files; existing panels are replaced')
    parser.add_argument('--out_dir', required=True, type=Path, help='new report directory')
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f'output directory already exists: {args.out_dir}')

    site = yaml.safe_load(SITE_CONFIG.read_text())
    alignment_dirs = site['alignment_dirs']
    args.fasta_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True)

    tables, inputs = [], {}
    for panel in PANELS:
        alignment_dir = Path(alignment_dirs[panel['protein']])
        text, table = build_panel(panel, alignment_dir)
        fasta_path = args.fasta_dir / f'{panel["name"]}.fasta'
        fasta_path.write_text(text)
        tables.append(table)
        inputs[panel['name']] = {
            'alignment_dir': str(alignment_dir),
            'aligned_proteins_sha256': file_sha256(alignment_dir / 'aligned_proteins.fasta'),
            'selected_cds_sha256': file_sha256(alignment_dir / 'selected_cds.parquet'),
            'filters': panel['filters'],
            'patterns': list(panel['patterns']),
            'excluded_prot_hashes': list(panel.get('exclude', ())),
            'fasta': str(fasta_path),
            'fasta_sha256': file_sha256(fasta_path),
        }

    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(args.out_dir / 'alignment_excerpts.csv', index=False)
    inputs['site_config'] = {'path': str(SITE_CONFIG), 'sha256': file_sha256(SITE_CONFIG)}
    inputs['settings'] = {'sequences_per_pattern': SEQUENCES_PER_PATTERN,
                          'line_width': LINE_WIDTH}
    command = [sys.executable, '-m', 'src.analysis.alignment_excerpts', *sys.argv[1:]]
    write_report_info(args.out_dir, inputs, command=command)
    print(f'Wrote {len(PANELS)} FASTA panels with {len(combined)} sequences to {args.fasta_dir}')


if __name__ == '__main__':
    main()
