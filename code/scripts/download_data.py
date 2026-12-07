"""Download reviewed, EC-annotated proteins for each species from UniProt.

Run from code/ (writes to data/ at the repository root):
  python -m scripts.download_data           task species -> data/raw/<name>.tsv and data/metadata.json
  python -m scripts.download_data --extra   EXTRA_SPECIES -> data/raw/<name>.tsv and data/metadata_extra.json
"""
import argparse
import datetime
import io
import json
from pathlib import Path

import pandas as pd
import requests

from helpers.data import EXTRA_SPECIES, SPECIES, SPECIES_ORDER, task_dir

STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
QUERY_TEMPLATE = "reviewed:true AND {field}:{taxon_id} AND ec:*"
FIELDS = "accession,organism_id,gene_primary,protein_name,ec,length,sequence,xref_eggnog"
COLUMNS = ["accession", "organism_id", "gene", "protein_name", "ec", "length", "sequence", "eggnog"]


def build_query(taxon_id: int, field: str = "organism_id") -> str:
    """Return the UniProt query for reviewed enzymes of one taxon.

    field="organism_id" matches that exact organism; field="taxonomy_id" also matches every taxon below it.
    """
    return QUERY_TEMPLATE.format(field=field, taxon_id=taxon_id)


def parse_uniprot_tsv(text: str) -> pd.DataFrame:
    """Parse UniProt TSV text into the standard columns; missing strings become ''."""
    df = pd.read_csv(io.StringIO(text), sep="\t", keep_default_na=False, dtype=str)
    df.columns = COLUMNS
    df["length"] = df["length"].astype(int)
    return df


def fetch_species(
    taxon_id: int, session: requests.Session | None = None, field: str = "organism_id"
) -> tuple[pd.DataFrame, str]:
    """Download one taxon; return the table and the UniProt release string."""
    session = session or requests.Session()
    params = {"query": build_query(taxon_id, field), "fields": FIELDS, "format": "tsv"}
    response = session.get(STREAM_URL, params=params, timeout=120)
    response.raise_for_status()
    return parse_uniprot_tsv(response.text), response.headers.get("X-UniProt-Release", "")


def download(
    taxa: dict[str, tuple[str, int]], out_dir: Path, metadata_name: str, session: requests.Session | None = None
) -> None:
    """Write out_dir/raw/<name>.tsv for each taxon and a metadata file recording the queries.

    taxa maps a name to (UniProt query field, NCBI taxon ID), in the order to download.
    """
    raw_dir = Path(out_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    counts, release = {}, ""
    for name, (field, taxon_id) in taxa.items():
        df, release = fetch_species(taxon_id, session, field)
        df.to_csv(raw_dir / f"{name}.tsv", sep="\t", index=False)
        counts[name] = len(df)
    metadata = {
        "downloaded": datetime.date.today().isoformat(),
        "uniprot_release": release,
        "query_template": QUERY_TEMPLATE,
        "taxa": {name: f"{field}:{taxon_id}" for name, (field, taxon_id) in taxa.items()},
        "fields": FIELDS,
        "counts": counts,
    }
    (Path(out_dir) / metadata_name).write_text(json.dumps(metadata, indent=2) + "\n")


def main(out_dir: Path, extra: bool = False) -> None:
    """Download the task species, or EXTRA_SPECIES when extra is True."""
    if extra:
        download(EXTRA_SPECIES, out_dir, "metadata_extra.json")
    else:
        download({name: ("organism_id", SPECIES[name]) for name in SPECIES_ORDER}, out_dir, "metadata.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=task_dir() / "data")
    parser.add_argument("--extra", action="store_true", help="download EXTRA_SPECIES instead of the task species")
    args = parser.parse_args()
    main(args.out, args.extra)
