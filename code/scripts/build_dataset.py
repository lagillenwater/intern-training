"""Build data/enzymes.tsv from the raw UniProt tables.

Run from code/ (reads and writes data/ at the repository root):
  python -m scripts.build_dataset           task species -> data/enzymes.tsv
  python -m scripts.build_dataset --extra   EXTRA_SPECIES -> data/enzymes_extra.tsv (same columns, every row is test)
"""
import argparse

import pandas as pd

from helpers.data import EXTRA_SPECIES, SPECIES_ORDER, build_dataset, build_extra_dataset, load_raw, task_dir


def print_kept_counts(raw: dict[str, pd.DataFrame], df: pd.DataFrame) -> None:
    """Print raw, kept, and dropped (multi-class) row counts per species."""
    raw_counts = pd.Series({name: len(table) for name, table in raw.items()})
    kept = df["species"].value_counts().reindex(raw_counts.index, fill_value=0)
    print("Rows per species (raw, kept, dropped as multi-class):")
    print(pd.DataFrame({"raw": raw_counts, "kept": kept, "dropped": raw_counts - kept}))


def main() -> None:
    """Write data/enzymes.tsv and print per-species and per-split counts."""
    raw = {name: load_raw(name) for name in SPECIES_ORDER}
    df = build_dataset(raw)
    df.to_csv(task_dir() / "data" / "enzymes.tsv", sep="\t", index=False)
    print_kept_counts(raw, df)
    print("\nHuman rows per split:")
    print(df.loc[df.species == "human", "split"].value_counts())
    print("\nHuman class by split:")
    print(pd.crosstab(df.loc[df.species == "human", "ec_class"], df.loc[df.species == "human", "split"]))


def main_extra() -> None:
    """Write data/enzymes_extra.tsv and print per-species and per-class counts."""
    raw = {name: load_raw(name) for name in EXTRA_SPECIES}
    df = build_extra_dataset(raw)
    df.to_csv(task_dir() / "data" / "enzymes_extra.tsv", sep="\t", index=False)
    print_kept_counts(raw, df)
    print("\nClass by species:")
    print(pd.crosstab(df["species"], df["ec_class"]).reindex(list(raw)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra", action="store_true", help="build data/enzymes_extra.tsv from EXTRA_SPECIES")
    if parser.parse_args().extra:
        main_extra()
    else:
        main()
