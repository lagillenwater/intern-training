import datetime
import json

import pandas as pd
import pytest

from scripts.download_data import build_query, download, fetch_species, parse_uniprot_tsv

FIXTURE = ("Entry\tOrganism (ID)\tGene Names (primary)\tProtein names\tEC number\tLength\tSequence\teggNOG\n"
           "P04406\t9606\tGAPDH\tGlyceraldehyde-3-phosphate dehydrogenase\t1.2.1.12; 2.6.99.-\t335\tMGKV\tKOG0657;\n"
           "P06733\t9606\tENO1\tAlpha-enolase\t4.2.1.11\t434\tMSIL\t\n")


class FakeResponse:
    """Stands in for requests.Response: UniProt TSV text plus the release header."""

    def __init__(self, text: str):
        self.text = text
        self.headers = {"X-UniProt-Release": "2026_04"}

    def raise_for_status(self) -> None:
        pass


class FakeSession:
    """Stands in for requests.Session so download() runs offline; records each query sent."""

    def __init__(self):
        self.queries = []

    def get(self, url, params, timeout):
        self.queries.append(params["query"])
        return FakeResponse(FIXTURE)


def test_build_query():
    assert build_query(9606) == "reviewed:true AND organism_id:9606 AND ec:*"


def test_build_query_taxonomy_field():
    assert build_query(10239, field="taxonomy_id") == "reviewed:true AND taxonomy_id:10239 AND ec:*"


def test_download_writes_raw_tables_and_metadata(tmp_path):
    session = FakeSession()
    taxa = {"chicken": ("organism_id", 9031), "virus": ("taxonomy_id", 10239)}
    download(taxa, tmp_path, "metadata_extra.json", session=session)

    assert session.queries == [
        "reviewed:true AND organism_id:9031 AND ec:*",
        "reviewed:true AND taxonomy_id:10239 AND ec:*",
    ]
    virus = pd.read_csv(tmp_path / "raw" / "virus.tsv", sep="\t", keep_default_na=False, dtype=str)
    assert list(virus.columns) == ["accession", "organism_id", "gene", "protein_name", "ec", "length", "sequence", "eggnog"]
    assert list(virus.accession) == ["P04406", "P06733"]
    assert (tmp_path / "raw" / "chicken.tsv").exists()
    metadata = json.loads((tmp_path / "metadata_extra.json").read_text())
    assert metadata == {
        "downloaded": datetime.date.today().isoformat(),
        "uniprot_release": "2026_04",
        "query_template": "reviewed:true AND {field}:{taxon_id} AND ec:*",
        "taxa": {"chicken": "organism_id:9031", "virus": "taxonomy_id:10239"},
        "fields": "accession,organism_id,gene_primary,protein_name,ec,length,sequence,xref_eggnog",
        "counts": {"chicken": 2, "virus": 2},
    }


def test_parse_uniprot_tsv():
    df = parse_uniprot_tsv(FIXTURE)
    assert list(df.columns) == ["accession", "organism_id", "gene", "protein_name", "ec", "length", "sequence", "eggnog"]
    assert df.loc[0, "ec"] == "1.2.1.12; 2.6.99.-"
    assert df["length"].dtype.kind == "i"
    assert df.loc[1, "eggnog"] == ""


@pytest.mark.network
def test_fetch_species_ecoli():
    df, release = fetch_species(83333)
    assert len(df) > 1500 and release


@pytest.mark.network
def test_fetch_viruses_spans_many_organisms():
    df, release = fetch_species(10239, field="taxonomy_id")
    assert len(df) > 100 and df["organism_id"].nunique() > 10 and release
