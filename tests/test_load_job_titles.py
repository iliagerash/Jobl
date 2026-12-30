import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from load_job_titles import table_rows  # noqa: E402


def title(id_, status="kept", **values):
    row = {c: "" for c in ("merged_into", "other_en", "other_de", "other_fr", "other_es", "other_gr", "de_feminine")}
    row |= {"title_id": id_, "status": status, "category_id": "15", "en": f"Job {id_}"}
    row |= {c: f"{c} {id_}" for c in ("de", "fr_ca", "fr_fr", "es", "gr")}
    return row | values


def test_canada_gets_its_own_row_only_where_it_differs():
    rows, errors = table_rows([title("1", fr_ca="Vendeur", fr_fr="Vendeur"), title("2")], [])
    assert not errors
    assert [(r["title_id"], r["country"]) for r in rows if r["lang"] == "fr"] == [(1, None), (2, None), (2, "CA")]


def test_wordings_of_a_merged_title_go_to_the_one_that_stays():
    titles = [title("1", de="Verkäufer", de_feminine="Verkäuferin", other_de="Fachverkäufer"), title("2", "merged", merged_into="1")]
    wordings = [{"title_id": i, "language_code": "de", "wording": w} for i, w in (("2", "ladenhilfe"), ("1", "verkaufer"), ("1", "fachverkaufer"))]
    rows, errors = table_rows(titles, wordings)
    assert not errors
    assert next(r["names"] for r in rows if r["lang"] == "de") == ["Fachverkäufer", "ladenhilfe"]


def test_mistakes_in_the_file_are_reported():
    _, errors = table_rows([title("1", es="Cajero"), title("2", es="Cajero"), title("3", "merged", merged_into="9"), title("4", gr="")], [])
    assert len(errors) == 3
