"""Tests unitaires : consolidation, valeurs manquantes, doublons, valeurs invalides.
Fixtures minuscules écrites dans tmp_path (jamais dans data/)."""
import pandas as pd
import pytest

from src import consolidation as C
from src import quality_audit as Q
from src.profiling import date_coverage


@pytest.fixture
def monthly(tmp_path):
    a = tmp_path / "2023_01.csv"
    b = tmp_path / "2023_02.csv"
    a.write_text("FlightDate,Origin,ArrDelay\n2023-01-01,JFK,5\n2023-01-01,JFK,5\n2023-01-02,LGA,\n")
    b.write_text("FlightDate,Origin,ArrDelay,Extra\n2023-02-01, EWR ,-3,x\n2023-02-02,JFK,20,y\n")
    return [a, b]


def test_consolidation_preserves_row_count_and_traceability(monthly, tmp_path):
    contrib, rep = C.consolidate_csv_files("demo", monthly, tmp_path / "out.parquet", chunksize=1)
    out = pd.read_parquet(tmp_path / "out.parquet")
    assert rep["row_count_preserved"] and len(out) == 5 == contrib["rows"].sum()
    assert list(contrib["rows"]) == [3, 2]
    assert out.groupby("source_file")["source_row"].apply(list).to_dict() == {
        "2023_01.csv": [1, 2, 3], "2023_02.csv": [1, 2]}
    assert out.duplicated(["FlightDate", "Origin", "ArrDelay"]).sum() == 1, "les doublons ne doivent pas être supprimés"
    assert out["ArrDelay"].isna().sum() == 1, "aucune imputation"
    assert not rep["schemas_identical"] and "Extra" in out.columns


def test_all_string_mode_keeps_raw_text(monthly, tmp_path):
    C.consolidate_csv_files("demo", monthly, tmp_path / "s.parquet", all_string=True)
    out = pd.read_parquet(tmp_path / "s.parquet")
    assert " EWR " in set(out["Origin"]), "les espaces d'origine sont conservés"
    assert "" in set(out["ArrDelay"]), "la valeur vide reste une chaîne vide"


def test_schema_comparison(monthly):
    s = C.compare_schemas(monthly)
    extra = s[(s["column"] == "Extra")].set_index("file")["present"].to_dict()
    assert extra == {"2023_01.csv": False, "2023_02.csv": True}


def test_missing_value_detection():
    df = pd.DataFrame({"a": ["x", None, "", "  ", "NA", "N/A"], "b": [1.0, None, 3, 4, 5, 6]})
    m = Q.missing_table(df, "t", exclude=[]).set_index("column")
    assert m.loc["a", ["null", "empty_string", "whitespace_only", "placeholder", "missing_total"]].tolist() == [1, 1, 1, 2, 5]
    assert m.loc["b", "missing_total"] == 1


def test_duplicate_detection_with_conflicts():
    df = pd.DataFrame({"ID": [1, 2, 3, 4], "date": ["d1", "d1", "d1", "d2"], "flt": ["A", "A", "A", "B"],
                       "status": ["ATA", "ATA", "SCH", "ATA"]})
    d = Q.duplicate_summary(df, "t", ["ID"], {"k": ["date", "flt"]}, ["status"]).set_index("check")
    exact = d.loc["doublons exacts (hors identifiants techniques)"]
    assert exact["rows_in_duplicate_groups"] == 2 and exact["redundant_rows"] == 1
    key = d.loc["clé candidate « k »"]
    assert key["rows_in_duplicate_groups"] == 3 and key["groups"] == 1 and key["conflicting_groups"] == 1


def test_invalid_iata_detection():
    s = pd.Series(["TUN", "tun", "XXXX", "ZZZ", None])
    assert Q.invalid_iata(s, {"TUN"}).tolist() == [False, True, True, True, True]


def test_class_distribution_threshold():
    c = Q.class_distribution(pd.Series([-5, 0, 14, 15, 60, None]))
    assert c == {"n": 5, "class_1": 2, "class_0": 3, "class_1_pct": 40.0}


def test_date_coverage():
    c = date_coverage(pd.Series(pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-03"])))
    assert c == {"first": "2020-01-01", "last": "2020-01-03", "days_covered": 2, "days_in_span": 3, "missing_days": 1}


def test_issues_frame_ids_and_order():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    i1 = Q.make_issue(df, "d", "x", "c", "desc", df["x"] > 2, "Faible", "r", "j", ["x"])
    i2 = Q.make_issue(df, "d", "x", "c", "desc", df["x"] > 0, "Critique", "r", "j", ["x"])
    f = Q.issues_frame([i1, i2])
    assert list(f["issue_id"]) == ["Q001", "Q002"] and f.iloc[0]["severity"] == "Critique"
    assert f.iloc[1]["n_affected"] == 2 and f.iloc[1]["pct_affected"] == 50.0
