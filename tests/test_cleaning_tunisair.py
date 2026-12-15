import pandas as pd

from src.cleaning_tunisair import (
    add_tunisair_datetimes,
    assign_row_disposition,
    clean_tunisair_dataset,
    harmonize_tunisair_schema,
    normalize_tunisair_text,
    prepare_tunisair_input,
    split_and_validate_tunisair,
)


def _raw(rows):
    defaults = {
        "ID": "id", "DATOP": "2016-01-01", "FLTID": "TU 0712 ", "DEPSTN": "TUN",
        "ARRSTN": "CDG", "STD": "2016-01-01 23:30:00", "STA": "2016-01-02 01.00.00",
        "STATUS": "ATA", "AC": "TU 32AIMN", "target": 20.0, "split": "train",
        "source_file": "Train.csv", "source_row": 1,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def _harmonized(rows):
    return harmonize_tunisair_schema(
        add_tunisair_datetimes(normalize_tunisair_text(prepare_tunisair_input(_raw(rows))))
    )


def test_sequential_ids_text_and_midnight_datetime():
    rows = _raw([{}, {"ID": "id2", "source_row": 2, "split": "test"}])
    prepared = prepare_tunisair_input(rows)
    normalized = normalize_tunisair_text(prepared)
    parsed = add_tunisair_datetimes(normalized)
    assert prepared.record_id.tolist() == ["tunisair_000001", "tunisair_000002"]
    assert normalized.flight_id.iloc[0] == "TU 0712"
    assert normalized.flight_number.iloc[0] == "0712"
    assert parsed.sched_arr_datetime.iloc[0] == pd.Timestamp("2016-01-02 01:00")
    assert parsed.sched_duration_min.iloc[0] == 90


def test_target_is_created_only_for_retained_train_rows():
    h = _harmonized([{}, {"ID": "test", "source_row": 2, "split": "test"}])
    clean, rejected, _ = split_and_validate_tunisair(h)
    assert clean.is_delayed_15_unspecified.tolist() == [1]
    assert rejected.is_delayed_15_unspecified.isna().all()


def test_conflicting_shared_key_quarantines_whole_group():
    h = _harmonized([
        {},
        {"ID": "other-aircraft", "source_row": 2, "AC": "TU 32AIMO", "target": 30.0},
    ])
    disposition = assign_row_disposition(h)
    assert disposition.tolist() == ["quarantine_shared_key_conflict"] * 2


def test_first_matching_rule_and_row_balance():
    rows = [
        {"ID": "dup", "source_row": 1},
        {"ID": "dup", "source_row": 2},
        {"ID": "test", "source_row": 3, "split": "test"},
        {"ID": "scheduled", "source_row": 4, "STATUS": "SCH"},
    ]
    clean, rejected, ledger = clean_tunisair_dataset(_raw(rows))
    assert len(clean) == 1
    assert rejected.rejection_category.tolist() == [
        "exact_duplicate", "unlabeled_test_split", "non_operated_status_sch_del"
    ]
    assert sum(row["rows"] for row in ledger) == len(rows)
