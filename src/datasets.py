"""Chargement des jeux consolidés + variables exploratoires TEMPORAIRES.

Les colonnes ajoutées ici (préfixe `x_`) n'existent qu'en mémoire pour comprendre
les données ; elles ne sont jamais réécrites dans data/raw ou data/consolidated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONS = ROOT / "data" / "consolidated"

OURAIRPORTS = ROOT / "data" / "raw" / "complementary" / "airports" / "airports.csv"


def load_ourairports() -> pd.DataFrame:
    return pd.read_csv(OURAIRPORTS, keep_default_na=False, na_values=[""], low_memory=False)


def tunisian_iata_codes() -> set:
    """Codes IATA des aéroports tunisiens, lus dans OurAirports (iso_country = TN)."""
    a = load_ourairports()
    return set(a.loc[(a["iso_country"] == "TN") & a["iata_code"].notna(), "iata_code"])


TN_AIRPORTS = tunisian_iata_codes() if OURAIRPORTS.exists() else set()


@dataclass
class DatasetSpec:
    key: str
    label_fr: str
    path: Path
    group: str
    date_col: str            # colonne x_ de date (dérivée en mémoire si besoin)
    flight_id_cols: list
    origin_col: str
    dest_col: str
    airline_col: str | None
    aircraft_col: str | None
    numeric_cols: list
    categorical_cols: list
    target_note: str
    exclude_from_stats: list = field(default_factory=lambda: ["source_file", "source_row"])


SPECS = {
    "tunisair": DatasetSpec(
        key="tunisair", label_fr="Tunisair (Zindi, 2016-2018)", path=CONS / "tunisair_flights.parquet",
        group="tunisia", date_col="x_date", flight_id_cols=["FLTID"], origin_col="DEPSTN",
        dest_col="ARRSTN", airline_col="x_airline_prefix", aircraft_col="AC",
        numeric_cols=["x_target_min", "x_sched_duration_min"],
        categorical_cols=["FLTID", "DEPSTN", "ARRSTN", "STATUS", "AC", "x_airline_prefix", "split"],
        target_note="`target` = retard en minutes, nature (départ/arrivée) NON documentée par Zindi",
    ),
    "nyc13": DatasetSpec(
        key="nyc13", label_fr="NYC Flights 2013 (BTS)", path=CONS / "nyc13_flights.parquet",
        group="international", date_col="x_date", flight_id_cols=["carrier", "flight"],
        origin_col="origin", dest_col="dest", airline_col="carrier", aircraft_col="tailnum",
        numeric_cols=["dep_time", "sched_dep_time", "dep_delay", "arr_time", "sched_arr_time",
                      "arr_delay", "air_time", "distance", "hour", "minute"],
        categorical_cols=["carrier", "tailnum", "origin", "dest"],
        target_note="`arr_delay` = retard à l'arrivée (min) calculé par le BTS",
        exclude_from_stats=["source_file", "source_row", "rownames"],
    ),
    "nyc23": DatasetSpec(
        key="nyc23", label_fr="NYC Flights 2023 (BTS)", path=CONS / "nyc23_flights.parquet",
        group="international", date_col="x_date", flight_id_cols=["carrier", "flight"],
        origin_col="origin", dest_col="dest", airline_col="carrier", aircraft_col="tailnum",
        numeric_cols=["dep_time", "sched_dep_time", "dep_delay", "arr_time", "sched_arr_time",
                      "arr_delay", "air_time", "distance", "hour", "minute"],
        categorical_cols=["carrier", "tailnum", "origin", "dest"],
        target_note="`arr_delay` = retard à l'arrivée (min) calculé par le BTS",
    ),
}


def hhmm_to_minutes(x: pd.Series) -> pd.Series:
    """1430 -> 870 minutes depuis minuit (convention BTS hhmm ; 2400 = minuit)."""
    return (x // 100) * 60 + (x % 100)


def load(key: str, add_exploratory: bool = True) -> pd.DataFrame:
    spec = SPECS[key]
    df = pd.read_parquet(spec.path)
    if not add_exploratory:
        return df
    if key == "tunisair":
        df["x_date"] = pd.to_datetime(df["DATOP"], format="%Y-%m-%d", errors="coerce")
        df["x_std"] = pd.to_datetime(df["STD"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        df["x_sta"] = pd.to_datetime(df["STA"], format="%Y-%m-%d %H.%M.%S", errors="coerce")
        df["x_sched_duration_min"] = (df["x_sta"] - df["x_std"]).dt.total_seconds() / 60
        df["x_target_min"] = pd.to_numeric(df["target"], errors="coerce")
        df["x_airline_prefix"] = df["FLTID"].str.strip().str.extract(r"^([A-Z0-9]+)")[0]
        df["x_route"] = df["DEPSTN"] + "-" + df["ARRSTN"]
        df["x_domestic"] = df["DEPSTN"].isin(TN_AIRPORTS) & df["ARRSTN"].isin(TN_AIRPORTS)
    else:
        df["x_date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"]), errors="coerce")
        df["x_route"] = df["origin"] + "-" + df["dest"]
        cancelled = df["dep_time"].isna()
        diverted_like = df["dep_time"].notna() & df["arr_delay"].isna()
        df["x_status"] = np.select([cancelled, diverted_like], ["annulé (dep_time manquant)",
                                   "dévié / arrivée inconnue"], default="arrivé")
    return df
