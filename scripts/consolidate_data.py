#!/usr/bin/env python3
"""SmartDelay — consolidation des données brutes.

Produit dans data/consolidated/ :
  tunisair_flights.parquet / .csv   Train + Test Zindi (colonne `split`), texte brut
  nyc13_flights.parquet             nycflights13 (2013)
  nyc23_flights.parquet             nycflights23 (2023)
  bts_ontime.parquet                uniquement si des CSV mensuels BTS ont été acquis
  consolidation_contributions.csv   lignes apportées par chaque fichier source
  consolidation_report.csv          contrôle : somme des entrées == sortie
  schema_comparison_bts.csv         différences de schéma entre fichiers mensuels (si BTS)
  schema_mapping_proposal.csv       correspondance inter-sources proposée (sans transformation)

Les jeux tunisiens et internationaux restent séparés (aucune concaténation).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.consolidation import compare_schemas, consolidate_csv_files  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "consolidated"

SCHEMA_MAPPING = [
    # standard, tunisair, nycflights (13/23), bts, signification, remarque
    ("flight_date", "DATOP", "year+month+day", "FlightDate", "Date du vol",
     "Tunisair : date d'opération ; NYC/BTS : date de départ programmée (locale)"),
    ("airline_code", "FLTID (préfixe)", "carrier", "Reporting_Airline", "Code compagnie",
     "Tunisair : à extraire du préfixe de FLTID (TU, UG...) — non vérifié pour tous les préfixes"),
    ("flight_number", "FLTID (suffixe)", "flight", "Flight_Number_Reporting_Airline", "Numéro de vol", ""),
    ("origin_airport", "DEPSTN", "origin", "Origin", "Aéroport de départ (IATA)", ""),
    ("dest_airport", "ARRSTN", "dest", "Dest", "Aéroport d'arrivée (IATA)", ""),
    ("sched_dep_datetime", "STD", "sched_dep_time (+date)", "CRSDepTime (+FlightDate)",
     "Départ programmé", "Fuseau Tunisair non documenté ; NYC/BTS : heure locale"),
    ("sched_arr_datetime", "STA (format HH.MM.SS)", "sched_arr_time", "CRSArrTime",
     "Arrivée programmée", "NYC/BTS : heure locale de l'aéroport d'arrivée"),
    ("actual_dep_time", "— (absent)", "dep_time", "DepTime", "Départ réel", "Disponible après le départ"),
    ("actual_arr_time", "— (absent)", "arr_time", "ArrTime", "Arrivée réelle", "Disponible après l'arrivée"),
    ("dep_delay_min", "— (absent)", "dep_delay", "DepDelay", "Retard au départ (min)", ""),
    ("arr_delay_min", "— (absent)", "arr_delay", "ArrDelay", "Retard à l'arrivée (min)",
     "Variable cible de référence"),
    ("delay_min_unspecified", "target", "—", "—", "Retard (min) de nature non documentée",
     "NE PAS assimiler à arr_delay sans vérification"),
    ("aircraft_id", "AC", "tailnum", "Tail_Number", "Identifiant avion",
     "Tunisair : code compagnie + type + immatriculation abrégée (non vérifié)"),
    ("flight_status", "STATUS", "— (dérivable : dep_time manquant)", "Cancelled / Diverted",
     "Statut du vol", "Codes Tunisair non documentés"),
    ("distance_miles", "—", "distance", "Distance", "Distance (miles)", "À convertir en km si comparaison"),
    ("air_time_min", "—", "air_time", "AirTime", "Temps de vol (min)", "Disponible après le vol"),
    ("is_late_15", "dérivable de target (sens incertain)", "arr_delay >= 15", "ArrDel15",
     "Cible binaire proposée", "Construction lors du nettoyage"),
]


def main() -> int:
    cfg = yaml.safe_load(open(ROOT / "config" / "project.yaml", encoding="utf-8"))
    chunksize = cfg["consolidation"]["chunksize"]
    OUT.mkdir(parents=True, exist_ok=True)
    contribs, reports = [], []

    # Tunisie — Train et Test restent distinguables via `split`
    tz = RAW / "tunisia" / "zindi"
    if (tz / "Train.csv").exists():
        c, r = consolidate_csv_files(
            "tunisair_zindi", [tz / "Train.csv", tz / "Test.csv"], OUT / "tunisair_flights.parquet",
            source_labels=["data/raw/tunisia/zindi/Train.csv", "data/raw/tunisia/zindi/Test.csv"],
            all_string=True, chunksize=chunksize,
            extra_constant_cols=[{"split": "train"}, {"split": "test"}],
            out_csv=OUT / "tunisair_flights.csv")
        contribs.append(c); reports.append(r)
        print(r)

    # International — un fichier par jeu, séparés
    for ds, path, label in [
        ("nycflights13", RAW / "international/nycflights13/flights.csv",
         "data/raw/international/nycflights13/flights.csv"),
        ("nycflights23", RAW / "international/nycflights23/converted_csv/flights.csv",
         "data/raw/international/nycflights23/flights.rda (via converted_csv/flights.csv)"),
    ]:
        if path.exists():
            out = OUT / ("nyc13_flights.parquet" if ds == "nycflights13" else "nyc23_flights.parquet")
            c, r = consolidate_csv_files(ds, [path], out, source_labels=[label], chunksize=chunksize)
            contribs.append(c); reports.append(r)
            print(r)

    # BTS mensuel — seulement si des fichiers réels existent
    bts_csv = sorted((RAW / "international/bts/csv").glob("*/*.csv")) if (RAW / "international/bts/csv").exists() else []
    if bts_csv:
        compare_schemas(bts_csv).to_csv(OUT / "schema_comparison_bts.csv", index=False)
        c, r = consolidate_csv_files("bts_ontime", bts_csv, OUT / "bts_ontime.parquet",
                                     source_labels=[p.relative_to(ROOT).as_posix() for p in bts_csv],
                                     chunksize=chunksize)
        contribs.append(c); reports.append(r)

    pd.concat(contribs).to_csv(OUT / "consolidation_contributions.csv", index=False)
    pd.DataFrame(reports).to_csv(OUT / "consolidation_report.csv", index=False)
    pd.DataFrame(SCHEMA_MAPPING, columns=["standard_name", "tunisair_zindi", "nycflights13_23", "bts_ontime",
                                          "meaning_fr", "remark_fr"]).to_csv(
        OUT / "schema_mapping_proposal.csv", index=False)
    print("Consolidation terminée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
