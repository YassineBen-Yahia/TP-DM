"""Conversion des dates et des heures BTS (format hhmm) des jeux NYC.

Les heures BTS sont des entiers locaux (515 = 05:15) et minuit de fin de journée est codé
2400. Ce module les transforme en horodatages propres sans jamais deviner un fuseau horaire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def parse_hhmm_column(series: pd.Series, col_name: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Convertit une colonne numérique hhmm (0..2400) en composantes horaires propres.

    Args:
        series: Série numérique contenant des heures hhmm ou des valeurs manquantes.
        col_name: Nom de la colonne (pour des messages d'erreur explicites).

    Returns:
        Tuple (texte 'HH:MM', minutes depuis minuit, indicateur booléen « valait 2400 »).

    Raises:
        ValueError: si une valeur n'est pas une heure hhmm valide.
    """
    raw_int = pd.to_numeric(series, errors="coerce").round().astype("Int64")
    is_2400 = raw_int.eq(2400).fillna(False)

    valid_mask = raw_int.isna() | is_2400 | (
        (raw_int >= 0) & ((raw_int // 100) <= 23) & ((raw_int % 100) <= 59)
    )
    if not valid_mask.all():
        raise ValueError(f"Valeurs horaires hhmm invalides dans {col_name} : {series.loc[~valid_mask].head(5).tolist()}")

    # 2400 vaut 00:00 ; le report au jour suivant est porté par l'indicateur is_2400.
    normalized = raw_int.where(~is_2400, 0)
    hours = (normalized // 100).astype("Int16")
    minutes = (normalized % 100).astype("Int16")
    clock_text = hours.astype("string").str.zfill(2) + ":" + minutes.astype("string").str.zfill(2)
    return clock_text, (hours * 60 + minutes).astype("Int16"), is_2400


def add_clean_nyc_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la date du vol et les horodatages locaux harmonisés d'un jeu NYC.

    L'horodatage du départ programmé est reconstruit depuis (année, mois, jour, heure
    programmée) car la colonne brute time_hour est en UTC en 2013 mais en heure locale en 2023.

    Args:
        df: DataFrame NYC dédoublonné (colonnes brutes BTS).

    Returns:
        Copie du DataFrame enrichie des colonnes temporelles nettoyées.
    """
    out = df.copy()
    out["year_int"] = out["year"].round().astype("Int16")
    out["month_int"] = out["month"].round().astype("Int8")
    out["day_int"] = out["day"].round().astype("Int8")
    out["flight_date"] = pd.to_datetime(
        {"year": out["year_int"], "month": out["month_int"], "day": out["day_int"]}, errors="raise")

    sched_dep_str, sched_dep_min, sched_dep_2400 = parse_hhmm_column(out["sched_dep_time"], "sched_dep_time")
    sched_arr_str, _, sched_arr_2400 = parse_hhmm_column(out["sched_arr_time"], "sched_arr_time")
    act_dep_str, act_dep_min, act_dep_2400 = parse_hhmm_column(out["dep_time"], "dep_time")
    act_arr_str, _, act_arr_2400 = parse_hhmm_column(out["arr_time"], "arr_time")

    out["sched_dep_datetime"] = (
        out["flight_date"]
        + pd.to_timedelta(sched_dep_min.fillna(0).astype("int64"), unit="min")
        + pd.to_timedelta(sched_dep_2400.astype("int64"), unit="D")
    )
    out["sched_dep_hour_ts"] = out["sched_dep_datetime"].dt.floor("h")
    out["sched_dep_hour"] = (sched_dep_min // 60).astype("Int8")
    out["sched_dep_minute"] = (sched_dep_min % 60).astype("Int8")

    # Le jour du départ réel se déduit du retard : (heure prévue + retard) - heure réelle est un
    # multiple de 24 h. Cela couvre les retards qui passent minuit et les départs en avance.
    has_dep = act_dep_min.notna()
    dep_delay = pd.to_numeric(out["dep_delay"], errors="coerce").fillna(0.0)
    day_offset = np.where(
        has_dep,
        np.round((sched_dep_min.fillna(0).astype("float64") + dep_delay - act_dep_min.fillna(0).astype("float64")) / 1440.0),
        0.0,
    )
    actual_dep = (
        out["flight_date"]
        + pd.to_timedelta(day_offset.astype("int64"), unit="D")
        + pd.to_timedelta(act_dep_min.fillna(0).astype("int64"), unit="min")
    )
    out["actual_dep_datetime"] = actual_dep.where(has_dep, pd.NaT)

    # Les heures d'arrivée sont dans le fuseau de l'aéroport d'arrivée : on garde le texte local.
    out["sched_dep_time_local"] = sched_dep_str
    out["sched_arr_time_local"] = sched_arr_str
    out["actual_dep_time_local"] = act_dep_str
    out["actual_arr_time_local"] = act_arr_str
    out["dep_time_is_2400"] = act_dep_2400
    out["arr_time_is_2400"] = act_arr_2400 | sched_arr_2400
    return out
