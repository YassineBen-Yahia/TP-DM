"""Dictionnaire de données.

Les définitions textuelles viennent de la documentation officielle citée en
référence ; quand aucune documentation ne confirme le sens, `definition_verified`
vaut « non » et la description le dit explicitement. Les statistiques (exemple,
plage, manquants) sont MESURÉES sur les données réelles.
"""
from __future__ import annotations

import pandas as pd

from .quality_audit import missing_table

ZINDI_DOC = "https://zindi.world/competitions/flight-delay-prediction-challenge/data"
NYC13_DOC = "https://nycflights13.tidyverse.org/reference/flights.html"
NYC23_DOC = "https://moderndive.github.io/nycflights23/reference/flights.html"
TECH_DOC = "scripts/consolidate_data.py"

# colonne: (nom standard, description FR, unité, type, avant H-1, prédicteur potentiel, cible, risque fuite,
#           traitement recommandé, vérifiée)
TUNISAIR = {
    "ID": ("record_id", "Identifiant de ligne attribué par Zindi (train_id_N / test_id_N)", "—", "textuelle",
           "oui", "non", "non", "non", "Conserver comme clé technique, exclure du modèle", "oui"),
    "DATOP": ("flight_date", "Date du vol (Zindi : « Date of flight »)", "date", "temporelle", "oui", "oui",
              "non", "non", "Parser en date ; dériver jour de semaine, mois, saison", "oui"),
    "FLTID": ("flight_id", "Numéro de vol (Zindi : « Flight number ») ; préfixe = code compagnie ou code "
              "d'activité (TU, UG, WKL, AOG...) dont le sens n'est pas documenté", "—", "catégorielle", "oui",
              "oui", "non", "non", "Supprimer les espaces de fin ; séparer préfixe et numéro", "partiel"),
    "DEPSTN": ("origin_airport", "Aéroport de départ (Zindi : « Departure point ») — code IATA", "—",
               "catégorielle", "oui", "oui", "non", "non", "Valider contre OurAirports + table historique", "oui"),
    "ARRSTN": ("dest_airport", "Aéroport d'arrivée (Zindi : « Arrival point ») — code IATA", "—", "catégorielle",
               "oui", "oui", "non", "non", "Idem DEPSTN ; signaler départ = arrivée", "oui"),
    "STD": ("sched_dep_datetime", "Heure de départ programmée (« Scheduled Time departure ») ; fuseau NON "
            "documenté", "date-heure", "temporelle", "oui", "oui", "non", "non",
            "Parser '%Y-%m-%d %H:%M:%S' ; fuseau à confirmer avant conversion UTC", "partiel"),
    "STA": ("sched_arr_datetime", "Heure d'arrivée programmée (« Scheduled Time arrival ») ; format avec points "
            "HH.MM.SS ; fuseau NON documenté", "date-heure", "temporelle", "oui", "oui", "non", "non",
            "Parser '%Y-%m-%d %H.%M.%S' ; marquer les durées > 24 h", "partiel"),
    "STATUS": ("flight_status", "Statut du vol (« Flight status ») ; codes ATA, SCH, DEP, RTR, DEL NON définis "
               "par Zindi (ATA = Actual Time of Arrival probable)", "—", "catégorielle", "non", "non", "non",
               "oui", "Utiliser pour filtrer (ATA) ; ne pas utiliser comme prédicteur (connu après le vol)", "non"),
    "AC": ("aircraft_id", "Code avion (« Aircraft Code ») : code opérateur + type + immatriculation abrégée "
           "(structure déduite, non documentée)", "—", "catégorielle", "partiel", "oui", "non", "faible",
           "Décomposer opérateur / type avec prudence ; l'affectation avion peut changer le jour J", "partiel"),
    "target": ("delay_min_unspecified", "Retard du vol en minutes (page Zindi : une valeur de 30 signifie 30 "
               "minutes de retard) ; départ ou arrivée NON précisé ; jamais négatif", "minutes", "numérique",
               "non", "non", "oui", "oui", "Construire is_late_15 seulement sur STATUS = ATA, en documentant "
               "l'hypothèse sur la nature du retard", "partiel"),
    "split": ("split", "Colonne technique ajoutée à la consolidation : fichier d'origine Train ou Test", "—",
              "catégorielle", "—", "non", "non", "non", "Conserver pour la traçabilité", "oui"),
}

NYC_COMMON = {
    "year": ("year", "Année du vol (date de départ programmée)", "année", "temporelle", "oui", "oui", "non",
             "non", "Combiner avec month/day en date", "oui"),
    "month": ("month", "Mois du vol", "mois (1-12)", "temporelle", "oui", "oui", "non", "non", "Idem", "oui"),
    "day": ("day", "Jour du mois", "jour (1-31)", "temporelle", "oui", "oui", "non", "non", "Idem", "oui"),
    "dep_time": ("actual_dep_time", "Heure réelle de départ, format hhmm, heure locale (vérifié : dep_delay = "
                 "dep_time - sched_dep_time modulo 24 h)", "hhmm", "temporelle", "non", "non", "non", "oui",
                 "Exclure des prédicteurs ; NA = vol annulé", "oui"),
    "sched_dep_time": ("sched_dep_time", "Heure de départ programmée, format hhmm, heure locale", "hhmm",
                       "temporelle", "oui", "oui", "non", "non", "Convertir en minutes depuis minuit", "oui"),
    "dep_delay": ("dep_delay_min", "Retard au départ en minutes ; négatif = départ en avance", "minutes",
                  "numérique", "non", "non", "cible alternative", "oui", "Exclure des prédicteurs à H-1", "oui"),
    "arr_time": ("actual_arr_time", "Heure réelle d'arrivée, hhmm, heure locale de l'aéroport d'arrivée",
                 "hhmm", "temporelle", "non", "non", "non", "oui", "Exclure des prédicteurs", "oui"),
    "sched_arr_time": ("sched_arr_time", "Heure d'arrivée programmée, hhmm, heure locale de l'arrivée", "hhmm",
                       "temporelle", "oui", "oui", "non", "non", "Convertir ; attention aux fuseaux", "oui"),
    "arr_delay": ("arr_delay_min", "Retard à l'arrivée en minutes (BTS) ; négatif = arrivée en avance",
                  "minutes", "numérique", "non", "non", "oui", "oui",
                  "Cible : is_late_15 = arr_delay >= 15 ; NA (annulé/dévié) exclu de la cible", "oui"),
    "carrier": ("airline_code", "Code IATA à deux caractères de la compagnie", "—", "catégorielle", "oui", "oui",
                "non", "non", "Joindre airlines pour le nom", "oui"),
    "flight": ("flight_number", "Numéro de vol", "—", "catégorielle", "oui", "oui", "non", "non",
               "Traiter comme catégorie (pas comme nombre)", "oui"),
    "tailnum": ("aircraft_id", "Immatriculation de l'avion", "—", "catégorielle", "partiel", "oui", "non",
                "faible", "NA fréquent pour les annulés ; joindre planes", "oui"),
    "origin": ("origin_airport", "Aéroport de départ (EWR, JFK, LGA)", "—", "catégorielle", "oui", "oui", "non",
               "non", "Clé de jointure météo", "oui"),
    "dest": ("dest_airport", "Aéroport de destination (code FAA/IATA)", "—", "catégorielle", "oui", "oui", "non",
             "non", "Joindre airports ; table historique des codes", "oui"),
    "air_time": ("air_time_min", "Temps passé en vol", "minutes", "numérique", "non", "non", "non", "oui",
                 "Exclure des prédicteurs", "oui"),
    "distance": ("distance_miles", "Distance entre aéroports", "miles", "numérique", "oui", "oui", "non", "non",
                 "Convertir en km si comparaison avec d'autres sources (× 1,609344)", "oui"),
    "hour": ("sched_dep_hour", "Heure programmée de départ décomposée (heures)", "heure", "numérique", "oui",
             "oui", "non", "non", "Variable temporelle utile", "oui"),
    "minute": ("sched_dep_minute", "Minutes de l'heure programmée de départ", "minutes", "numérique", "oui",
               "non", "non", "non", "Redondant avec sched_dep_time", "oui"),
    "time_hour": ("sched_dep_hour_ts", "Date et heure programmée arrondie à l'heure (POSIXct) ; représentation "
                  "différente selon la copie (2013 Rdatasets : UTC suffixé Z ; 2023 converti : heure locale "
                  "naïve) — mesuré", "date-heure", "temporelle", "oui", "oui", "non", "non",
                  "Reconstruire depuis year/month/day/hour + fuseau America/New_York", "oui"),
}
NYC13 = {"rownames": ("row_number_rdatasets", "Numéro de ligne ajouté par la copie CSV Rdatasets (n'existe pas "
                      "dans le paquet R)", "—", "numérique", "—", "non", "non", "non", "Clé technique", "oui"),
         **NYC_COMMON}
NYC23 = dict(NYC_COMMON)

META = {"tunisair": (TUNISAIR, ZINDI_DOC, "tunisair_zindi"), "nyc13": (NYC13, NYC13_DOC, "nycflights13"),
        "nyc23": (NYC23, NYC23_DOC, "nycflights23")}

COLUMNS = ["source_dataset", "original_column", "standardized_name", "description_fr", "data_type", "unit",
           "example", "values_or_range", "missing_count", "missing_pct", "variable_kind",
           "available_before_prediction", "potential_feature", "is_target", "leakage_risk",
           "recommended_treatment", "definition_verified", "source_reference"]


def _range(s: pd.Series, kind: str) -> str:
    if kind == "numérique" or pd.api.types.is_numeric_dtype(s):
        x = pd.to_numeric(s, errors="coerce")
        return f"min {x.min():g} ; max {x.max():g}"
    vc = s.value_counts()
    if len(vc) <= 8:
        return " | ".join(f"{k} ({v})" for k, v in vc.items())
    if kind == "temporelle":
        return f"{s.dropna().min()} → {s.dropna().max()}"
    return f"{len(vc)} valeurs distinctes ; top : " + ", ".join(map(str, vc.index[:5]))


def build_dictionary(dfs: dict) -> pd.DataFrame:
    rows = []
    for key, df in dfs.items():
        meta, doc, src = META[key]
        miss = missing_table(df, key, exclude=["source_file", "source_row"]).set_index("column")
        for col in df.columns:
            if col.startswith("x_") or col in ("source_file", "source_row"):
                continue
            if col not in meta:
                raise KeyError(f"Colonne non documentée dans le dictionnaire : {key}.{col}")
            std, desc, unit, kind, before, feat, target, leak, treat, verified = meta[col]
            ex = df[col].dropna()
            rows.append({"source_dataset": src, "original_column": col, "standardized_name": std,
                         "description_fr": desc + ("" if verified == "oui" else " [DÉFINITION NON VÉRIFIÉE]"),
                         "data_type": str(df[col].dtype), "unit": unit,
                         "example": str(ex.iloc[0]) if len(ex) else "", "values_or_range": _range(df[col], kind),
                         "missing_count": int(miss.loc[col, "missing_total"]),
                         "missing_pct": float(miss.loc[col, "missing_pct"]), "variable_kind": kind,
                         "available_before_prediction": before, "potential_feature": feat, "is_target": target,
                         "leakage_risk": leak, "recommended_treatment": treat, "definition_verified": verified,
                         "source_reference": TECH_DOC if col == "split" else doc})
    return pd.DataFrame(rows, columns=COLUMNS)


def dictionary_markdown(d: pd.DataFrame) -> str:
    out = ["# Dictionnaire de données — SmartDelay", "",
           "Généré par `scripts/build_data_dictionary.py` à partir des données réelles consolidées. "
           "Les définitions marquées **[DÉFINITION NON VÉRIFIÉE]** n'ont pas pu être confirmées par une "
           "documentation officielle : elles ne doivent pas être considérées comme acquises.", "",
           f"Nombre total de variables documentées : **{len(d)}**.", ""]
    for src, g in d.groupby("source_dataset", sort=False):
        out += [f"## {src}", "", "| Colonne | Nom standard | Description | Type | Unité | Exemple | Manquants | "
                "Avant H-1 | Prédicteur | Cible | Fuite | Vérifiée |", "|" + "---|" * 12]
        for r in g.itertuples():
            out.append(f"| `{r.original_column}` | `{r.standardized_name}` | {r.description_fr} | {r.variable_kind} | "
                       f"{r.unit} | `{r.example}` | {r.missing_count} ({r.missing_pct:.2f} %) | "
                       f"{r.available_before_prediction} | {r.potential_feature} | {r.is_target} | {r.leakage_risk} | "
                       f"{r.definition_verified} |")
        out += ["", "**Plages / valeurs et traitements recommandés**", ""]
        for r in g.itertuples():
            out.append(f"- `{r.original_column}` — {r.values_or_range} — *{r.recommended_treatment}*")
        out += ["", f"Référence : {g['source_reference'].iloc[0]}", ""]
    return "\n".join(out)
