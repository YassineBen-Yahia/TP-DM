"""Audit de qualité SANS nettoyage.

Chaque contrôle renvoie des « issues » mesurées sur les données réelles :
jeu, colonne, catégorie, nombre et % d'enregistrements touchés, sévérité,
exemples réels, traitement recommandé pour la phase de nettoyage et justification.
Aucune valeur n'est modifiée : les DataFrame reçus ne sont jamais écrits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .datasets import hhmm_to_minutes, load_ourairports

PLACEHOLDERS = {"NA", "N/A", "NULL", "null", "None", "none", "nan", "NaN", "?", "-", "--", "n/a", "#N/A"}
SEVERITIES = ["Critique", "Élevée", "Moyenne", "Faible", "Info"]


@dataclass
class Issue:
    dataset: str
    column: str
    category: str
    description: str
    n_affected: int
    pct_affected: float
    severity: str
    examples: str
    recommendation: str
    rationale: str


def _examples(df: pd.DataFrame, mask: pd.Series, cols: list[str], n: int = 3) -> str:
    sub = df.loc[mask, [c for c in cols if c in df.columns]].head(n)
    return " | ".join("; ".join(f"{c}={row[c]!s}" for c in sub.columns) for _, row in sub.iterrows())


def make_issue(df, dataset, column, category, description, mask, severity, recommendation, rationale,
               example_cols) -> Issue:
    mask = mask.fillna(False).astype(bool)
    n = int(mask.sum())
    return Issue(dataset, column, category, description, n, round(100 * n / len(df), 4), severity,
                 _examples(df, mask, example_cols), recommendation, rationale)


# ------------------------------------------------------------------ valeurs manquantes
def missing_table(df: pd.DataFrame, dataset: str, exclude: list[str]) -> pd.DataFrame:
    """Nulls, chaînes vides, espaces seuls et marqueurs de remplacement, par colonne."""
    rows = []
    for c in df.columns:
        if c in exclude or c.startswith("x_"):
            continue
        s = df[c]
        null = s.isna()
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            st = s.astype("string")
            empty = st.eq("").fillna(False)
            ws = st.str.fullmatch(r"\s+").fillna(False)
            ph = st.str.strip().isin(PLACEHOLDERS).fillna(False)
        else:
            empty = ws = ph = pd.Series(False, index=s.index)
        total = null | empty | ws | ph
        rows.append({"dataset": dataset, "column": c, "rows": len(s), "null": int(null.sum()),
                     "empty_string": int(empty.sum()), "whitespace_only": int(ws.sum()),
                     "placeholder": int(ph.sum()), "missing_total": int(total.sum()),
                     "missing_pct": round(100 * total.mean(), 4)})
    return pd.DataFrame(rows)


def missing_by_month(df: pd.DataFrame, dataset: str, date_col: str, columns: list[str]) -> pd.DataFrame:
    m = df[date_col].dt.to_period("M").astype(str)
    out = df[columns].isna().groupby(m).mean().mul(100).round(3)
    out.index.name = "month"
    return out.reset_index().melt(id_vars="month", var_name="column", value_name="missing_pct").assign(dataset=dataset)


# ------------------------------------------------------------------ doublons
def duplicate_summary(df: pd.DataFrame, dataset: str, ignore: list[str], keys: dict[str, list[str]],
                      compare_cols: list[str]) -> pd.DataFrame:
    """Doublons exacts (hors colonnes techniques) et clés candidates.
    Pour chaque clé : lignes partageant la clé et groupes en conflit (valeurs différentes)."""
    content = [c for c in df.columns if c not in ignore and not c.startswith("x_")]
    rows = [{"dataset": dataset, "check": "doublons exacts (hors identifiants techniques)",
             "key": "+".join(content), "rows_in_duplicate_groups": int(df.duplicated(content, keep=False).sum()),
             "redundant_rows": int(df.duplicated(content, keep="first").sum()), "groups": None,
             "conflicting_groups": None}]
    for name, k in keys.items():
        dup = df.duplicated(k, keep=False)
        g = df.loc[dup].groupby(k, dropna=False)
        cmp_cols = [c for c in compare_cols if c not in k]
        conflicts = int((g[cmp_cols].nunique(dropna=False) > 1).any(axis=1).sum()) if dup.any() else 0
        rows.append({"dataset": dataset, "check": f"clé candidate « {name} »", "key": "+".join(k),
                     "rows_in_duplicate_groups": int(dup.sum()),
                     "redundant_rows": int(df.duplicated(k, keep="first").sum()),
                     "groups": int(g.ngroups) if dup.any() else 0, "conflicting_groups": conflicts})
    out = pd.DataFrame(rows)
    out["pct_rows"] = (100 * out["rows_in_duplicate_groups"] / len(df)).round(4)
    return out


def invalid_iata(series: pd.Series, known: set) -> pd.Series:
    s = series.astype("string").str.strip()
    return ~s.str.fullmatch(r"[A-Z0-9]{3}").fillna(False) | ~s.isin(known)


def known_iata_codes() -> set:
    a = load_ourairports()
    return set(a["iata_code"].dropna().astype(str))


def unknown_codes(df: pd.DataFrame, cols: list[str], known: set) -> str:
    vc = pd.concat([df.loc[invalid_iata(df[c], known), c] for c in cols]).value_counts()
    return ", ".join(f"{k} ({v})" for k, v in vc.head(10).items()) or "aucun"


def test_blocks(df: pd.DataFrame) -> str:
    d = pd.Series(sorted(df.loc[df["split"].eq("test"), "x_date"].dropna().unique()))
    if d.empty:
        return "aucun"
    g = (d.diff().dt.days != 1).cumsum()
    return " ; ".join(f"{x.min():%d/%m/%Y}-{x.max():%d/%m/%Y}" for _, x in d.groupby(g))


# ------------------------------------------------------------------ Tunisair
NON_COMMERCIAL_HINT = ["WKL", "AOG", "INT", "SGT", "PRO", "DAT"]


def audit_tunisair(df: pd.DataFrame) -> list[Issue]:
    ds = "tunisair"
    ex = ["ID", "DATOP", "FLTID", "DEPSTN", "ARRSTN", "STD", "STA", "STATUS", "AC", "target", "split"]
    iata = known_iata_codes()
    tr = df["split"].eq("train")
    tmin = df["x_target_min"]
    issues = [
        make_issue(df, ds, "target", "Cible", "Nature du `target` non documentée (retard au départ ou à "
                   "l'arrivée ?) ; ATD/ATA absents des fichiers, donc impossible de recalculer un retard "
                   "à l'arrivée", tr, "Critique",
                   "Ne pas nommer la cible « retard à l'arrivée » ; utiliser `delay_min_unspecified` et "
                   "documenter l'hypothèse ; demander la définition à Zindi / Tunisair",
                   "La cible du projet (retard à l'arrivée >= 15 min) n'est pas vérifiable sur cette source",
                   ex),
        make_issue(df, ds, "target", "Manquant structurel", "`target` absent pour le fichier Test "
                   "(jeu de compétition sans étiquettes)", ~tr, "Info",
                   "Exclure Test.csv de l'entraînement et de l'évaluation (pas d'étiquette)",
                   "Absence voulue par la compétition, pas une erreur", ex),
        make_issue(df, ds, "STATUS/target", "Incohérence cible-statut", "Lignes Train de statut SCH ou DEL : "
                   f"target = 0 pour {100 * (tmin[tr & df['STATUS'].isin(['SCH', 'DEL'])] == 0).mean():.1f} % "
                   "d'entre elles ; le zéro traduit vraisemblablement l'absence de mesure (vol programmé non "
                   "réalisé / supprimé), pas un vol à l'heure", tr & df["STATUS"].isin(["SCH", "DEL"]),
                   "Élevée", "Exclure SCH et DEL du jeu d'apprentissage de la classification ; conserver "
                   "une trace du nombre exclu", "Ces zéros gonfleraient artificiellement la classe 0", ex),
        make_issue(df, ds, "STATUS", "Code non documenté", "Codes de statut (ATA, SCH, DEP, RTR, DEL) "
                   "sans définition officielle ; RTR (retour ?) et DEP (parti, arrivée non enregistrée ?) "
                   "sont des hypothèses", df["STATUS"].isin(["RTR", "DEP"]), "Moyenne",
                   "Garder ATA comme statut de référence ; traiter RTR/DEP comme cas particuliers "
                   "(analyse de sensibilité)", "Sens non vérifié : ne pas inventer de définition", ex),
        make_issue(df, ds, "DEPSTN/ARRSTN", "Valeur suspecte", "Départ = arrivée (même aéroport)",
                   df["DEPSTN"].eq(df["ARRSTN"]), "Élevée",
                   "Exclure du jeu de vols commerciaux après vérification ; ces lignes correspondent "
                   "surtout aux préfixes WKL/AOG/INT (activités non commerciales probables)",
                   "Un vol commercial relie deux aéroports distincts", ex),
        make_issue(df, ds, "FLTID", "Population hétérogène", "Préfixes FLTID non commerciaux probables "
                   f"({', '.join(NON_COMMERCIAL_HINT)}) — sens non documenté (AOG = Aircraft On Ground ?)",
                   df["x_airline_prefix"].isin(NON_COMMERCIAL_HINT), "Moyenne",
                   "Filtrer sur les préfixes commerciaux vérifiés (TU = Tunisair ; UG = Tunisair Express, nommée « Tuninter » dans la table OpenFlights, ancien nom avant Sevenair puis Tunisair Express en 2011) "
                   "et documenter le volume exclu", "Ne pas mélanger maintenance et vols passagers", ex),
        make_issue(df, ds, "FLTID", "Formatage", "Espaces en fin de FLTID (ex. 'TU 0712 ')",
                   df["FLTID"].ne(df["FLTID"].str.strip()), "Faible",
                   "Supprimer les espaces de début/fin (str.strip) dans la version nettoyée",
                   "Évite des identifiants distincts pour un même vol", ex),
        make_issue(df, ds, "STA", "Format incohérent", "STA utilise le format 'AAAA-MM-JJ HH.MM.SS' "
                   "(points) alors que STD utilise 'HH:MM:SS'", df["STA"].str.contains(r"\d{2}\.\d{2}\.\d{2}$"),
                   "Faible", "Parser STA avec le format explicite '%Y-%m-%d %H.%M.%S'",
                   "Un parseur générique échouerait ou intervertirait les champs", ex),
        make_issue(df, ds, "STD/STA", "Durée impossible", "Durée programmée STA-STD > 24 h (erreur de date "
                   "probable sur STA)", df["x_sched_duration_min"] > 24 * 60, "Moyenne",
                   "Marquer comme suspect ; corriger STA seulement si la date de STD + heure de STA "
                   "donne une durée plausible, sinon exclure", "Aucun vol Tunisair ne dure plus de 24 h", ex),
        make_issue(df, ds, "STD/STA", "Durée suspecte", "Durée programmée < 20 min",
                   df["x_sched_duration_min"] < 20, "Faible", "Vérifier la route ; conserver si vol réel court",
                   "Les durées très courtes peuvent être légitimes (TUN-MIR) ou des erreurs", ex),
        make_issue(df, ds, "STD/STA", "Fuseau horaire", "Fuseau de STD/STA non documenté (heure locale ou "
                   "UTC ?) ; la durée STA-STD peut donc mélanger deux fuseaux", df["x_route"].notna(),
                   "Moyenne", "Ne pas calculer de durée réelle sans connaître le fuseau ; convertir en UTC "
                   "via les fuseaux OurAirports seulement si la convention est confirmée",
                   "Soustraire des heures locales de fuseaux différents donne des durées fausses", ex),
        make_issue(df, ds, "target", "Valeur extrême", "target > 1440 min (plus de 24 h de retard)",
                   tmin > 1440, "Moyenne", "Ne pas supprimer d'office : conserver pour la classification "
                   "(classe 1) ; plafonner ou traiter à part pour une régression",
                   "Retards exceptionnels réels possibles (grèves, pannes)", ex),
        make_issue(df, ds, "DEPSTN/ARRSTN", "Code aéroport",
                   "Code IATA absent de l'instantané OurAirports actuel ; codes concernés : "
                   + unknown_codes(df, ["DEPSTN", "ARRSTN"], iata),
                   invalid_iata(df["DEPSTN"], iata) | invalid_iata(df["ARRSTN"], iata), "Faible",
                   "Créer une table de correspondance historique (ex. SXF = Berlin-Schönefeld, fermé en 2020) "
                   "avant la jointure géographique ; ne pas supprimer",
                   "OurAirports décrit l'état actuel des aéroports, pas l'état de 2016-2018", ex),
        make_issue(df, ds, "split", "Découpage Train/Test", "Test = mois entiers retirés de la chronologie "
                   "(" + test_blocks(df) + ") ; Train contient des vols avant ET après ces blocs : découpage par "
                   "blocs, non chronologique", ~tr, "Faible",
                   "Pour l'évaluation d'un modèle prédictif, utiliser un découpage temporel (passé -> futur) "
                   "à l'intérieur de Train", "Un découpage non chronologique peut surestimer la performance "
                   "(effets saisonniers partagés)", ex),
    ]
    return issues


# ------------------------------------------------------------------ NYC / BTS
def audit_nyc(df: pd.DataFrame, ds: str) -> list[Issue]:
    ex = ["year", "month", "day", "carrier", "flight", "origin", "dest", "sched_dep_time", "dep_time",
          "dep_delay", "sched_arr_time", "arr_time", "arr_delay", "air_time", "tailnum"]
    iata = known_iata_codes()
    canc = df["dep_time"].isna()
    dep_clock = hhmm_to_minutes(df["dep_time"]) - hhmm_to_minutes(df["sched_dep_time"])
    arr_clock = hhmm_to_minutes(df["arr_time"]) - hhmm_to_minutes(df["sched_arr_time"])
    dep_incons = df["dep_delay"].notna() & ((dep_clock - df["dep_delay"]) % 1440 != 0)
    arr_incons = df["arr_delay"].notna() & df["arr_time"].notna() & ((arr_clock - df["arr_delay"]) % 1440 != 0)
    issues = [
        make_issue(df, ds, "dep_time/dep_delay/arr_*", "Manquant structurel", "Vol annulé : dep_time "
                   "manquant (et donc dep_delay, arr_time, arr_delay, air_time)", canc, "Moyenne",
                   "Exclure les annulés de la classification « retard » (ou modéliser l'annulation à part) ; "
                   "ne jamais imputer leur retard", "Un vol annulé n'a pas de retard mesurable", ex),
        make_issue(df, ds, "arr_delay/air_time", "Manquant structurel", "Départ effectué mais arr_delay "
                   "manquant : vol dévié ou arrivée non enregistrée", ~canc & df["arr_delay"].isna(), "Moyenne",
                   "Exclure de la cible binaire ; les compter comme catégorie « dévié » pour l'analyse",
                   "La cible ne peut pas être construite sans arr_delay", ex),
        make_issue(df, ds, "tailnum", "Manquant", "Immatriculation manquante", df["tailnum"].isna(), "Faible",
                   "Laisser manquant ; catégorie « inconnu » si la variable est utilisée",
                   "Majoritairement des vols annulés", ex),
        make_issue(df, ds, "dep_delay", "Cohérence", "dep_delay différent de (dep_time - sched_dep_time) "
                   "modulo 24 h", dep_incons, "Info" if dep_incons.sum() == 0 else "Faible",
                   "Aucune correction : la cohérence confirme que les heures sont locales",
                   "Contrôle de la convention horaire", ex),
        make_issue(df, ds, "arr_delay", "Cohérence", "arr_delay différent de (arr_time - sched_arr_time) "
                   "modulo 24 h", arr_incons, "Faible" if arr_incons.sum() else "Info",
                   "Conserver arr_delay du BTS comme référence ; signaler ces lignes",
                   "arr_delay officiel BTS, calcul indépendant du fuseau", ex),
        make_issue(df, ds, "dep_time/arr_time", "Convention horaire", "Valeur 2400 (minuit, convention "
                   "BTS hhmm)", df["dep_time"].eq(2400) | df["arr_time"].eq(2400), "Faible",
                   "Convertir 2400 en 00:00 du jour suivant lors de la création de datetimes",
                   "Valeur légitime mais non parsable directement", ex),
        make_issue(df, ds, "arr_time", "Vol de nuit", "arr_time < dep_time (arrivée le lendemain ou "
                   "décalage horaire)", df["arr_time"] < df["dep_time"], "Info",
                   "Ne pas calculer de durée par soustraction d'heures locales ; utiliser air_time ou arr_delay",
                   "Les heures sont locales à chaque aéroport", ex),
        make_issue(df, ds, "arr_delay", "Valeur extrême", "arr_delay > 600 min (10 h)", df["arr_delay"] > 600,
                   "Faible", "Conserver (événements réels) ; robustesse via la cible binaire",
                   "Les retards extrêmes ne sont pas des erreurs a priori", ex),
        make_issue(df, ds, "arr_delay", "Valeur négative légitime", "arr_delay < 0 (arrivée en avance)",
                   df["arr_delay"] < 0, "Info", "Ne rien corriger : classe 0",
                   "Les avances sont des observations valides", ex),
        make_issue(df, ds, "origin/dest", "Code aéroport",
                   "Code IATA absent de l'instantané OurAirports actuel ; codes concernés : "
                   + unknown_codes(df, ["origin", "dest"], iata),
                   invalid_iata(df["origin"], iata) | invalid_iata(df["dest"], iata), "Faible",
                   "Table de correspondance historique (PBI est enregistré sous le code DJT dans l'instantané "
                   "OurAirports téléchargé ; identifiant ICAO KPBI inchangé) ; joindre de préférence par ICAO",
                   "OurAirports reflète les codes actuels, pas ceux de l'année des vols", ex),
        make_issue(df, ds, "dep_delay, dep_time, arr_time, air_time", "Fuite de données",
                   "Variables connues seulement après le départ (au-delà de H-1) — problème au niveau "
                   "variable : toutes les lignes sont concernées", pd.Series(True, index=df.index),
                   "Élevée", "Exclure des variables explicatives du modèle de prédiction à H-1",
                   "Sinon le modèle « voit » le retard qu'il doit prédire", ex),
    ]
    return issues


def issues_frame(issues: list[Issue]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(i) for i in issues])
    df["severity"] = pd.Categorical(df["severity"], SEVERITIES, ordered=True)
    df = df.sort_values(["severity", "dataset", "n_affected"], ascending=[True, True, False])
    df.insert(0, "issue_id", [f"Q{i:03d}" for i in range(1, len(df) + 1)])
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ cible
def class_distribution(delay: pd.Series, threshold: float = 15) -> dict:
    s = pd.to_numeric(delay, errors="coerce").dropna()
    late = int((s >= threshold).sum())
    return {"n": int(len(s)), "class_1": late, "class_0": int(len(s) - late),
            "class_1_pct": round(100 * late / len(s), 2) if len(s) else None}
