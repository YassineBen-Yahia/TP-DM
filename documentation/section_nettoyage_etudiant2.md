# Nettoyage et préparation des données

## Jeux de New York

Les deux jeux BTS sont harmonisés vers un schéma commun. Les heures `hhmm` sont converties en heures locales; la valeur `2400` est interprétée comme minuit du jour suivant. Les heures prévues et réelles restent sans fuseau ajouté. Les vols sans retard d’arrivée sont exclus de la table d’apprentissage avec une raison explicite. La cible `class` vaut 1 lorsque `arr_delay_min` atteint 15 minutes, et 0 sinon.

## Données Tunisair

Le fichier consolidé réunit 117 166 lignes de Train et Test. Chaque ligne reçoit un identifiant séquentiel stable (`tunisair_000001`, etc.) et garde les références `source_file` et `source_row`. Les espaces sont nettoyés, le code compagnie et le numéro de vol sont séparés. Les heures STD (`AAAA-MM-JJ HH:MM:SS`) et STA (`AAAA-MM-JJ HH.MM.SS`) sont lues avec leurs formats propres. Aucun fuseau horaire n’est supposé. Les durées programmées supérieures à 24 heures ou inférieures à 20 minutes sont signalées dans `sched_duration_flag`, sans suppression ni correction.

Les règles de rejet sont appliquées dans un ordre fixe : doublons exacts (après normalisation), lignes Test sans cible, statuts SCH/DEL, statuts DEP/RTR, préfixes hors TU/UG, même aéroport de départ et d’arrivée, puis conflits de clé. Lorsqu’un groupe partage la date, le vol, la route et l’heure de départ prévue mais présente des informations incompatibles, toutes ses lignes sont mises en quarantaine. Les retards inconnus ne sont jamais imputés.

La cible Tunisair s’appelle `is_delayed_15_unspecified` : elle vaut 1 si `delay_min_unspecified` est au moins 15 minutes, sinon 0. La documentation de Zindi ne précise pas s’il s’agit du retard au départ ou à l’arrivée; cette cible ne doit donc pas être interprétée comme un retard d’arrivée confirmé.

## Contrôles et limites

Pour chaque jeu, le bilan vérifie `lignes d’entrée = lignes conservées + lignes rejetées`, avec des identifiants disjoints. Le tableau de sensibilité compare la proportion de retards aux étapes successives de filtrage Tunisair. Les chiffres exacts sont produits dans `results/cleaning_summary.csv` et affichés dans le Notebook 04; ils dépendent des fichiers Zindi locaux utilisés. Les fichiers Tunisair traités sont locaux et exclus du dépôt conformément aux règles du concours.
