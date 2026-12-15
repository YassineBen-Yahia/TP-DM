# Données Tunisair (non versionnées)

Les fichiers proviennent du concours **Zindi — Flight Delay Prediction Challenge**
(https://zindi.world/competitions/flight-delay-prediction-challenge/data). Les règles du concours interdisent
de les redistribuer, y compris sur GitHub : ils ne sont donc pas inclus dans ce dépôt.

## Obtenir les fichiers
1. Créer un compte Zindi, ouvrir la page du concours et accepter les règles.
2. Télécharger `Train.csv` et `Test.csv`.
3. Depuis la racine du dépôt :
   ```bash
   python scripts/download_data.py --sources tunisair_zindi --zindi-train chemin/Train.csv --zindi-test chemin/Test.csv
   python scripts/consolidate_data.py
   ```
4. Vérifier qu'il s'agit des mêmes fichiers que ceux analysés :
   ```bash
   python -c "from src.acquisition import verify_manifest; print(verify_manifest('data/manifests/acquisition_manifest.csv'))"
   ```
   Le résultat attendu est `[]` (empreintes SHA-256 de référence dans `data/manifests/acquisition_manifest.csv`).
