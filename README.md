# plant-disease-generalization — préparation des données

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --download   # télécharge (commits figés), audite, découpe
```
Prévoir environ 5 Go libres. Graine : 42. Aucun entraînement n'est lancé.

`data/raw/` n'est jamais modifié après téléchargement. Certains noms de fichiers PlantDoc sont
rendus compatibles Windows/macOS (contenu des images inchangé).

| Fichier (data/processed/splits/) | Contenu |
|---|---|
| all_images.csv | toutes les images brutes, hachages, groupe, motif d'exclusion, ensemble |
| train.csv, validation.csv, test_plantvillage.csv | découpage PlantVillage 70/15/15 |
| test_plantdoc.csv | test terrain officiel |
| reserve_plantdoc_train.csv | train PlantDoc nettoyé, usage à décider |
| class_mapping.csv, distribution.csv, duplicates.csv | classes, effectifs, doublons |

Rapport à valider : `reports/validation_donnees.pdf`.
