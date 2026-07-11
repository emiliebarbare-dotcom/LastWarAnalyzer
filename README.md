# LastWarAnalyzer — Sprint 2

Cette version analyse automatiquement toutes les captures du dossier `input`, charge EasyOCR une seule fois, ignore les doublons et ajoute les résultats dans `output/combats.csv`.

## Utilisation rapide

Place les captures dans `input`, puis double-clique sur :

```text
run_analyzer.bat
```

Les formats pris en charge sont PNG, JPG, JPEG, WEBP et BMP.

## Commandes

Analyser tout le dossier :

```powershell
.\.venv\Scripts\python.exe .\main.py --keep-debug
```

Analyser une seule capture :

```powershell
.\.venv\Scripts\python.exe .\main.py --image ".\input\combat1.png" --keep-debug
```

Réanalyser une capture déjà enregistrée :

```powershell
.\.venv\Scripts\python.exe .\main.py --force
```

## Doublons

Chaque image reçoit un hash SHA-256. Une capture déjà présente dans le CSV est ignorée, même si son fichier a été renommé.

Le CSV contient désormais :

```text
Timestamp;CombatId;ImageFile;ImageHash;Row;Hero;DamageMillions;TotalMillions;PortraitDistance;RawOcr
```

Lors de la première exécution, un ancien CSV v0.3 est automatiquement migré vers ce format. Les anciennes lignes sont conservées, mais ne possèdent pas de hash et ne peuvent donc pas être reconnues rétroactivement comme doublons.

## Structure

```text
main.py                         point d'entrée Windows
src/lastwar_analyzer/core.py    OCR et analyse d'un rapport
src/lastwar_analyzer/storage.py historique CSV et migration
src/lastwar_analyzer/cli.py     traitement par lot et résumé
```

## Résultat de référence

La capture fournie doit produire un total de **175,6 M** : Murphy 19,7 M, Kimberly 125,6 M, Williams 9,6 M, Marshall 10,3 M et Adam 10,4 M.

## Git

Branche conseillée :

```powershell
git switch -c feature/batch-analysis
git add .
git commit -m "feat: add batch analysis and duplicate detection"
git push -u origin feature/batch-analysis
```


## Automatic layout detection

The analyzer now locates the five orange attacker portrait frames before cropping.
This supports screenshots with different widths, heights, padding, and vertical crops.
A report is written to CSV only when at least four rows contain both a known hero and a valid damage value.
