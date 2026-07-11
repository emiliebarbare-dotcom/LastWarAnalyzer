# LastWarAnalyzer — Prototype OCR multipasse + CSV

Ce premier prototype travaille sur une capture déjà enregistrée. Il ne capture pas encore directement le jeu.

## Contenu

- `main.py` : détection des portraits, OCR multipasse des dégâts et export CSV
- `config.json` : coordonnées et réglages
- `input/report.png` : ta capture de test
- `templates/` : modèles Murphy, Kimberly, Williams, Marshall et Adam
- `output/combats.csv` : résultat créé après l'analyse
- `debug/` : découpes et variantes OCR conservées pour vérifier le cadrage

## Prérequis

- Windows 10 ou 11
- Python 3 installé avec le lanceur `py`
- Une connexion Internet uniquement lors de la première installation des dépendances et du modèle EasyOCR

Python 3.11 ou 3.12 est conseillé. EasyOCR et PyTorch peuvent ne pas encore prendre en charge toutes les versions très récentes de Python.

## Premier test

Double-clique sur :

```text
run_first_test.bat
```

Le premier lancement :

1. crée `.venv` ;
2. installe OpenCV, EasyOCR, Pillow et ImageHash ;
3. télécharge le modèle OCR ;
4. analyse `input/report.png` ;
5. remplit `output/combats.csv`.

Les lancements suivants seront beaucoup plus rapides.

## Lancement manuel

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\main.py --keep-debug
```

Pour analyser une autre image :

```powershell
.\.venv\Scripts\python.exe .\main.py --image "P:\captures\rapport.png" --keep-debug
```

## Ajouter Stetmann

Pour le moment, les modèles proviennent uniquement de la capture fournie.

Quand tu as une capture avec Stetmann :

1. place-la dans `input` ;
2. lance l'analyse avec `--keep-debug` ;
3. récupère le bon fichier `debug/row_X_portrait.png` ;
4. renomme-le `Stetmann.png` ;
5. place-le dans `templates`.

## OCR multipasse

Pour chaque ligne de dégâts, le prototype teste plusieurs variantes en mémoire :

- agrandissement ×4, ×6 et ×8 ;
- filtre bilatéral ;
- amélioration CLAHE ;
- seuillage Otsu normal et inversé ;
- seuillage adaptatif.

EasyOCR renvoie le texte et sa confiance pour chaque passe. Le programme favorise les lectures cohérentes avec le format du jeu, notamment la présence d'une décimale, puis affiche les trois meilleurs candidats.

Avec `--keep-debug`, chaque passe est enregistrée dans `debug/` ainsi qu'une copie `row_X_damage_best.png` de la variante retenue.

## Résultat CSV

Le format est volontairement simple :

```text
Timestamp;CombatId;Row;Hero;DamageMillions;TotalMillions;PortraitDistance;RawOcr
```

## Point de contrôle

Le rapport de référence doit produire : Murphy 19,7 M, Kimberly 125,6 M, Williams 9,6 M, Marshall 10,3 M et Adam 10,4 M, soit 175,6 M au total. En cas d’écart, conserver le texte affiché et les fichiers `debug/row_X_damage_*.png`.

## Gestion du code avec Git

Le dépôt utilise la branche principale `main`.

Les éléments générés localement ne sont pas versionnés :

- `.venv/`
- `debug/`
- `output/`
- caches Python et fichiers temporaires

La capture `input/report.png` et les portraits de référence dans `templates/` restent versionnés afin de conserver un test reproductible.
