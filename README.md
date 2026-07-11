# LastWarAnalyzer — Prototype image + CSV

Ce premier prototype travaille sur une capture déjà enregistrée. Il ne capture pas encore directement le jeu.

## Contenu

- `main.py` : détection des portraits, OCR des dégâts et export CSV
- `config.json` : coordonnées et réglages
- `input/report.png` : ta capture de test
- `templates/` : modèles Murphy, Kimberly, Williams, Marshall et Adam
- `output/combats.csv` : résultat créé après l'analyse
- `debug/` : découpes conservées pour vérifier le cadrage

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

## Résultat CSV

Le format est volontairement simple :

```text
Timestamp;CombatId;Row;Hero;DamageMillions;TotalMillions;PortraitDistance;RawOcr
```

## Point de contrôle

Envoie-moi simplement le texte affiché par le premier test ainsi que, si nécessaire, les fichiers `debug/row_1_damage_processed.png` à `row_5_damage_processed.png`. On ajustera alors les cinq zones avant d'ajouter la capture directe par F8.

## Gestion du code avec Git

Le dépôt utilise la branche principale `main`.

Les éléments générés localement ne sont pas versionnés :

- `.venv/`
- `debug/`
- `output/`
- caches Python et fichiers temporaires

La capture `input/report.png` et les portraits de référence dans `templates/` restent versionnés afin de conserver un test reproductible.
