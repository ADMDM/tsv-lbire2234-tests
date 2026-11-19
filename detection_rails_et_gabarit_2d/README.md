# Détection des rails et gabarit 2D

**Commencer ici.** Ce dossier regroupe la contribution DeepLab, la localisation
ferroviaire, les objets dans le couloir et les exports destinés au gabarit.
Un seul lanceur, `lancer.py`, remplace les nombreux petits points d'entrée.
Le guide et les dépendances sont centralisés. Les essais historiques restent
dans l'historique Git et dans le projet local.

## Les éléments à connaître

| Élément | Rôle |
|---|---|
| `lancer.py` | Commande commune pour traiter, entraîner et évaluer |
| `projet.example.json` | Exemple à copier en `projet.local.json` avec les chemins locaux |
| `gps.example.json` | Réglages GPS CSV/OCR à adapter si la localisation est utilisée |
| `pyproject.toml` | Dépendances regroupées, avec profils d'inférence et d'entraînement |
| `Makefile` | Raccourcis `make check`, `make all`, `make test` |
| `src/` | Fonctions de calcul, organisées par rôle |
| `tests/` | Contrôles logiciels sur des cas synthétiques, sans vidéos privées |

Les sources gardent quelques modules cohérents pour permettre leur lecture et
leurs tests. Il n'est pas nécessaire de les ouvrir pour lancer une vidéo.

## 1. Installer et renseigner les chemins

Python 3.12, FFmpeg et ffprobe sont nécessaires. Sur Apple Silicon, utiliser un
Python arm64 pour MPS. Depuis ce dossier :

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ".[inference,test]"
cp projet.example.json projet.local.json
```

Dans `projet.local.json`, renseigner la vidéo source, ses poids rails et objets,
les dossiers de résultats et son SHA-256. Tous les chemins relatifs sont résolus
par rapport au fichier de configuration. Une seule installation suffit pour
l'inférence, les cartes et la présentation ; `inference_python` et
`presentation_python` peuvent aussi désigner deux environnements existants.

Pour inspecter la vidéo et obtenir son empreinte :

```sh
.venv/bin/python lancer.py inspecter --source data/video.mp4 --out inspection.local.json
```

Une vidéo filmée de côté peut être redressée avec l'option `--normalize-output`.
La source redressée reçoit sa propre empreinte. Le programme vérifie ses temps
et son nombre d'images. Les modèles et les vidéos doivent être récupérés dans
l'espace de partage du groupe : ils ne sont pas embarqués dans ce dépôt.

## 2. Lancer la vidéo et les CSV

```sh
make check PYTHON=.venv/bin/python
make all PYTHON=.venv/bin/python
```

Équivalent sans Make :

```sh
.venv/bin/python lancer.py pipeline --config projet.local.json --stage all
```

`--video-id MA_VIDEO` limite le traitement à une vidéo. `--stage predictions`
calcule uniquement les rails et les objets ; `--stage presentation` assemble
des résultats existants. `new_predictions: false` permet de réutiliser les
calculs déjà disponibles. Pour ne calculer que les rails, fixer
`detect_objects: false` et `objects_result: null`.

Les sources sont vérifiées avant de démarrer. Une étape complète n'est reprise
que si les identités enregistrées concordent ; une étape incomplète ou une
sortie existante incompatible provoque un arrêt. Pour refaire un rendu,
choisir un nouveau dossier `output`.

## 3. Ajouter la localisation si elle est disponible

Pour l'Afrique, le réseau de référence est
[AfTS-Db v3](https://doi.org/10.5281/zenodo.17861120), couche
`africa_railways_network.gpkg` (CC BY 4.0).
Le traitement vérifie l'empreinte de cette version du réseau. Le fond de carte
belge provient du jeu [Infrabel geosporen](https://opendata.infrabel.be/explore/dataset/geosporen/).
Les traces sont traitées localement.

Copier `gps.example.json` en `gps.local.json`. L'exemple contient les colonnes
CSV usuelles et une zone OCR adaptée aux vidéos TSV de trois minutes ; cette
zone doit être vérifiée pour toute autre incrustation. Les colonnes, unités et
horloges du CSV doivent correspondre au relevé fourni.

```sh
.venv/bin/python lancer.py gps --video data/video.mp4 --video-id MA_VIDEO \
  --gps-csv data/gps.csv --config gps.local.json \
  --network data/africa_railways_network.gpkg --out calculs/MA_VIDEO/gps
```

Pour lire l'incrustation vidéo sur Mac, remplacer `--gps-csv data/gps.csv` par
`--ocr`. Cette variante utilise Apple Vision et nécessite les outils Swift.
Renseigner ensuite `gps_result: "calculs/MA_VIDEO/gps"` et `map_mode: "africa"`
dans la configuration de présentation. Le GPS se prépare une fois avant le
rendu ; la commande `pipeline` ne le relit pas automatiquement.

Sans GPS, conserver `gps_result: null` et `map_mode: "none"`. Un seul point de
métadonnées ne devient pas un trajet. Pour TSV_record, conserver le CSV et les
instants UTC du relevé : le temps de la vidéo accélérée n'est pas le temps réel.
Le mode `belgium` affiche la trace GPS sur la carte, sans certifier la voie exacte.

## 4. Réentraîner ou évaluer

Les commandes donnent leur aide sans lancer d'apprentissage :

| Opération | Commande à compléter avec `--help` |
|---|---|
| Vérifier MPS/CPU, préparer, séparer ou entraîner les rails | `python lancer.py rails check`, `prepare-railsem`, `split`, `train` |
| Évaluer les masques rails | `python lancer.py rails evaluate` |
| Préparer l'extension ego-path | `python lancer.py preparer-egopath` |
| Exporter les annotations relues | `python lancer.py annotations --task corridor` |
| Préparer TACO | `python lancer.py preparer-taco` |
| Adapter le modèle d'objets | `python lancer.py entrainer-objets` |
| Évaluer sur les masques originaux | `python lancer.py evaluer-objets` |

L'apprentissage rails utilise Albumentations et dispose de son propre profil,
séparé de l'environnement YOLO pour conserver leurs dépendances OpenCV :

```sh
python3 -m venv .venv-training
.venv-training/bin/python -m pip install ".[rail-training,test]"
.venv-training/bin/python lancer.py rails train --help
```

L'entraînement objets utilise `.venv/bin/python lancer.py entrainer-objets`.
Les annotations non `reviewed` sont rejetées par l'export Labelme. Les captures
doivent être séparées entre apprentissage, développement et test. Les anciens
scripts d'annotation en lots et de fabrication de rapports ne sont plus dans
la livraison compacte ; ils restent dans l'historique et le projet local.

## Méthode et limites à conserver

- **Rails :** DeepLabV3+ / ResNet50, préapprentissage ferroviaire et annotations
  ego-path puis adaptation TSV. Les annotations ego-path entraînent DeepLab ;
  ce programme n'utilise pas les poids du TEP-Net publié. Le masque décrit le
  couloir entre les faces intérieures, pas l'épaisseur des rails.
- **Stabilité :** les limites sont filtrées ensemble avec un filtre causal
  adaptatif inspiré de One Euro. Coupure minimale 0,8 Hz, beta 15, remise à zéro
  après 0,15 s de rupture, ou 0,35 s à 5 images/s. Les limites brutes restent
  disponibles. Le milieu est affiché en trait noir fin.
- **Objets :** segmentation d'instances YOLO26s-seg généraliste et YOLO26n-seg
  adapté à TACO. Les masques sont confrontés au couloir ; les contours complets
  et les intersections sont conservés séparément. La règle de relecture des
  faux trains ne supprime pas toute la classe « train ».
- **Mètres :** l'échelle transversale locale est `g / (x_droite - x_gauche)`.
  L'écartement cartographié est une hypothèse nominale à confirmer ; 1,676 m
  est le cas de dimensionnement. Il ne s'agit ni d'une calibration 3D ni d'une
  distance aux objets. Les erreurs physiques inconnues restent vides.

Les résultats de développement conservés sont un Dice de **97,27 %** sur
12 images TSV et une MAE de l'axe **4,42 → 3,77 px** sur les sections communes
de deux variantes DeepLab. La baisse de 14,7 % ne mesure pas une fusion avec le
YOLO rails de l'autre contribution. Sur le test TACO original (173 images,
452 objets), l'AP50–95 est de 31,77 % et l'AP des petits objets de 1,65 %.
Les 25 variantes de tuilage n'ont pas été retenues. Ces résultats ne prouvent
pas une précision d'intrusion sur toutes les vidéos TSV. La réorganisation du
code ne réentraîne aucun modèle et ne crée pas un nouveau résultat scientifique.

Références : [DeepLabV3+](https://arxiv.org/abs/1802.02611),
[RailSem19](https://www.wilddash.cc/railsem19),
[ego-path](https://arxiv.org/abs/2403.13094),
[TACO](https://arxiv.org/abs/2003.06975),
[Ultralytics](https://docs.ultralytics.com/models/yolo26/),
[One Euro](https://gery.casiez.net/1euro/).
Les licences des données et des poids doivent être respectées séparément de ce code.

## Fichiers transmis à l'équipe gabarit

Un ZIP par vidéo contient la vidéo de présentation, les CSV et `LIRE_MOI.txt`.
Ces ZIP sont des résultats locaux à partager hors GitHub.

| Fichier | Contenu |
|---|---|
| `RAILS.csv` | Une ligne par image : segments gauche/droite, temps, milieu, GPS et vitesse disponibles |
| `POINTS_RAILS.csv` | Sections des deux rails, pixels et conversions conditionnelles en mètres |
| `OBJETS.csv` | Observations retenues : classe, suivi, score et relation avec le couloir |
| `POINTS_OBJETS.csv` | Contours complets et intersections, composants et trous distingués |
| `A_VERIFIER.csv` | Hypothèses à relire lorsqu'elles existent |

La jointure est `video_id` + `frame_index`. Les rails utilisent `video_time_s`,
les objets `time_video_s`, pour les mêmes instants vidéo. L'origine des pixels
est en haut à gauche, x vers la droite, y vers le bas. Les temps natifs sont
conservés ; `frame_index / fps` ne remplace pas les horodatages en présence de
lacunes. Le recadrage d'affichage ne modifie pas les pixels exportés. Une valeur
absente reste vide ; deux segments séparés ne doivent pas être reliés.

## Vérifier le code

```sh
make test PYTHON=.venv/bin/python
make test-rails PYTHON=.venv-training/bin/python
```

Les tests vérifient les contours, l'ignore, les horloges, le lissage, les GPS et
la protection des sorties. Ils ne mesurent pas une nouvelle précision terrain.
Les fichiers source restent accessibles dans `src/railtsv`, `src/objets`,
`src/localisation`, `src/presentation` et `src/preparation`.

## Passage de l'ancienne version à celle-ci

Les dossiers racine `rails_deeplab/` et `gabarit_2d/` ainsi que le ZIP de code
redondant sont remplacés par ce dossier unique. L'état antérieur complet est
identifié par le commit `810f397741f34b154fbd70e40d3a1ac17441d1be`.
Les fonctions de calcul conservées gardent leurs conventions et leurs formats.
Les documents dispersés sont réunis ici, les petits lanceurs sont regroupés
dans `lancer.py`, et seuls les essais utiles au fonctionnement retenu restent
dans la version active. Les annotations, modèles et vidéos locaux sont conservés.
