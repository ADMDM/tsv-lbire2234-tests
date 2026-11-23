# Projet TSV — LBIRE2234

Code partagé du projet de détection ferroviaire et de gabarit.

## Détection des rails et gabarit 2D — DeepLab

**[Ouvrir le guide unique](detection_rails_et_gabarit_2d/README.md)**

Cette contribution est regroupée dans `detection_rails_et_gabarit_2d/` :
segmentation des deux limites des rails, lissage, localisation GPS et réseau,
objets dans le couloir, vidéos de présentation et exports CSV.

- Un lanceur : `lancer.py`.
- Un guide : `README.md`.
- Un fichier de dépendances : `pyproject.toml`.
- Les fonctions sont rangées dans `src/` ; leurs contrôles dans `tests/`.

Depuis ce dossier, après installation et configuration des chemins locaux :

```sh
make check PYTHON=.venv/bin/python
make all PYTHON=.venv/bin/python
```

Les vidéos, poids, annotations et GPS de cette contribution se récupèrent
séparément dans le partage du groupe. Aucun de ces fichiers n'est ajouté par
la version compacte. Les anciens dossiers `rails_deeplab/`, `gabarit_2d/` et le
ZIP de code redondant sont remplacés par le dossier unique. Leur état antérieur
reste disponible dans l'historique, au commit
[`810f397`](https://github.com/MarieColignon/Data_science_project_LBIRE2234/tree/810f397741f34b154fbd70e40d3a1ac17441d1be).

## Autres contributions du groupe

Les programmes de ces dossiers sont conservés :

- [YOLO26](YOLO26/) : autre contribution de détection des rails.
- [Prétraitement et détection d'objets](preprocessing%2Bobject_detection_yolo26/README.md).
- [SegFormer](segformer/README.md).
- [Évolution de la végétation](Evolution/README.txt).
- [Gabarit](gabarit/) et [application / sorties](outputs/).
- [Standards ferroviaires africains](standards_ferroviaires_afrique.csv).

Les sorties des deux méthodes de rails doivent être comparées sur les mêmes
images, horodatages et coordonnées. Les résultats de développement DeepLab ne
constituent pas une mesure du gain de leur fusion. Le recouvrement d'un objet
dans un couloir 2D ne suffit pas à confirmer une collision en 3D.
