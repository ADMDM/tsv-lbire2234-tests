# TSV LBIRE2234 — dépôt privé de test

Copie complète de `MarieColignon/Data_science_project_LBIRE2234`, avec la contribution
rails DeepLab et gabarit 2D d'Adam regroupée en **deux modules importables**.
Ce dépôt sert aux essais du groupe avant de proposer une modification au dépôt source.

**Commencer par [TESTER.md](TESTER.md)** : installation, poids, essai rapide et retour de test.

- [Guide des interfaces et des CSV](INTEGRATION_RAILS.md)
- [Poids à télécharger](https://github.com/ADMDM/tsv-lbire2234-tests/releases/tag/tests-csv-v1)
- [Tests automatiques](https://github.com/ADMDM/tsv-lbire2234-tests/actions)
- [Faire un retour](https://github.com/ADMDM/tsv-lbire2234-tests/issues/new/choose)

| Module | Résultat |
|---|---|
| `detection_rails.py` | `rails.csv` : limites gauche/droite, axe, validité et identifiants communs |
| `gabarit_2d.py` | `gabarit_2d.csv` : masques d'objets, recouvrement 2D, contours et cas indéterminés |

La copie source et son historique sont conservés depuis le commit
[`8062d4b`](https://github.com/MarieColignon/Data_science_project_LBIRE2234/commit/8062d4b76eabaf8099dcd518469d6019c98fdf03).
Le tag local et distant `source-groupe-20261130` identifie cette base. Les autres
contributions restent disponibles ; leur exécution complète n'est pas certifiée
par les tests de ces deux modules. Rien n'est transféré automatiquement vers Marie.

Les tests CI sont synthétiques et sans poids. Une vraie évaluation des détections
requiert des images de référence et un protocole indépendant.
Le 30 novembre 2026, les 11 tests locaux et l'essai technique avec les poids
réussissent ; le démarrage sur GitHub Actions est bloqué avant exécution.
Voir [l'état des vérifications](TESTER.md#2-installer-lenvironnement-dintégration).

---

## Documentation héritée du projet source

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
