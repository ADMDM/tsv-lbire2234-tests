# Tester les rails et le gabarit 2D avant intégration au dépôt du groupe

Ce dépôt privé est une copie du projet complet, créée pour les essais de la contribution
Adam. Les tests se font ici. Le dépôt `MarieColignon/Data_science_project_LBIRE2234`
n'est pas modifié par ces essais.

## 1. Accéder au projet

Accepter l'invitation d'Adam, puis cloner le dépôt :

```sh
git clone https://github.com/ADMDM/tsv-lbire2234-tests.git
cd tsv-lbire2234-tests
```

Le téléchargement ZIP fonctionne aussi pour tester ; le clone conserve l'historique.

## 2. Installer l'environnement d'intégration

Python 3.12 est conseillé. Les versions des dépendances sont celles de l'environnement
local vérifié, avec leur présence sur PyPI contrôlée le 30 novembre 2026.

Sur macOS/Linux :

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-integration.txt
```

Sur Windows PowerShell :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-integration.txt
```

Ces dépendances couvrent les deux modules CSV. Les autres contributions du projet
conservent leurs propres instructions et dépendances. Leur exécution complète
n'a pas été validée dans cette intégration.

Pour lancer uniquement les contrôles de format et de géométrie, sans modèle :

```sh
python -m pip install -r requirements-tests.txt
python -m unittest discover -s tests_integration -v
```

Le workflow GitHub Actions `Contrats rails et gabarit CSV` est configuré pour
exécuter les mêmes tests. Un résultat vert vérifie les contrats logiciels,
pas la précision des détections.

État vérifié le 30 novembre 2026 : **11 tests réussis localement** ; les deux
commandes ci-dessous ont aussi fonctionné avec les vrais poids sur la vidéo
synthétique de six images. Sur GitHub, le démarrage est actuellement refusé
avant l'exécution des tests : aucune validation à distance n'est donc annoncée.
Les commandes locales restent utilisables indépendamment de GitHub Actions.

## 3. Récupérer les poids

Ouvrir la [release de test](https://github.com/ADMDM/tsv-lbire2234-tests/releases/tag/tests-csv-v1)
en étant connecté à un compte autorisé. Télécharger les trois fichiers dans `models/` :

```text
models/
├── rails_ego_tsv.pt
├── yolo26s-seg.pt
├── dechets.pt
├── README.md
└── SHA256.json
```

Les fichiers `.pt` ne sont pas inclus dans le clone. Le modèle DeepLab dépasse
100 MiB ; les poids sont donc distribués dans la release privée. Dans la copie
locale préparée sur le Mac d'Adam, ils sont déjà présents.

Option facultative si GitHub CLI est installé et connecté :

```sh
gh release download tests-csv-v1 --repo ADMDM/tsv-lbire2234-tests --dir models --pattern '*.pt'
```

Vérification des empreintes :

```sh
python -c "import hashlib,json,pathlib; p=pathlib.Path('models'); m=json.loads((p/'SHA256.json').read_text()); assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==d['sha256'] for n,d in m.items()); print('Poids vérifiés')"
```

## 4. Faire un premier essai technique

Une vidéo **synthétique de six images** est fournie. Elle vérifie que les étapes
s'enchaînent, même si aucun rail ou objet pertinent n'est détecté. Ce n'est pas une
vidéo ferroviaire réelle ni un test de précision.

Extraire les images avec le preprocessing commun, puis calculer les rails :

```sh
python detection_rails.py --video tests_integration/fixtures/video_synthetique.avi --name essai_groupe --step 1 --size vga --checkpoint models/rails_ego_tsv.pt --csv resultats/rails.csv
```

Utiliser ces mêmes images et le CSV rails pour le gabarit 2D :

```sh
python gabarit_2d.py --dataset "preprocessing+object_detection_yolo26/datasets/essai_groupe" --rails-csv resultats/rails.csv --public-model models/yolo26s-seg.pt --litter-model models/dechets.pt --csv resultats/gabarit_2d.csv
```

Les deux sorties d'analyse sont :

```text
resultats/
├── rails.csv
└── gabarit_2d.csv
```

Le preprocessing conserve ses images et métadonnées dans son dataset. Le module
gabarit ne produit pas de vidéo, image annotée ou TXT. Les contours sont dans le CSV.
Le mode automatique utilise CUDA, MPS sur Mac compatible, ou le CPU. Ajouter
`--device cpu` aux commandes pour demander explicitement le CPU.

Les exports existants sont protégés. Pour recommencer une détection sur les mêmes
images, utiliser `--dataset` pour les rails et choisir de nouveaux chemins de CSV.
Pour refaire l'extraction, choisir un autre `--name`.

## 5. Tester sur une vraie vidéo du groupe

Remplacer le chemin de la vidéo et le nom de dataset de la commande rails par ceux
de la vidéo choisie. Conserver exactement ce dataset pour les autres méthodes.
On peut aussi fournir directement un dataset du preprocessing via `--dataset`.

Le groupe doit vérifier :

- les noms de frames, `frame_video` et `temps_s` communs aux méthodes ;
- les dimensions des images et le repère des coordonnées ;
- les limites gauche/droite et l'axe sur quelques images représentatives ;
- les frames sans rails, sans objet, ou avec une observation partielle ;
- l'utilisation des contours d'objets par la partie gabarit/profondeur.

`valid=1` dans le CSV rails ne constitue pas une mesure de précision. Un
recouvrement 2D ne démontre pas une collision en 3D. Une silhouette d'objet est
nécessaire : les rectangles de `object_label.py` ne remplacent pas des masques.

## 6. Faire un retour avant toute modification du dépôt de Marie

Ouvrir une [issue de test](https://github.com/ADMDM/tsv-lbire2234-tests/issues/new/choose)
en indiquant la commande, le système, le nombre de frames et le problème observé.
Un modèle de retour est fourni. Le feedback utile est lié à une frame précise et
au CSV correspondant.

Si un membre propose une correction, il crée une branche dans ce dépôt de test
et une pull request **ici**. L'acceptation par le groupe reste une étape humaine.

Après validation, les changements peuvent être proposés au dépôt de Marie par
une branche et une pull request dédiées. Aucun transfert automatique n'est prévu.
Les modifications principales à reprendre sont `detection_rails.py`, `gabarit_2d.py`
et leur guide ; les fichiers de recette/CI sont à décider avec le groupe.

## Périmètre du dépôt

Tous les fichiers suivis et l'historique de la branche `main` source ont été
conservés. Base : commit `8062d4b76eabaf8099dcd518469d6019c98fdf03`, repéré par le tag
`source-groupe-20261130`. `Main/readme.md` est présent mais vide dans cette base.
L'interface Flask du groupe n'appelle pas automatiquement toute cette chaîne :
ce dépôt permet de tester les modules et leurs interfaces avant ce raccordement.

Les tests historiques sont conservés, configurés pour un déclenchement manuel.
Les tests CSV rapides sont configurés pour un déclenchement automatique, sous
réserve de la disponibilité de GitHub Actions indiquée ci-dessus. Ce réglage
concerne uniquement ce dépôt de test.
