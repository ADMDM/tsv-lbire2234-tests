# Installer et reproduire

## Installation du code

Depuis la racine du dépôt :

```bash
cd gabarit_2d
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test_*.py'
```

Les versions correspondent à l'environnement observé sous Python 3.12 sur Mac Apple Silicon. L'installation sur une autre plateforme peut nécessiter des versions compatibles de PyTorch et d'OpenCV ; elle n'est pas présentée comme déjà vérifiée. `--device auto` choisit MPS s'il est disponible, sinon CPU. Une demande explicite de MPS indisponible provoque une erreur claire.

## Refaire la vidéo V2 depuis la V1 vérifiée

Récupérer séparément :

1. La **vidéo source originale**, pas la vidéo avec superposition.
2. Le **dossier de travail V1 complet et vérifié** : `MANIFESTE.json`, `VERIFICATION.json`, tous ses fichiers de sortie, tous les TXT et `AUDIT_FUSION.jsonl`. Un petit ZIP de livraison ne remplace pas forcément ce dossier de travail.
3. Le checkpoint de segmentation des déchets qui a produit cette V1. Son empreinte doit être identique ; un fichier portant simplement le même nom ne suffit pas.

Les options ci-dessous utilisent des chemins d'exemple à remplacer par les fichiers récupérés. Chaque sortie doit être un nouveau dossier.

```bash
python refine_video.py \
  --baseline /chemin/absolu/vers/V1_complete \
  --source /chemin/absolu/vers/video_source.AVI \
  --litter-model /chemin/absolu/vers/best.pt \
  --tile-size 640 --tile-overlap 0.25 \
  --imgsz 960 --conf 0.15 --device auto \
  --out /chemin/absolu/vers/nouveau_resultat_V2

python verify_refinement.py \
  --delivery /chemin/absolu/vers/nouveau_resultat_V2
```

La taille de tuile doit correspondre au résultat de validation retenu. La commande 640 décrit la première configuration du protocole ; ne pas la présenter comme meilleure tant que la comparaison n'est pas terminée. Le seuil `--conf` doit rester identique à celui des masques globaux V1 réutilisés. Le programme refuse un mélange de seuils incompatible.

`--max-frames 150` permet un pilote. Ce résultat porte alors la mention de source partielle et ne peut pas être confondu avec la livraison complète. Pour la vidéo complète, omettre cette option ou mettre zéro.

## Refaire d'abord la référence V1

Récupérer le dossier de rails contenant `SOURCE_ET_PARAMETRES.json`, `AXE_ET_LIMITES.csv` et `FRAMES.csv`, la vidéo native et les deux checkpoints de **segmentation d'instances** : public et déchets. Les poids de détection avec rectangles seuls ne conviennent pas.

```bash
python infer_gabarit_2d.py \
  --rail-delivery /chemin/absolu/vers/rails_verifies \
  --source /chemin/absolu/vers/video_source.AVI \
  --public-model /chemin/absolu/vers/yolo26s-seg.pt \
  --litter-model /chemin/absolu/vers/best.pt \
  --public-imgsz 960 --litter-imgsz 960 \
  --public-conf 0.25 --litter-conf 0.15 \
  --device auto --out /chemin/absolu/vers/nouvelle_V1

python verify_gabarit_2d.py --delivery /chemin/absolu/vers/nouvelle_V1
```

L'option `--source` permet d'utiliser une copie locale de la vidéo sur un autre ordinateur. L'empreinte de cette vidéo doit toujours correspondre à la source du CSV de rails. Le code publié importe `rail_io.py` directement et ne nécessite plus l'ancienne option `--legacy-code`.

## Préparer et entraîner les déchets

Le jeu employé est [TACO](https://github.com/pedropro/TACO), avec les polygones officiels regroupés en une classe `dechet`. La référence exacte du dépôt, les adresses des métadonnées et leurs empreintes sont dans `provenance/TACO_SOURCE.json`. Les photos ne sont pas republiées dans ce dépôt.

Créer dans un répertoire de données extérieur à Git `01_SOURCES/TACO_20261108/`. Y placer le `annotations.json` officiel correspondant à la référence documentée et une copie de `provenance/TACO_SOURCE.json` nommée `SOURCE.json`. Le script de préparation utilise ensuite les liens officiels présents dans les annotations pour télécharger les photos. La disponibilité de ces liens peut évoluer : les fichiers manquants et exclusions sont consignés, sans inventer de remplacement.

```bash
python prepare_taco_seg.py --root /chemin/absolu/vers/donnees --mode all
python verify_taco_seg.py \
  --dataset /chemin/absolu/vers/donnees/02_DONNEES/TACO_SEG_20261108

python train_litter.py \
  --data /chemin/absolu/vers/donnees/02_DONNEES/TACO_SEG_20261108/data.yaml \
  --model /chemin/absolu/vers/yolo26n-seg.pt \
  --epochs 12 --batch 2 --imgsz 640 --device auto \
  --out /chemin/absolu/vers/nouveau_entrainement
```

Ne pas utiliser `--rebuild` sur les données gelées d'une expérience. Une nouvelle acquisition ou un nouvel entraînement peut produire un autre ensemble ou d'autres poids : il faut alors refaire une validation documentée. Cela ne recrée pas automatiquement les scores de l'expérience précédente.

Les annotations COCO d'origine sont conservées pour l'évaluation : certaines images ont plusieurs contours pour le même objet. La conversion utilisée pour l'entraînement YOLO peut introduire une liaison entre composantes ; l'évaluation dédiée ne doit pas prendre cette approximation pour la référence géométrique d'origine.

## Reproduire la comparaison des tuiles

Il faut le checkpoint exact de l'expérience, le dataset préparé gelé et le dossier d'évaluation globale VAL avec les prédictions natives, son manifeste et ses empreintes. Les chemins et dimensions doivent correspondre aux preuves présentes dans ces fichiers ; ce script expérimental refuse des copies remappées arbitrairement.

```bash
python evaluate_tiled_validation.py \
  --dataset /chemin/absolu/vers/TACO_SEG_20261108 \
  --baseline-evaluation /chemin/absolu/vers/VALIDATION_TACO_960_B1 \
  --model /chemin/absolu/vers/best.pt \
  --tile-size 640 --device auto \
  --out /chemin/absolu/vers/nouvelle_validation_tuiles
```

Le cache des prédictions de tuiles permet de reprendre une exécution inachevée avec `--resume`, seulement si les paramètres et toutes les empreintes correspondent. Une exécution terminée n'est pas écrasée. `--prepare-only` prépare les preuves et les annotations de référence sans lancer le modèle.

Le script ne doit pas être modifié pour accepter discrètement un autre checkpoint : une nouvelle expérience nécessite un protocole distinct. La comparaison des tuiles ne lit aucun fichier d'image ou d'annotation du test final.

## Préparer un paquet vérifié

La V2 complète doit avoir passé `verify_refinement.py`. Il faut aussi `METRICS.json` et son voisin `EVALUATION_MANIFEST.json` issus de la comparaison admissible : le paquet vérifie leur correspondance.

Le paquet expérimental est assemblé sur l'ordinateur où ses entrées gelées sont encore vérifiables. Copier les JSON de validation sur une autre machine ne réécrit pas leurs chemins et ne suffit pas à recréer leurs preuves. Le déplacement de la vidéo permis par `--source` concerne l'inférence V1/V2 ; il ne constitue pas une relocalisation automatique de tous les manifestes de validation. Pour simplement exploiter les résultats, récupérer le paquet déjà vérifié et utiliser ses CSV/TXT avec le lecteur.

```bash
python package_refinement.py \
  --run /chemin/absolu/vers/nouveau_resultat_V2 \
  --validation-report /chemin/absolu/vers/validation/METRICS.json \
  --notice docs/NOTICE_EQUIPE_GABARIT_V2.txt \
  --code . --out /chemin/absolu/vers/nouveau_paquet_V2.zip
```

Les notices accompagnent les CSV pour éviter de confondre le score réseau avec une erreur vraie, une intersection 2D avec un obstacle physique, ou une hypothèse mise à vérifier avec une voie libre.
