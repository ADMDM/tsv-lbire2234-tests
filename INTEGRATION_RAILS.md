# Intégrer les rails et le gabarit 2D au programme commun

**Deux fichiers de code : `detection_rails.py` et `gabarit_2d.py`.**
Ils produisent respectivement `rails.csv` et `gabarit_2d.csv`.
Les poids sont fournis séparément. Le module n’importe aucun fichier de l’ancien
paquet `detection_rails_et_gabarit_2d/`. L’import ne lance aucune analyse, ne charge
aucun modèle et n’écrit aucun fichier. Les autres contributions restent intactes.

## Appeler la détection depuis la boucle commune

Le programme principal charge le détecteur une fois, puis lui transmet la même
image que celle utilisée par les objets, la segmentation et la profondeur.

```python
from detection_rails import RailDetector, iter_dataset, export_csv

rails_detector = RailDetector("models/rails_ego_tsv.pt")  # une seule fois

# Dossier déjà créé par extract_format.py du groupe.
dataset = "preprocessing+object_detection_yolo26/datasets/video2"

def analyser_frames():
    for image_rgb, info in iter_dataset(dataset):
        rails = rails_detector.detect(image_rgb, metadata=info)

        # Ici, transmettre image_rgb et info aux autres modules du groupe.
        # rails["segments"] est déjà disponible pour le gabarit/profondeur.
        # On peut aussi conserver rails["mask"] pour les traitements d'image.

        yield rails

export_csv(analyser_frames(), "resultats/rails.csv")
```

`export_csv` consomme les résultats un par un : pas de deuxième inférence, pas de
liste de tous les masques vidéo en mémoire. Si le programme possède déjà sa boucle
et ses images, appeler seulement `detect(image_rgb, metadata=info)` dans cette boucle.
`iter_dataset` est un lecteur facultatif, pas un second preprocessing.

Pour uniquement produire le CSV d’un dataset :

```python
from detection_rails import RailDetector

rails_detector = RailDetector("models/rails_ego_tsv.pt")
rails_detector.process_dataset(
    "preprocessing+object_detection_yolo26/datasets/video2",
    "resultats/rails.csv",
)
```

## Entrée et sortie de detect()

- `image` : tableau NumPy `uint8` RGB, de forme `(hauteur, largeur, 3)`, ou image
  PIL RGB. Avec une image OpenCV, appeler `detect(image_bgr, color_space="BGR", metadata=info)`.
- `metadata` : dictionnaire du preprocessing, contenant `video`, `frame`,
  `frame_video`, `temps_s`, et facultativement les dimensions et `time_basis`.
  Il n’est requis que pour exporter le CSV ; une image seule peut être analysée.
- L’image et les métadonnées d’entrée ne sont pas modifiées. Toutes les coordonnées
  retournées sont dans les dimensions de l’image reçue.

| Clé du résultat | Contenu |
|---|---|
| `metadata` | Copie des identifiants de la frame et de son temps |
| `image_width`, `image_height` | Dimensions exactes du repère de sortie |
| `mask` | Masque booléen `(H, W)` du couloir prédit, avant filtrage du profil |
| `segments` | Liste des portions continues acceptées ; vide si aucune |
| `rows` | Une ligne géométrique par hauteur échantillonnée, avec validité et coordonnées |
| `checkpoint_sha256`, `min_score`, `row_step` | Provenance et paramètres de la détection |

Chaque élément de `segments` fournit directement les tableaux NumPy suivants :

```python
for segment in rails["segments"]:
    u_centre = segment["u_centre"]
    v_centre = segment["v_centre"]
    w_px = segment["w_px"]
    gauche = segment["x_rail_gauche"]
    droite = segment["x_rail_droit"]
    # centre = (gauche + droite) / 2 ; w_px = droite - gauche
```

Les points sont ordonnés par `v_centre` croissant. Garder les segments séparés
pour tracer ou interpoler : aucune ligne ne doit relier deux portions séparées
par une absence de détection. `mask` peut contenir des zones rejetées par les
filtres du profil ; ce n’est pas un masque de validité des coordonnées.

## Raccordement aux contributions présentes

**SegFormer.** Le module `segformer/segmentation_scene.py` accepte une image PIL.
Avec une instance `scene` déjà chargée et l’image de la boucle ci-dessus :

```python
from PIL import Image
zones = scene.detect(Image.fromarray(image_rgb), target_size=image_rgb.shape[:2])
```

**Profondeur.** Les noms et formes `u_centre`, `v_centre`, `w_px` correspondent à
la fonction `calibrer_depth_par_rails` du fichier `Depth`. Après chargement de cette
fonction par le programme commun, ses paramètres peuvent recevoir directement les
tableaux d’un segment, avec une carte de profondeur aux mêmes dimensions. Le
raccordement de cette fonction a été testé sur une carte artificielle ; aucune
calibration de caméra ni précision en mètres n’est établie par ce test.

**Application/gabarit.** Les coordonnées sont déjà dans le bon repère : utiliser
les tableaux des segments directement. Ne pas les repasser dans la mise à
l’échelle automatique de `outputs/app.py:extraire_points_rail`, qui suppose une
résolution 1280 × 720 ou 1920 × 1080 et pourrait les redimensionner une seconde fois.
Le module ne fournit pas de focale supposée.

**YOLO.** Les champs `y`, `x_centre`, `x_rail_gauche`, `x_rail_droit`,
`largeur_pixels` ont les mêmes noms que dans son export. La correspondance entre
méthodes doit toutefois utiliser la frame source : le script YOLO existant compte
ses propres images à partir de 1, alors que le preprocessing produit des noms tels
que `frame_0000`. Une égalité de numéro séquentiel ne suffit pas. Le changement
présent ne modifie pas la méthode YOLO ni ses propres choix de frames.

## CSV commun

Séparateur `;` par défaut, comme `frames_info.csv`. Utiliser `delimiter=","` dans
`export_csv` ou `process_dataset` si le consommateur attend une virgule.

Le CSV conserve **sans renommer** `frame`, `frame_video`, `temps_s` du preprocessing,
et ajoute `video`. `timestamp_s` est un alias égal à `temps_s`, conservé pour les
lecteurs qui utilisent ce nom. Une ligne correspond à une hauteur `y` d’une frame.

Clé de correspondance conseillée : `(video, frame_video, y)`, après vérification
que les méthodes travaillent sur les mêmes dimensions et les mêmes hauteurs.
`frame` permet de retrouver directement les images et leurs labels d’objets.

Les lignes rejetées sont conservées avec `valid=0` et coordonnées vides. Les lignes
acceptées ont `valid=1`, un `segment_id`, et les deux limites plus l’axe et la largeur.
Pour consommer le CSV dans pandas :

```python
import pandas as pd
rails_df = pd.read_csv("resultats/rails.csv", sep=";")
points_valides = rails_df.loc[rails_df["valid"].eq(1)]
```

Le script conserve toutes les frames du manifeste et leurs temps, sans nouvelle
sélection ni rééchantillonnage. Les temps proviennent du calcul frame/FPS du
preprocessing, pas d’une extraction vérifiée des PTS natifs. Un CSV existant est
protégé ; en cas d’échec, un fichier `.partial` peut rester pour diagnostic.

## Installation, poids et ligne de commande

Python 3.11 ou plus récent ; environnement local vérifié sous Python 3.12.

```sh
python -m pip install numpy opencv-python torch segmentation-models-pytorch
python detection_rails.py --dataset "preprocessing+object_detection_yolo26/datasets/video2" --checkpoint "models/rails_ego_tsv.pt" --csv "resultats/rails.csv"
```

Le mode autonome `--video VIDEO --name NOM --step 6 --size vga` reste disponible :
il appelle le preprocessing existant avant la détection. Il ne sert pas dans la
boucle partagée qui possède déjà les images. `--row-step` concerne les hauteurs
analysées dans chaque image, pas la sélection des frames.

Poids recommandés : `experience_egopath_20261016_141426/modele/best.pt` (ego_tsv),
DeepLabV3+ / ResNet50, classes `background`, `couloir`, entrée réseau 640 × 480.
SHA-256 : `ae33ea22f1e8eead7e28349304d81a481b3bac3409110ef9dafc60a20b651abd`.
Ils sont à placer séparément au chemin passé au constructeur. Aucun poids n’est
inclus dans le ZIP et aucun téléchargement de modèle n’est lancé par ce module.

La préparation réseau (RGB, marges, normalisation ImageNet) et les règles du profil
reprennent la méthode existante. Le modèle prédit les limites du couloir ; les
coordonnées n’établissent pas une mesure physique des rails. Pas de lissage
temporel, de GPS ni de conversion en mètres dans ce module.

## Vérifications et portée

Vérifié : import isolé sans effet de bord, un seul chargement des poids pour
plusieurs appels, entrées RGB/BGR/PIL équivalentes, image inchangée, restitution
des dimensions, égalité des coordonnées avec la version précédente sur le test
de 3 frames, export direct et export du dataset identiques, 30 cas de profil et
appel de la fonction de profondeur sur données artificielles. Les tests de
raccordement ne mesurent pas une précision terrain et ne lancent pas SegFormer.

Les modules de cette contribution et leur documentation sont modifiés dans la copie locale.
L’application commune et les autres modèles ne sont pas automatiquement raccordés
par ces changements. Le workflow GitHub existant continue de tester l’ancien
paquet ; le nouveau module a été vérifié localement. Aucun push effectué.

## Gabarit 2D : un second module et un seul CSV

`gabarit_2d.py` reprend la méthode de la contribution existante : intersection
entre les **masques d'objets** et le couloir des rails. Il n'ajoute pas une enveloppe
métrique de train. Il produit uniquement `gabarit_2d.csv` dans le dossier de sortie.
Les calculs sont en pixels de la même image que celle des rails.

Dans une boucle commune, avec les masques déjà calculés par le groupe :

```python
from gabarit_2d import Gabarit2D

analyse_gabarit = Gabarit2D()  # une seule fois
# Dans la boucle où rails = detecteur_rails.detect(image_rgb, metadata=infos) :
gabarit = analyse_gabarit.analyze(rails, objets)
```

`objets` est une liste de dictionnaires. Chaque objet contient :

```python
objet = {
    "mask": masque_binaire,       # NumPy bool, 0/1 ou 0/255, dimensions H × W
    "class_name": "person",       # classe donnée par le détecteur
    "class_id": 0,                # facultatif
    "confidence_score": score,    # facultatif ; absent reste inconnu
    "model_source": "modele_du_groupe",  # facultatif
}
```

Le masque doit être une véritable segmentation. Le fichier `object_label.py`
du groupe exporte des rectangles YOLO ; ces rectangles seuls ne fournissent pas
les silhouettes nécessaires à ce calcul. Une liste vide indique qu'aucun objet
n'a été observé par le détecteur appelé, pas une preuve d'absence d'obstacles.

Si le programme commun ne fournit pas encore les masques, le module peut charger
les modèles de segmentation existants une seule fois :

```python
from gabarit_2d import ObjectDetector, Gabarit2D

objets_detector = ObjectDetector(
    "models/yolo26s-seg.pt",
    litter_model="models/dechets.pt",  # facultatif
)
analyse_gabarit = Gabarit2D()

# Dans la boucle commune :
detections = objets_detector.detect(image_rgb, rails)
gabarit = analyse_gabarit.analyze(rails, detections)
```

La détection publique utilise l'image entière ; le modèle de déchets optionnel
utilise le recadrage autour du couloir prévu par l'ancienne méthode. Sans couloir
observé, ce second passage est marqué `skipped_no_observed_corridor`. Les masques
sont remis dans le repère de l'image commune. Aucun rectangle ne remplace un masque.

### Utiliser les deux CSV successivement

Le CSV rails est réutilisé sans recalcul des rails ni nouvelle extraction vidéo :

```python
from detection_rails import RailDetector
from gabarit_2d import ObjectDetector, process_dataset

rails_detector = RailDetector("models/rails_ego_tsv.pt")
rails_detector.process_dataset(dataset, "resultats/rails.csv")

objets_detector = ObjectDetector("models/yolo26s-seg.pt")
process_dataset(dataset, "resultats/rails.csv", objets_detector,
                "resultats/gabarit_2d.csv")
```

En ligne de commande, depuis le dossier qui contient les deux scripts :

```sh
python -m pip install numpy opencv-python torch segmentation-models-pytorch ultralytics
python gabarit_2d.py --dataset "preprocessing+object_detection_yolo26/datasets/video2" --rails-csv "resultats/rails.csv" --public-model "models/yolo26s-seg.pt" --csv "resultats/gabarit_2d.csv"
```

Ajouter `--litter-model "models/dechets.pt"` pour utiliser le modèle déchets.
Les paramètres `--public-conf`, `--litter-conf`, `--public-imgsz`, `--litter-imgsz`
et `--device` sont configurables. Les chemins des poids doivent désigner des
fichiers locaux ; aucun modèle n'est téléchargé par le module.

Pour exporter des résultats déjà calculés dans une boucle personnalisée :
`gabarit_2d.export_csv(iterable_de_resultats, "resultats/gabarit_2d.csv")`.
Cette fonction traite les résultats en flux et ne relance aucun détecteur.

### Contenu de gabarit_2d.csv

Une ligne par objet observé, y compris hors couloir ou indéterminé. Si une frame
n'a aucun objet, une ligne `frame_status=no_object_observation` conserve sa présence.
Le séparateur est `;` par défaut, configurable en virgule. Les 53 colonnes comprennent :

| Groupe | Colonnes principales |
|---|---|
| Frame commune | `video`, `frame`, `frame_video`, `temps_s`, `timestamp_s`, dimensions |
| Objet | `observation_id`, `model_source`, `raw_detection_index`, `class_name`, `class_id`, `confidence_score` |
| Surface et support | `mask_pixel_count`, `support_pixel_count`, `unsupported_pixel_count`, `support_fraction`, `support_status` |
| Recouvrement 2D | `overlap_pixel_count`, `overlap_fraction`, `overlap_fraction_supported`, `relation_2d`, `relation_reason` |
| Formes complètes | `full_contours_json`, `intersection_contours_json` |
| Diagnostic | bord image/recadrage, `duplicate_suppressed`, `duplicate_of`, statut du modèle déchets |
| Provenance | empreintes des poids, seuils et tailles de détection, règle d'interpolation, repère |

Relations :

- `overlap_observed` : des pixels du masque de l'objet recouvrent le couloir connu.
- `no_overlap_observed` : aucun recouvrement et support des rails complet sur le masque.
- `indeterminate` : information insuffisante, masque vide ou aucune observation d'objet.

`overlap_fraction` est une proportion entre 0 et 1 de la surface totale du masque.
Un recouvrement inconnu reste vide ; il n'est pas remplacé par zéro.
`physical_intrusion_assessed=False` indique que le danger physique n'est pas évalué.
Aucune distance en mètres ni probabilité de collision n'est calculée.

Les champs de contours contiennent du JSON **à l'intérieur des cellules du CSV** :
ils conservent les coordonnées, les composantes et les trous. Aucun fichier JSON
ou TXT séparé n'est produit. Par exemple, pour relire un masque en mémoire :

```python
import json
from gabarit_2d import reconstruct_mask
contours = json.loads(ligne_csv["full_contours_json"])
masque = reconstruct_mask(contours, int(ligne_csv["image_width"]),
                          int(ligne_csv["image_height"]))
```

Le couloir est rempli entre les échantillons voisins du **même segment**, par
interpolation linéaire limitée (au maximum 16 pixels de séparation avec le réglage
automatique). Les ruptures de segments et les zones sans rails restent inconnues.
Les limites des rails ne sont pas déplacées. Les contrôles refusent les frames,
horodatages ou dimensions incompatibles entre le dataset et le CSV rails.

Si les deux modèles d'objets prédisent un doublon (IoU des masques > 0,6), le masque
public reste prioritaire comme dans la méthode existante. L'hypothèse déchets
écartée reste dans le CSV avec `duplicate_suppressed=True` : l'exclure des résultats
principaux. `duplicate_of` désigne la source et le `raw_detection_index` dans la
même frame. Cette version fournit des observations par frame, sans suivi temporel
ByteTrack ni identifiant de trajectoire persistant.

### Vérification de la sortie unique

Les 26 tests géométriques existants ont été exécutés sur les fonctions reprises.
Des tests supplémentaires contrôlent les trous des contours, les zones inconnues,
les doublons, les métadonnées incompatibles, l'import isolé et le refus d'écrasement.
Un test réel avec les poids publics et déchets a analysé les trois frames du
dataset de contrôle. Son dossier de sortie contient **uniquement le CSV**.
Il s'agit d'un test de raccordement, pas d'une évaluation de précision des objets.

La production de vidéos, images, TXT, rapports JSON et exports de points séparés
de l'ancien programme n'est pas reprise. Après succès, le seul résultat écrit
par le module est `gabarit_2d.csv`. En cas d'échec, un fichier `.partial` peut rester
pour diagnostic ; il ne doit pas être utilisé comme résultat terminé.
