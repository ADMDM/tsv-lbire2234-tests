# segmentation de la scène (végétation, constructions, infrastructure)

Détecte, sur une image de vue cabine, trois groupes d'objets avec leurs **masques exacts** .
Le module est indépendant du prétraitement : il prend une image PIL, et en option une carte de profondeur.

## Modèle
SegFormer-B5 entraîné sur ADE20K (150 classes), `nvidia/segformer-b5-finetuned-ade-640-640` (téléchargé automatiquement).
Un seul passage donne les trois groupes. Chaque groupe est la somme des probabilités de ses classes ;
un pixel est retenu si cette somme est >= 0,5. Aucun filtre de forme ni de position.

| Groupe | class_id (PROVISOIRE) | Classes ADE20K |
|---|---|---|
| vegetation | 0 | arbre (4), plante (17), palmier (72) |
| constructions | 1 | bâtiment (1), maison (25), baraque (79), kiosque (88), auvent (86), tente (114), abri (106), gratte-ciel (48) |
| infrastructure | 2 | poteau (93), panneau (43), pont (61) |

Les numéros de classe 0, 1 et 2 sont provisoires .

## Utilisation
```python
from PIL import Image
from segmentation_scene import SceneSegmenter, sauver_zones

seg = SceneSegmenter()                     # CPU ou GPU détecté automatiquement
image = Image.open("frame_0000.jpg").convert("RGB")
zones = seg.detect(image, target_size=(480, 640), depth_map=None)   # (hauteur, largeur) ; depth_map facultatif

for z in zones:
    z["group"], z["class_id"], z["mask"], z["depth"]    # mask : booléen (H, W)

sauver_zones(zones, "sortie", "frame_0000", (480, 640))  # facultatif : écriture sur disque
```

Chaque zone : `group`, `class_id`, `mask` (booléen, taille `target_size`), `depth` (moyenne de la zone, `None` sans carte).

## Sorties de `sauver_zones`
- `sortie/masks_<groupe>/frame_XXXX.png` : masque binaire du groupe (255 = présent, 0 = rien)
- `sortie/zones/frame_XXXX.png` : image 16 bits, 0 = rien, i = pixel de la zone numéro i
- `sortie/zones.csv` : une ligne par zone (`frame;zone_id;group;class_id;depth;pixels`)

## Réglages (dans `segmentation_scene.py`)
- `SEUIL` : probabilité minimale du groupe (0,5)
- `AIRE_MIN_PX` : surface minimale d'une zone (150 px), surchargeable par groupe avec `aire_min` (400 pour l'infrastructure)
- `depth_min` (paramètre de `SceneSegmenter`) : retire les pixels plus lointains avant de former les zones ; `None` = désactivé

## Limites connues
- SegFormer n'a pas de classe « rail » : la clôture (32) est retirée de l'infrastructure car elle est confondue avec les rails. 
- Sans coupe par profondeur, des bâtiments lointains alignés peuvent former de longues bandes. La profondeur de chaque zone est fournie (`depth`) pour filtrer ensuite.
- La profondeur est une disparité relative (grande = proche), qui varie d'une image à l'autre.

## Dépendances
`torch`, `transformers`, `opencv-python`, `numpy`, `Pillow`