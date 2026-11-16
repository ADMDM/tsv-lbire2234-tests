# Pour comprendre les scripts

## Paramètres modifiables de extract_format dans la commande de lancement :

--video : nom de fichier (cherché dans video/) ou chemin. Par défaut : la 1re du dossier video"

--out ="Nom du dossier créé dans datasets/ (par défaut : nom de la vidéo)"

--step = Garde 1 frame sur STEP (6 = on divise le nombre de frames par 6)"

--frames ="Alternative à --step : nombre total de frames voulu, réparties sur toute la vidéo"

--size ="Format des images : original (le plus élevé, défaut), vga, hd, fhd, 4k, LARGEURxHAUTEUR..."

--ext = "Format de fichier des images (png = sans perte mais beaucoup plus lourd)"

--jpg-quality = "Qualité JPEG (1-100)

--overwrite = "Si le dossier de sortie contient déjà des frames : les supprimer (avec leurs labels)"

## Paramètres modifiables de object_label daans la commande de lancement :

--dataset = Nom du dossier dans datasets/ contenant images/ (créé par extract_format.py)

--out" = Dossier de sortie dans datasets/ (par défaut : le même que --dataset)

--classes = Classes COCO pour YOLO26 (noms anglais ou numéros)

--extra = Objets pour YOLOE, en anglais et entre guillemets s'ils ont plusieurs mots (ex : "utility pole" "traffic sign")

--no-extra = Désactive YOLOE, utilise YOLO26 (COCO) seulement

--model = Poids YOLO26 (COCO)

--model-extra = yoloe-26m-seg.pt (Poids YOLOE-26)

--conf = "Seuil de confiance YOLO26 (plus haut = moins de faux positifs)

--conf-extra = Seuil de confiance YOLOE (les scores en vocabulaire ouvert sont plus bas : "à ajuster en regardant la vidéo annotée)

--min-area = Surface minimale d'une boîte, en fraction de l'image (ex : 0.001 = 0,1 %%)

--imgsz = Taille d'analyse (ex : 960 ou 1280), default=640


## Les 80 classes COCO (id : nom)

- Personne et transport : 0 person, 1 bicycle, 2 car, 3 motorcycle, 4 airplane, 5 bus, 6 train, 7 truck, 8 boat
- Mobilier urbain : 9 traffic light, 10 fire hydrant, 11 stop sign, 12 parking meter, 13 bench
- Animaux : 14 bird, 15 cat, 16 dog, 17 horse, 18 sheep, 19 cow, 20 elephant, 21 bear, 22 zebra, 23 giraffe
    
- Accessoires : 24 backpack, 25 umbrella, 26 handbag, 27 tie, 28 suitcase
- Sport : 29 frisbee, 30 skis, 31 snowboard, 32 sports ball, 33 kite, 34 baseball bat, 35 baseball glove, 36 skateboard, 37 surfboard, 38 tennis racket
- Cuisine et table : 39 bottle, 40 wine glass, 41 cup, 42 fork, 43 knife, 44 spoon, 45 bowl
- Nourriture : 46 banana, 47 apple, 48 sandwich, 49 orange, 50 broccoli, 51 carrot, 52 hot dog, 53 pizza, 54 donut, 55 cake
- Maison : 56 chair, 57 couch, 58 potted plant, 59 bed, 60 dining table, 61 toilet
- Électronique : 62 tv, 63 laptop, 64 mouse, 65 remote, 66 keyboard, 67 cell phone
- Électroménager : 68 microwave, 69 oven, 70 toaster, 71 sink, 72 refrigerator
- Divers : 73 book, 74 clock, 75 vase, 76 scissors, 77 teddy bear, 78 hair drier, 79 toothbrush


# Paramètrespour make_video :
--dataset = nom du dataset créé par extract_and_label.py, (par défaut="dataset_yoloe")

--video = vidéo d'origine (pour lire sa cadence)

--fps = cadence de la vidéo de sortie

--out = nom de la vidéo de sortie, (par défaut="video_yoloe_annotee.mp4")


# Exemple de commande pour modifier le script si d'autres paramètres sont souhaités :

    python object_label.py --dataset video2 --classes 6 21 --extra "table" --model yolo26m.pt --conf 0.7 --min-area 0.005 --imgsz 960 --frames 1000 --out dataset_yoloe_precis
    python make_video.py --dataset dataset_yoloe_precis --out video_yoloe_precis.mp4

Autre exemple

    python extract_format.py --video 03676_9_SOS_0123_20170109ok.avi --out video2
    python object_label.py --dataset video2
    python object_label.py --dataset video2 --out video2_conf07 --conf 0.7
    python make_video.py --dataset video2_conf07 --out video2_conf07.mp4

# Outputs :
Dataset avec 2 dossiers (images et labels) qui contiennent toutes les frames:
- Dans images : nom_de_l_image.jpg
- Dans labels : nom_de_l_image.txt : Contient les labels des objets détectés par frame, 1ère colonne=la classe de l'objet, les 4 autres colonnes=position en pixels des coins de la box autour de l'objet

un fichier classes.txt qui donne le nom de la classe correpondant à son id (exemple: 0 person, 1 bicycle, 2 car, ...)