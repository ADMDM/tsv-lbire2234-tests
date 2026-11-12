# Requis pour que tout fonctionne

    - la vidéo que l'on veut annotée (.avi) est dans le dossier video
    - les fichiers extracts_and_label_yoloe.py et make_video.py sont à la racine (dans le dossier général object_detection_yolo26)
    - les dossiers datasets et video_annotees sont présents ou apparraissent la première fois que l'on fait tourner le code

C:.
│   extract_and_label_yoloe.py
│   Instructions.txt
│   make_video.py
│   
├───datasets
├───video
│       03383_Vides of track 1_MOV_0071_20170102ok.AVI
│       
└───video_annotees


# Paramètres modifiables de extract_and_label_yoloe dans le terminal :

    --video = Chemin du .avi, (par défaut : le premier .avi du dossier video)"
    --frames = Nombre de frames à extraire, (par défaut : 180)
    --classes = Classes COCO pour YOLO26 (noms anglais ou numéros), (par défaut = tous les humains, véhicules, animaux)
    --extra = Objets pour YOLOE, en anglais et entre guillemets s\'ils ont plusieurs mots (ex : "utility pole" "traffic sign")', 
                (par défaut="utility pole", "electricity pylon", "traffic sign", "garbage can", "boxes", "traffic light", "railway signal", "level crossing barrier", "scaffolding")
    --model = modèle pré-entrainé utilisé, (par défaut="yolo26m.pt")
    --model-extra = modèle d'objets décrits par du texte, (par défaut="yoloe-26m-seg.pt")
    --conf" = Seuil de confiance YOLO26 (plus haut = moins de faux positifs), (par défaut = 0.6)
    --conf-extra = Seuil de confiance YOLOE, normalement les scores en vocabulaire ouvert sont plus bas, à ajuster en regardant la vidéo, (par défaut = 0.4)
    --min-area = Surface minimale d'une boîte en fraction de l'image (ex : 0.001 = 0,1 %%), (par défaut = 0.001)
    --imgsz = Taille/résolution d'analyse (ex : 960 ou 1280), (par défaut = 640)
    --out = Nom du dossier de sortie dans le dossier datasets, (par défaut ="dataset_yoloe")


# Les 80 classes COCO (id : nom)

    Personne et transport : 0 person, 1 bicycle, 2 car, 3 motorcycle, 4 airplane, 5 bus, 6 train, 7 truck, 8 boat
    Mobilier urbain : 9 traffic light, 10 fire hydrant, 11 stop sign, 12 parking meter, 13 bench
    Animaux : 14 bird, 15 cat, 16 dog, 17 horse, 18 sheep, 19 cow, 20 elephant, 21 bear, 22 zebra, 23 giraffe
    
    Accessoires : 24 backpack, 25 umbrella, 26 handbag, 27 tie, 28 suitcase
    Sport : 29 frisbee, 30 skis, 31 snowboard, 32 sports ball, 33 kite, 34 baseball bat, 35 baseball glove, 36 skateboard, 37 surfboard, 38 tennis racket
    Cuisine et table : 39 bottle, 40 wine glass, 41 cup, 42 fork, 43 knife, 44 spoon, 45 bowl
    Nourriture : 46 banana, 47 apple, 48 sandwich, 49 orange, 50 broccoli, 51 carrot, 52 hot dog, 53 pizza, 54 donut, 55 cake
    Maison : 56 chair, 57 couch, 58 potted plant, 59 bed, 60 dining table, 61 toilet
    Électronique : 62 tv, 63 laptop, 64 mouse, 65 remote, 66 keyboard, 67 cell phone
    Électroménager : 68 microwave, 69 oven, 70 toaster, 71 sink, 72 refrigerator
    Divers : 73 book, 74 clock, 75 vase, 76 scissors, 77 teddy bear, 78 hair drier, 79 toothbrush


# Paramètres de make_video :
    --dataset = nom du dataset créé par extract_and_label.py, (par défaut="dataset_yoloe")
    --video = vidéo d'origine (pour lire sa cadence)
    --fps = cadence de la vidéo de sortie
    --out = nom de la vidéo de sortie, (par défaut="video_yoloe_annotee.mp4")


# Exemple de commande pour modifier les paramètres des scripts :

    python extract_and_label.py --classes 6 21 --extra "table" --model yolo26m.pt --conf 0.7 --min-area 0.005 --imgsz 960 --frames 1000 --out dataset_yoloe_precis
    python make_video.py --dataset dataset_yoloe_precis --out video_yoloe_precis.mp4


# Outputs :
Dataset avec 2 dossiers (images et labels) qui contiennent toutes les frames:
    Dans images : nom_de_l_image.jpg
    Dans labels : nom_de_l_image.txt
        Contient les labels des objets détectés par frame, 1ère colonne=la classe de l'objet, les 4 autres colonnes=position en pixels des coins de la box autour de l'objet
un fichier classes.txt qui donne le nom de la classe correpondant à son id (exemple: 0 person, 1 bicycle, 2 car, ...)
