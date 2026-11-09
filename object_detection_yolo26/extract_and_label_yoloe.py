"""
Détection en deux temps sur les frames d'une vidéo .avi :

  1. YOLO26 (COCO, par défaut yolo26m.pt) : humains, véhicules, animaux
  2. YOLOE-26 (vocabulaire ouvert, par défaut yoloe-26m-seg.pt) : objets décrits par du texte
     (poteaux, pylônes, panneaux, signaux ferroviaires...)

Les deux résultats sont fusionnés dans un seul fichier label par frame (format YOLO) :
    class x_center y_center width height   (valeurs normalisées 0-1)

Identifiants de classes :
  - YOLO26 : identifiants COCO (person = 0, car = 2, ...)
  - YOLOE  : à partir de 100 (100 = 1er objet de --extra, 101 = 2e, ...)
Le fichier classes.txt du dossier de sortie donne la correspondance id -> nom.

Utilisation (depuis le dossier Projectv2) :
    pip install -U ultralytics opencv-python
    python extract_and_label_yoloe.py
    python extract_and_label_yoloe.py --extra "utility pole" "traffic sign" "railway signal" --out dataset_yoloe

Les sorties vont dans datasets/<out> ; make_video.py les relit sans changement :
    python make_video.py --dataset dataset_yoloe --out video_yoloe.mp4

Remarque : la 1re exécution télécharge les poids YOLOE et l'encodeur de texte (connexion internet requise).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

YOLOE_ID_START = 100  # les classes YOLOE commencent à 100 pour ne jamais entrer en conflit avec COCO

# Classes COCO gardées par défaut : humains, véhicules, animaux
DEFAULT_COCO = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "zebra", "elephant",
                "giraffe", "cat", "dog", "horse", "sheep", "cow", "chair"]

# Objets décrits par du texte pour YOLOE (en anglais : l'encodeur de texte est entraîné en anglais)
DEFAULT_EXTRA = ["utility pole", "electricity pylon", "traffic sign", "garbage can", "boxes", "traffic light",
                 "railway signal", "level crossing barrier", "scaffolding"]


def resolve_coco(names_arg, model):
    """Convertit des noms (ou numéros) COCO en identifiants."""
    name_to_id = {v: k for k, v in model.names.items()}
    ids = []
    for c in names_arg:
        c = c.lower().replace("_", " ")
        if c.isdigit() and int(c) in model.names:
            ids.append(int(c))
        elif c in name_to_id:
            ids.append(name_to_id[c])
        else:
            raise ValueError(f"Classe COCO inconnue : '{c}'. Disponibles : {list(name_to_id)}")
    return sorted(set(ids))


def boxes_to_lines(boxes, id_map, min_area):
    """Transforme des boîtes ultralytics en lignes de label YOLO."""
    lines = []
    if boxes is None or len(boxes) == 0:
        return lines
    for c, (x, y, w, h) in zip(boxes.cls.cpu().numpy().astype(int), boxes.xywhn.cpu().numpy()):
        if w * h < min_area:  # boîte trop petite : on l'ignore
            continue
        lines.append(f"{id_map[int(c)]} {x} {y} {w} {h}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None,
                        help="Chemin du .avi (par défaut : le premier .avi du dossier video)")
    parser.add_argument("--frames", type=int, default=180, help="Nombre de frames à extraire")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_COCO,
                        help="Classes COCO pour YOLO26 (noms anglais ou numéros)")
    parser.add_argument("--extra", nargs="+", default=DEFAULT_EXTRA,
                        help='Objets pour YOLOE, en anglais et entre guillemets s\'ils ont plusieurs mots '
                             '(ex : "utility pole" "traffic sign")')
    parser.add_argument("--model", type=str, default="yolo26m.pt", help="Poids YOLO26 (COCO)")
    parser.add_argument("--model-extra", type=str, default="yoloe-26m-seg.pt", help="Poids YOLOE-26")
    parser.add_argument("--conf", type=float, default=0.6,
                        help="Seuil de confiance YOLO26 (plus haut = moins de faux positifs)")
    parser.add_argument("--conf-extra", type=float, default=0.4,
                        help="Seuil de confiance YOLOE (les scores en vocabulaire ouvert sont plus bas : "
                             "à ajuster en regardant la vidéo annotée)")
    parser.add_argument("--min-area", type=float, default=0.001,
                        help="Surface minimale d'une boîte, en fraction de l'image (ex : 0.001 = 0,1 %%)")
    parser.add_argument("--imgsz", type=int, default=640, help="Taille d'analyse (ex : 960 ou 1280)")
    parser.add_argument("--out", type=str, default="dataset_yoloe",
                        help="Nom du dossier de sortie dans datasets/")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent

    # --- Vidéo d'entrée ---
    if args.video:
        video_path = Path(args.video)
        if not video_path.is_absolute():
            video_path = base / video_path
    else:
        avis = sorted((base / "video").glob("*.avi"))
        if not avis:
            raise FileNotFoundError(f"Aucun fichier .avi trouvé dans {base / 'video'}")
        video_path = avis[0]
    print(f"Vidéo : {video_path}")

    # --- Dossiers de sortie ---
    out_dir = base / "datasets" / args.out
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # --- Chargement des deux modèles ---
    model_coco = YOLO(args.model)
    coco_ids = resolve_coco(args.classes, model_coco)
    coco_map = {i: i for i in coco_ids}  # l'identifiant de sortie = l'identifiant COCO

    extra_names = [e.lower().replace("_", " ") for e in args.extra]
    model_open = YOLOE(args.model_extra)
    # on donne à YOLOE la liste des objets à chercher (texte -> embeddings)
    model_open.set_classes(extra_names, model_open.get_text_pe(extra_names))
    open_map = {i: YOLOE_ID_START + i for i in range(len(extra_names))}  # indice local -> 100, 101, ...

    # --- classes.txt (id -> nom), utilisé par make_video.py ---
    entries = [f"{i} {model_coco.names[i]}" for i in coco_ids]
    entries += [f"{YOLOE_ID_START + i} {n}" for i, n in enumerate(extra_names)]
    (out_dir / "classes.txt").write_text("\n".join(entries) + "\n")
    print("Classes YOLO26 : " + ", ".join(f"{i}={model_coco.names[i]}" for i in coco_ids))
    print("Classes YOLOE  : " + ", ".join(f"{YOLOE_ID_START + i}={n}" for i, n in enumerate(extra_names)))

    # --- Ouverture de la vidéo ---
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Frames dans la vidéo : {total}")

    n = min(args.frames, total)
    indices = np.unique(np.linspace(0, total - 1, n).round().astype(int))
    wanted = {int(idx): k for k, idx in enumerate(indices)}
    last_wanted = int(indices[-1])

    n_coco = n_open = saved = 0
    idx = 0
    while idx <= last_wanted:
        ok, frame = cap.read()  # lecture séquentielle
        if not ok:
            print(f"  [!] fin de vidéo anticipée à la frame {idx}")
            break

        if idx in wanted:
            name = f"frame_{wanted[idx]:04d}"
            cv2.imwrite(str(img_dir / f"{name}.jpg"), frame)

            # 1) YOLO26 : humains, véhicules, animaux
            r1 = model_coco.predict(frame, conf=args.conf, classes=coco_ids,
                                    imgsz=args.imgsz, verbose=False)
            lines_coco = boxes_to_lines(r1[0].boxes, coco_map, args.min_area)

            # 2) YOLOE-26 : objets décrits par du texte
            r2 = model_open.predict(frame, conf=args.conf_extra, imgsz=args.imgsz, verbose=False)
            lines_open = boxes_to_lines(r2[0].boxes, open_map, args.min_area)

            lines = lines_coco + lines_open
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_coco += len(lines_coco)
            n_open += len(lines_open)
            saved += 1

            if len(wanted) <= 300 or saved % 100 == 0:
                print(f"  {name} (frame vidéo {idx}) : {len(lines_coco)} (YOLO26) + {len(lines_open)} (YOLOE)")

        idx += 1

    cap.release()
    print(f"\nTerminé : {saved} frames, {n_coco} objets YOLO26 + {n_open} objets YOLOE.")
    print(f"Images : {img_dir}")
    print(f"Labels : {lbl_dir}")


if __name__ == "__main__":
    main()
