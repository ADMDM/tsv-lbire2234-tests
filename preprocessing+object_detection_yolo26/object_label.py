"""
DÉTECTION D'OBJETS + LABELS : lit les frames d'un dataset (créé par extract_format.py) et écrit,
pour chaque frame, un fichier label au format YOLO.

Détection en deux temps :
  1. YOLO26 (COCO, par défaut yolo26m.pt)  : humains, véhicules, animaux, feux...
  2. YOLOE-26 (vocabulaire ouvert, par défaut yoloe-26m-seg.pt) : objets décrits par du texte
     (poteaux, pylônes, panneaux, signaux ferroviaires...)

Format d'une ligne de label :  class x_center y_center width height  (valeurs normalisées 0-1)
Identifiants de classes :
  - YOLO26 : identifiants COCO (person = 0, car = 2, ...)
  - YOLOE  : à partir de 100 (100 = 1er objet de --extra, 101 = 2e, ...)

Entrée  : datasets/<dataset>/images/
Sortie  : datasets/<out>/labels/        labels YOLO (5 colonnes)
          datasets/<out>/labels_conf/   mêmes boîtes + score de confiance en 6e colonne (pour evaluate.py)
          datasets/<out>/classes.txt    correspondance id -> nom
          datasets/<out>/detection_params.json   réglages utilisés (reproductibilité)
Par défaut <out> = <dataset> : les labels sont écrits à côté des images.
Avec un autre --out, seuls les labels sont écrits dans datasets/<out>/ et un fichier source.txt
indique d'où viennent les images (pas de copie) : pratique pour comparer plusieurs réglages
ou modèles sur les mêmes frames.

Utilisation (depuis Projectv2) :
    pip install -U ultralytics opencv-python
    python object_label.py --dataset video2
    python object_label.py --dataset video2 --out video2_conf07 --conf 0.7 --conf-extra 0.5
    python object_label.py --dataset video2 --out video2_l_1280 --model yolo26l.pt --imgsz 1280
    python object_label.py --dataset video2 --out video2_coco_seul --no-extra
    python object_label.py --dataset video2 --extra "utility pole" "traffic sign"

Ensuite :
    python make_video.py --dataset video2 --out video2.mp4
    python evaluate.py --gt references/labels --preds video2 video2_conf07

Remarque : la 1re exécution télécharge les poids YOLOE et l'encodeur de texte (connexion internet requise).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

YOLOE_ID_START = 100  # les classes YOLOE commencent à 100 pour ne jamais entrer en conflit avec COCO

# Classes COCO gardées par défaut
DEFAULT_COCO = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck", "chair",
                "bird", "cat", "dog", "horse", "sheep", "cow", "traffic light"]

# Objets décrits par du texte pour YOLOE (en anglais : l'encodeur de texte est entraîné en anglais)
DEFAULT_EXTRA = ["utility pole", "electricity pylon tower", "pylon", "traffic sign", "railway signal",
                 "level crossing barrier", "awning", "umbrella", "wooden box"]

IMG_EXT = {".jpg", ".jpeg", ".png"}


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
    """Transforme des boîtes ultralytics en lignes de label YOLO (sans et avec confiance)."""
    lines, lines_conf = [], []
    if boxes is None or len(boxes) == 0:
        return lines, lines_conf
    for c, cf, (x, y, w, h) in zip(boxes.cls.cpu().numpy().astype(int),
                                   boxes.conf.cpu().numpy(), boxes.xywhn.cpu().numpy()):
        if w * h < min_area:  # boîte trop petite : on l'ignore
            continue
        lines.append(f"{id_map[int(c)]} {x} {y} {w} {h}")
        lines_conf.append(f"{id_map[int(c)]} {x} {y} {w} {h} {cf:.4f}")
    return lines, lines_conf


def read_image(path):
    """Lecture robuste aux chemins avec accents (Windows)."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description="Détection d'objets (YOLO26 + YOLOE-26) et écriture des labels.")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Nom du dossier dans datasets/ contenant images/ (créé par extract_format.py)")
    parser.add_argument("--out", type=str, default=None,
                        help="Dossier de sortie dans datasets/ (par défaut : le même que --dataset)")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_COCO,
                        help="Classes COCO pour YOLO26 (noms anglais ou numéros)")
    parser.add_argument("--extra", nargs="+", default=DEFAULT_EXTRA,
                        help='Objets pour YOLOE, en anglais et entre guillemets s\'ils ont plusieurs mots '
                             '(ex : "utility pole" "traffic sign")')
    parser.add_argument("--no-extra", action="store_true", help="Désactive YOLOE : YOLO26 (COCO) seulement")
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
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    datasets_dir = base / "datasets"

    # --- Dataset d'entrée ---
    available = sorted(p.name for p in datasets_dir.iterdir() if p.is_dir()) if datasets_dir.exists() else []
    name = args.dataset
    if name is None:
        with_images = [n for n in available if (datasets_dir / n / "images").exists()
                       or (datasets_dir / n / "source.txt").exists()]
        if len(with_images) == 1:
            name = with_images[0]
            print(f"--dataset non précisé : utilisation de '{name}' (seul dataset trouvé)")
        else:
            raise SystemExit("Précise --dataset (dossier créé par extract_format.py). Disponibles : "
                             + (", ".join(available) or "aucun, lance d'abord extract_format.py"))
    in_dir = datasets_dir / name
    if not in_dir.exists():
        raise SystemExit(f"Dataset introuvable : {in_dir}. Disponibles : {', '.join(available) or 'aucun'}")

    # les images peuvent être dans un autre dossier (si ce dataset ne contient que des labels)
    frames_name = name
    if (in_dir / "source.txt").exists():
        frames_name = (in_dir / "source.txt").read_text().strip()
    frames_dir = datasets_dir / frames_name
    img_dir = frames_dir / "images"
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"Aucune image dans {img_dir}. Lance d'abord extract_format.py.")
    print(f"Images : {img_dir} ({len(images)} frames)")

    # --- Dossier de sortie ---
    out_name = args.out or name
    out_dir = datasets_dir / out_name
    lbl_dir = out_dir / "labels"
    lbl_conf_dir = out_dir / "labels_conf"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    lbl_conf_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() != frames_dir.resolve():
        (out_dir / "source.txt").write_text(frames_name + "\n")  # make_video.py y retrouve les images
    old = list(lbl_dir.glob("frame_*.txt")) + list(lbl_conf_dir.glob("frame_*.txt"))
    if old:
        for p in old:
            p.unlink()
        print(f"  Labels précédents de {out_dir.name} remplacés ({len(old)} fichiers)")

    # --- Chargement des modèles ---
    model_coco = YOLO(args.model)
    coco_ids = resolve_coco(args.classes, model_coco)
    coco_map = {i: i for i in coco_ids}  # l'identifiant de sortie = l'identifiant COCO

    use_extra = not args.no_extra
    extra_names = [e.lower().replace("_", " ") for e in args.extra] if use_extra else []
    model_open = None
    open_map = {}
    if use_extra:
        model_open = YOLOE(args.model_extra)
        # on donne à YOLOE la liste des objets à chercher (texte -> embeddings)
        model_open.set_classes(extra_names, model_open.get_text_pe(extra_names))
        open_map = {i: YOLOE_ID_START + i for i in range(len(extra_names))}  # indice local -> 100, 101, ...

    # --- classes.txt (id -> nom), utilisé par make_video.py et evaluate.py ---
    entries = [f"{i} {model_coco.names[i]}" for i in coco_ids]
    entries += [f"{YOLOE_ID_START + i} {n}" for i, n in enumerate(extra_names)]
    (out_dir / "classes.txt").write_text("\n".join(entries) + "\n")
    print("Classes YOLO26 : " + ", ".join(f"{i}={model_coco.names[i]}" for i in coco_ids))
    if use_extra:
        print("Classes YOLOE  : " + ", ".join(f"{YOLOE_ID_START + i}={n}" for i, n in enumerate(extra_names)))
    else:
        print("YOLOE désactivé (--no-extra)")

    (out_dir / "detection_params.json").write_text(json.dumps({
        "dataset_images": frames_name,
        "nb_images": len(images),
        "model": args.model,
        "model_extra": args.model_extra if use_extra else None,
        "classes_coco": [model_coco.names[i] for i in coco_ids],
        "extra": extra_names,
        "conf": args.conf,
        "conf_extra": args.conf_extra if use_extra else None,
        "min_area": args.min_area,
        "imgsz": args.imgsz,
    }, indent=2, ensure_ascii=False))

    # --- Détection frame par frame ---
    n_coco = n_open = 0
    for k, img_path in enumerate(images, 1):
        frame = read_image(img_path)
        if frame is None:
            print(f"  [!] {img_path.name} illisible, ignorée")
            continue
        stem = img_path.stem

        # 1) YOLO26 : humains, véhicules, animaux
        r1 = model_coco.predict(frame, conf=args.conf, classes=coco_ids, imgsz=args.imgsz, verbose=False)
        lines_coco, conf_coco = boxes_to_lines(r1[0].boxes, coco_map, args.min_area)

        # 2) YOLOE-26 : objets décrits par du texte
        lines_open, conf_open = [], []
        if use_extra:
            r2 = model_open.predict(frame, conf=args.conf_extra, imgsz=args.imgsz, verbose=False)
            lines_open, conf_open = boxes_to_lines(r2[0].boxes, open_map, args.min_area)

        lines = lines_coco + lines_open
        lines_conf = conf_coco + conf_open
        # un fichier label par frame (vide si rien n'est détecté, convention YOLO)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        (lbl_conf_dir / f"{stem}.txt").write_text("\n".join(lines_conf) + ("\n" if lines_conf else ""))
        n_coco += len(lines_coco)
        n_open += len(lines_open)

        if len(images) <= 300 or k % 100 == 0:
            print(f"  {stem} ({k}/{len(images)}) : {len(lines_coco)} (YOLO26) + {len(lines_open)} (YOLOE)")

    print(f"\nTerminé : {len(images)} frames, {n_coco} objets YOLO26 + {n_open} objets YOLOE.")
    print(f"Labels : {lbl_dir}")
    print(f"Vidéo annotée : python make_video.py --dataset {out_name} --out {out_name}.mp4")


if __name__ == "__main__":
    main()
