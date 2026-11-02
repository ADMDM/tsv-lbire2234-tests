"""
Découpe une vidéo .avi en N frames (180 par défaut) et génère, pour chaque frame,
un fichier label au format YOLO ne contenant que les humains (classe 0).

Format d'une ligne : class x_center y_center width height  (valeurs normalisées 0-1)

La vidéo est lue séquentiellement (frame après frame), ce qui est plus rapide et
plus fiable sur un .avi que de sauter à des positions précises.

Utilisation (depuis le dossier Projectv2) :
    pip install ultralytics opencv-python
    python extract_and_label.py
    python extract_and_label.py --frames 5400 --out dataset_full
    python extract_and_label.py --video video\\ma_video.avi --frames 180 --conf 0.25
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Alias français -> nom de classe COCO (les modèles pré-entraînés connaissent les 80 classes COCO)
ALIAS_FR = {
    "humain": "person", "humains": "person", "personne": "person",
    "velo": "bicycle", "vélo": "bicycle",
    "voiture": "car", "moto": "motorcycle", "mobylette": "motorcycle", "mobilette": "motorcycle",
    "bus": "bus", "camion": "truck", "train": "train",
    "oiseau": "bird", "chat": "cat", "chien": "dog", "cheval": "horse",
    "mouton": "sheep", "chevre": "sheep", "chèvre": "sheep",  # pas de classe "chèvre" en COCO
    "vache": "cow", "elephant": "elephant", "éléphant": "elephant",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None,
                        help="Chemin du .avi (par défaut : le premier .avi du dossier video)")
    parser.add_argument("--frames", type=int, default=180, help="Nombre de frames à extraire")
    parser.add_argument("--conf", type=float, default=0.25, help="Seuil de confiance")
    parser.add_argument("--classes", nargs="+", default=["person"],
                        help="Classes à détecter, noms COCO ou français "
                             "(ex : person car motorcycle truck cat cow) ou 'all' pour les 80 classes")
    parser.add_argument("--model", type=str, default="yolo26n.pt",
                        help="Poids pré-entraînés (yolo26n/s/m/l/x.pt) - plus gros = plus précis")
    parser.add_argument("--out", type=str, default="dataset",
                        help="Dossier de sortie (contiendra images/ et labels/)")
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
    out_dir = base / args.out
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # --- Ouverture de la vidéo ---
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Frames dans la vidéo : {total}")

    n = min(args.frames, total)
    # indices (dans la vidéo) répartis uniformément ; dict : indice vidéo -> numéro de sortie
    indices = np.unique(np.linspace(0, total - 1, n).round().astype(int))
    wanted = {int(idx): k for k, idx in enumerate(indices)}
    last_wanted = int(indices[-1])

    model = YOLO(args.model)

    # --- Résolution des classes demandées (noms -> identifiants COCO) ---
    name_to_id = {v: k for k, v in model.names.items()}
    if [c.lower() for c in args.classes] == ["all"]:
        class_ids = sorted(model.names)
    else:
        class_ids = []
        for c in args.classes:
            c = ALIAS_FR.get(c.lower(), c.lower())
            if c.isdigit() and int(c) in model.names:
                class_ids.append(int(c))
            elif c in name_to_id:
                class_ids.append(name_to_id[c])
            else:
                raise ValueError(f"Classe inconnue : '{c}'. Classes disponibles : {list(name_to_id)}")
        class_ids = sorted(set(class_ids))
    print("Classes détectées : " + ", ".join(f"{i}={model.names[i]}" for i in class_ids))
    # fichier de correspondance id -> nom (utilisé par make_video.py)
    (out_dir / "classes.txt").write_text("\n".join(f"{i} {model.names[i]}" for i in class_ids) + "\n")

    total_persons = 0
    saved = 0
    idx = 0
    while idx <= last_wanted:
        ok, frame = cap.read()  # lecture séquentielle : on lit TOUTES les frames
        if not ok:
            print(f"  [!] fin de vidéo anticipée à la frame {idx}")
            break

        if idx in wanted:
            name = f"frame_{wanted[idx]:04d}"
            cv2.imwrite(str(img_dir / f"{name}.jpg"), frame)

            # détection : on ne garde que la classe "person"
            results = model.predict(frame, conf=args.conf, classes=class_ids, verbose=False)
            boxes = results[0].boxes

            lines = []
            if boxes is not None and len(boxes) > 0:
                # xywhn = x_center, y_center, w, h normalisés ; cls = identifiant COCO (person = 0)
                for c, (x, y, w, h) in zip(boxes.cls.cpu().numpy().astype(int),
                                           boxes.xywhn.cpu().numpy()):
                    lines.append(f"{c} {x} {y} {w} {h}")

            # un fichier label par frame (vide si personne n'est détecté, convention YOLO)
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            total_persons += len(lines)
            saved += 1

            # affichage : toutes les frames si peu nombreuses, sinon toutes les 100
            if len(wanted) <= 300 or saved % 100 == 0:
                print(f"  {name} (frame vidéo {idx}) : {len(lines)} objet(s)")

        idx += 1

    cap.release()
    print(f"\nTerminé : {saved} frames, {total_persons} objets détectés au total.")
    print(f"Images : {img_dir}")
    print(f"Labels : {lbl_dir}")


if __name__ == "__main__":
    main()
