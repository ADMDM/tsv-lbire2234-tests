"""
Recrée une vidéo à partir des frames d'un dataset (datasets/<nom>/images) en dessinant
les boîtes lues dans datasets/<nom>/labels (créés par extract_format.py puis object_label.py).
Si le dataset ne contient que des labels (fichier source.txt), les images sont lues dans le dataset source.

Utilisation (depuis Projectv2) :
    python make_video.py                 # durée réelle (≈ 1 image par seconde ici)
    python make_video.py --fps 6         # défilement plus rapide (accéléré)
"""

import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset")
    parser.add_argument("--video", type=str, default=None, help="vidéo d'origine (pour lire sa cadence)")
    parser.add_argument("--fps", type=float, default=None, help="cadence de la vidéo de sortie")
    parser.add_argument("--out", type=str, default="video_annotee.mp4")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    dataset_dir = base / "datasets" / args.dataset   # dataset créé par object_label.py
    out_dir = base / "video_annotees"                # toutes les vidéos de sortie vont ici
    out_dir.mkdir(exist_ok=True)
    lbl_dir = dataset_dir / "labels"
    img_dir = dataset_dir / "images"
    if (dataset_dir / "source.txt").exists():        # dataset de labels seuls : images dans le dataset source
        img_dir = base / "datasets" / (dataset_dir / "source.txt").read_text().strip() / "images"
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        raise FileNotFoundError(f"Aucune image dans {img_dir}")

    # --- Choix de la cadence de sortie ---
    fps_out = args.fps
    if fps_out is None:
        video_path = Path(args.video) if args.video else next(iter(sorted((base / "video").glob("*.avi"))), None)
        if video_path is not None:
            cap = cv2.VideoCapture(str(video_path))
            fps_orig = cap.get(cv2.CAP_PROP_FPS)
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            duree = total / fps_orig                  # durée réelle de la vidéo (s)
            fps_out = len(images) / duree             # pour que la durée soit conservée
            print(f"Vidéo d'origine : {total:.0f} frames à {fps_orig:.2f} fps = {duree:.1f} s")
        else:
            fps_out = 1.0
    print(f"Vidéo de sortie : {len(images)} images à {fps_out:.2f} fps = {len(images) / fps_out:.1f} s")

    # noms des classes (écrits par object_label.py)
    names = {}
    classes_file = dataset_dir / "classes.txt"
    if classes_file.exists():
        for line in classes_file.read_text().splitlines():
            i, nm = line.split(maxsplit=1)
            names[int(i)] = nm
    palette = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255),
               (255, 255, 0), (128, 0, 255), (0, 0, 255)]

    h, w = cv2.imread(str(images[0])).shape[:2]
    writer = cv2.VideoWriter(str(out_dir / args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

    for img_path in images:
        frame = cv2.imread(str(img_path))
        lbl = lbl_dir / f"{img_path.stem}.txt"
        n = 0
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, bw, bh = map(float, parts)
                cls = int(cls)
                color = palette[cls % len(palette)]
                x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, names.get(cls, str(cls)), (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                n += 1
        cv2.putText(frame, f"{img_path.stem} | {n} objet(s)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        writer.write(frame)

    writer.release()
    print(f"Vidéo créée : {out_dir / args.out}")


if __name__ == "__main__":
    main()
