"""
PRÉ-TRAITEMENT : découpe une vidéo en frames (images), sans aucune détection.

Ce script ne fait QUE préparer les images ; la détection d'objets est faite ensuite par
object_label.py, qui lit le dossier produit ici.

Par défaut :
  - 1 frame sur 6 est gardée (une vidéo de 6000 frames donne 1000 images) ;
  - les images gardent le format (résolution) d'origine de la vidéo, c'est-à-dire le plus élevé
    disponible. Une résolution plus faible peut être demandée avec --size (jamais d'agrandissement).

Résultat dans Projectv2/datasets/<out>/ :
    images/frame_0000.jpg ...     les frames
    frames_info.csv               pour chaque frame : numéro dans la vidéo d'origine et instant (s)
    extraction.json               vidéo source, pas, résolutions, format d'image

Utilisation (depuis Projectv2) :
    pip install opencv-python
    python extract_format.py                                   # 1er .avi du dossier video, 1 frame sur 6
    python extract_format.py --video 03676_9_SOS_0123_20170109ok.avi --out video2
    python extract_format.py --step 3                          # 1 frame sur 3
    python extract_format.py --frames 180                      # exactement ~180 frames réparties
    python extract_format.py --size vga                        # réduit à 640x480 maximum
    python extract_format.py --size 1280x720 --ext png         # réduit à 1280x720 max, images PNG

Formats nommés pour --size (taille maximale, le rapport largeur/hauteur est conservé) :
    qvga 320x240 | vga 640x480 | svga 800x600 | xga 1024x768 | hd 1280x720 |
    fhd 1920x1080 | qhd 2560x1440 | 4k 3840x2160 | ou LARGEURxHAUTEUR | original (défaut)

Les labels YOLO sont normalisés (0 à 1) : ils restent valables quelle que soit la résolution des images.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv"}

# nom -> (largeur max, hauteur max)
PRESETS = {
    "qvga": (320, 240), "vga": (640, 480), "svga": (800, 600), "xga": (1024, 768),
    "hd": (1280, 720), "720p": (1280, 720), "fhd": (1920, 1080), "1080p": (1920, 1080),
    "qhd": (2560, 1440), "1440p": (2560, 1440), "4k": (3840, 2160), "uhd": (3840, 2160),
}
# niveaux utilisés pour décrire la résolution native, du plus petit au plus grand
LEVELS = [("QVGA", (320, 240)), ("VGA", (640, 480)), ("SVGA", (800, 600)), ("XGA", (1024, 768)),
          ("HD", (1280, 720)), ("FHD", (1920, 1080)), ("QHD", (2560, 1440)), ("4K", (3840, 2160))]


def parse_size(text):
    """'original' -> None ; nom de format ou 'LxH' -> (largeur max, hauteur max)."""
    t = (text or "original").strip().lower()
    if t in ("original", "max", "native", "auto"):
        return None
    if t in PRESETS:
        return PRESETS[t]
    m = re.fullmatch(r"(\d+)\s*[x*×]\s*(\d+)", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise ValueError(f"Format inconnu : '{text}'. Utilise original, {', '.join(PRESETS)} ou LARGEURxHAUTEUR.")


def target_size(w, h, box):
    """Taille de sortie : tient dans 'box', rapport conservé, jamais d'agrandissement."""
    if box is None:
        return w, h
    scale = min(box[0] / w, box[1] / h, 1.0)
    if scale >= 1.0:
        return w, h
    return max(2, round(w * scale)), max(2, round(h * scale))


def native_level(w, h):
    name = "< QVGA"
    for lvl, (bw, bh) in LEVELS:
        if w >= bw and h >= bh:
            name = lvl
    return name


def find_video(arg, base):
    """Retrouve la vidéo : chemin absolu, relatif à Projectv2, ou nom de fichier dans Projectv2/video."""
    video_dir = base / "video"
    if arg:
        p = Path(arg)
        candidates = [p] if p.is_absolute() else [base / p, video_dir / p]
        for c in candidates:
            if c.is_file():
                return c, []
        raise FileNotFoundError(
            "Vidéo introuvable : " + " ou ".join(str(c) for c in candidates)
            + f"\nVidéos présentes dans {video_dir} : "
            + (", ".join(sorted(f.name for f in video_dir.glob('*') if f.suffix.lower() in VIDEO_EXT)) or "aucune"))
    vids = sorted(f for f in video_dir.glob("*") if f.suffix.lower() in VIDEO_EXT) if video_dir.exists() else []
    if not vids:
        raise FileNotFoundError(f"Aucune vidéo trouvée dans {video_dir} (extensions : {sorted(VIDEO_EXT)})")
    return vids[0], vids[1:]


def main():
    parser = argparse.ArgumentParser(description="Découpe une vidéo en frames (pré-traitement).")
    parser.add_argument("--video", type=str, default=None,
                        help="Vidéo : nom de fichier (cherché dans video/) ou chemin. Par défaut : la 1re du dossier video")
    parser.add_argument("--out", type=str, default=None,
                        help="Nom du dossier créé dans datasets/ (par défaut : nom de la vidéo)")
    parser.add_argument("--step", type=int, default=6,
                        help="Garde 1 frame sur STEP (6 = on divise le nombre de frames par 6)")
    parser.add_argument("--frames", type=int, default=None,
                        help="Alternative à --step : nombre total de frames voulu, réparties sur toute la vidéo")
    parser.add_argument("--size", type=str, default="original",
                        help="Format des images : original (le plus élevé, défaut), vga, hd, fhd, 4k, LARGEURxHAUTEUR...")
    parser.add_argument("--ext", type=str, default="jpg", choices=["jpg", "png"],
                        help="Format de fichier des images (png = sans perte mais beaucoup plus lourd)")
    parser.add_argument("--jpg-quality", type=int, default=95, help="Qualité JPEG (1-100)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Si le dossier de sortie contient déjà des frames : les supprimer (avec leurs labels)")
    args = parser.parse_args()

    if args.step < 1:
        parser.error("--step doit être >= 1")
    box = parse_size(args.size)

    base = Path(__file__).resolve().parent
    video_path, others = find_video(args.video, base)
    print(f"Vidéo : {video_path}")
    if others:
        print(f"  ({len(others)} autre(s) vidéo(s) dans video/ : utilise --video pour en choisir une)")

    # --- Dossier de sortie ---
    out_name = args.out or re.sub(r"[^\w.\-]+", "_", video_path.stem).strip("_")
    out_dir = base / "datasets" / out_name
    img_dir = out_dir / "images"
    existing = [p for p in img_dir.glob("frame_*") if p.suffix.lower() in (".jpg", ".png")] if img_dir.exists() else []
    if existing:
        if not args.overwrite:
            raise SystemExit(f"Le dossier {out_dir} contient déjà {len(existing)} frames.\n"
                             f"Choisis un autre --out, ou ajoute --overwrite pour les remplacer "
                             f"(les labels de ce dossier seront supprimés aussi).")
        n_del = 0
        for p in existing + list(out_dir.glob("labels*/frame_*.txt")):
            p.unlink()
            n_del += 1
        print(f"  --overwrite : {n_del} fichier(s) supprimé(s) dans {out_dir}")
    img_dir.mkdir(parents=True, exist_ok=True)

    # --- Ouverture de la vidéo ---
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la vidéo : {video_path}\n"
            f"Si le chemin est bon, c'est probablement un problème de codec. Convertis-la avec ffmpeg :\n"
            f'  ffmpeg -i "{video_path}" -c:v libx264 video\\convertie.mp4')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Frames dans la vidéo : {total if total > 0 else 'inconnu'} | {fps:.2f} fps | "
          f"format natif : {w0}x{h0} (niveau {native_level(w0, h0)})")

    # --- Choix des frames à garder ---
    if args.frames is not None:
        if total <= 0:
            raise RuntimeError("Nombre de frames de la vidéo inconnu : utilise --step au lieu de --frames.")
        n = max(1, min(args.frames, total))
        wanted = set(int(i) for i in np.unique(np.linspace(0, total - 1, n).round().astype(int)))
        last = max(wanted)
        n_expected = len(wanted)
        mode = f"{len(wanted)} frames réparties uniformément"
    else:
        wanted = None
        last = total - 1 if total > 0 else None
        n_expected = math.ceil(total / args.step) if total > 0 else 10 ** 4
        mode = f"1 frame sur {args.step}"
    width = max(4, len(str(n_expected)))
    print(f"Sélection : {mode}")

    imwrite_params = [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality] if args.ext == "jpg" else []
    rows = []
    out_size = None
    idx = saved = 0
    while last is None or idx <= last:
        keep = (idx in wanted) if wanted is not None else (idx % args.step == 0)
        if keep:
            ok, frame = cap.read()
        else:
            ok = cap.grab()          # saute la frame sans la décoder complètement
        if not ok:
            if last is not None and idx <= last and total > 0 and idx < total - 1:
                print(f"  [!] lecture interrompue à la frame {idx} (sur {total})")
            break
        if keep:
            if out_size is None:
                fh, fw = frame.shape[:2]
                out_size = target_size(fw, fh, box)
                print(f"Format des images : {out_size[0]}x{out_size[1]}"
                      + ("" if out_size == (fw, fh) else f" (réduit depuis {fw}x{fh})"))
            if (frame.shape[1], frame.shape[0]) != out_size:
                frame = cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
            name = f"frame_{saved:0{width}d}"
            ok_enc, buf = cv2.imencode("." + args.ext, frame, imwrite_params)
            if not ok_enc:
                raise RuntimeError(f"Échec d'encodage de la frame {idx}")
            (img_dir / f"{name}.{args.ext}").write_bytes(buf.tobytes())  # robuste aux chemins avec accents
            rows.append((name, idx, idx / fps if fps > 0 else 0.0))
            saved += 1
            if saved % 100 == 0:
                print(f"  {saved} frames extraites (frame vidéo {idx})")
        idx += 1

    cap.release()
    if saved == 0:
        raise RuntimeError("Aucune frame extraite.")

    with open(out_dir / "frames_info.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["frame", "frame_video", "temps_s"])
        for name, i, t in rows:
            wr.writerow([name, i, f"{t:.3f}"])
    (out_dir / "extraction.json").write_text(json.dumps({
        "video": video_path.name,
        "frames_video": total,
        "fps": fps,
        "mode": mode,
        "step": args.step if args.frames is None else None,
        "resolution_native": [w0, h0],
        "resolution_images": list(out_size),
        "format_images": args.ext,
        "nb_frames_extraites": saved,
    }, indent=2, ensure_ascii=False))

    print(f"\nTerminé : {saved} frames ({out_size[0]}x{out_size[1]}, .{args.ext}).")
    print(f"Dossier : {out_dir}")
    print(f"Étape suivante : python object_label.py --dataset {out_name}")


if __name__ == "__main__":
    main()
