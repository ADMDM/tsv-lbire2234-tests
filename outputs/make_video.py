"""
Recrée une vidéo à partir des frames sauvegardées (dataset/images) en dessinant
les boîtes lues dans dataset/labels.

Utilisation (depuis Projectv2) :
    python make_video.py                 # durée réelle (≈ 1 image par seconde ici)
    python make_video.py --fps 6         # défilement plus rapide (accéléré)
"""
import argparse
import os
import re
import cv2


def tri_naturel(chaine):
    """Trie correctement les fichiers (ex: frame_1, frame_2, ... frame_10)."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', chaine)]


def main():
    parser = argparse.ArgumentParser(description="Assembler les images de sorties_analyse en vidéo MP4")
    parser.add_argument("--input_dir", type=str, default="sorties_analyse", help="Dossier contenant les images")
    parser.add_argument("--out", type=str, default="video_analyse_complete.mp4", help="Nom du fichier vidéo final")
    parser.add_argument("--fps", type=float, default=1.0, help="Cadence de la vidéo (ex: 1.0 pour 1 image/sec, ou 5.0)")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(f"Le dossier spécifié n'existe pas : {args.input_dir}")

    # Recherche des images dans le dossier sorties_analyse
    extensions = (".jpg", ".jpeg", ".png")
    fichiers = [f for f in os.listdir(args.input_dir) if f.lower().endswith(extensions)]
    fichiers = sorted(fichiers, key=tri_naturel)

    if not fichiers:
        raise FileNotFoundError(f"Aucune image trouvée dans le dossier '{args.input_dir}'")

    print(f"[INFO] {len(fichiers)} images détectées dans '{args.input_dir}'")

    # Lecture de la première frame pour récupérer les dimensions exactes (largeur x hauteur)
    premier_chemin = os.path.join(args.input_dir, fichiers[0])
    premiere_frame = cv2.imread(premier_chemin)
    if premiere_frame is None:
        raise ValueError(f"Impossible de lire l'image : {premier_chemin}")

    h, w = premiere_frame.shape[:2]
    print(f"[INFO] Résolution détectée : {w}x{h} px | Cadence : {args.fps} FPS")

    # Initialisation du writer vidéo MP4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, args.fps, (w, h))

    for idx, nom_fichier in enumerate(fichiers, start=1):
        chemin_complet = os.path.join(args.input_dir, nom_fichier)
        frame = cv2.imread(chemin_complet)

        if frame is None:
            print(f"[AVERTISSEMENT] Image ignorée (corrompue) : {nom_fichier}")
            continue

        # Redimensionnement de sécurité au cas où une frame n'a pas exactement la même taille
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))

        writer.write(frame)

        if idx % 30 == 0 or idx == len(fichiers):
            print(f"  Progression : {idx}/{len(fichiers)} images ajoutées")

    writer.release()
    duree_sec = len(fichiers) / args.fps
    print(f"\n[SUCCÈS] Vidéo créée avec succès : {os.path.abspath(args.out)}")
    print(f"[INFO] Durée totale de la vidéo : {duree_sec:.1f} secondes")


if __name__ == "__main__":
    main()
