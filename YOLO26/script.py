import os
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
import torch
from ultralytics import YOLO

# --------------------------------------------------
### 1. CONFIGURATION DU MODÈLE ET DE LA VIDÉO
# --------------------------------------------------

# Détection automatique du matériel (GPU si disponible, sinon CPU)
device_choisi = 0 if torch.cuda.is_available() else "cpu"
print(f"Inférence exécutée sur : {device_choisi}")

# Chargement du modèle entraîné
model = YOLO("runs/semantic/train/weights/best.pt")

# Fichier vidéo source et nombre de frames souhaité
video_entree = "03383_Vides of track 1_MOV_0071_20170102ok.AVI" # Lien relatif de la vidéo source
nb_frames_voulues = 50  # <-- Indiquez ici le nombre total d'images à extraire

# Fichiers et dossiers de sortie
fichier_csv = "coordonnees_trajectoire_rails_video.csv"
dossier_rendus = "rendus_frames"
os.makedirs(dossier_rendus, exist_ok=True)

# --------------------------------------------------
### 2. ÉCHANTILLONNAGE DES FRAMES DANS LA VIDÉO
# --------------------------------------------------

cap = cv2.VideoCapture(video_entree)
if not cap.isOpened():
    print(f"Erreur : Impossible d'ouvrir la vidéo '{video_entree}'.")
    sys.exit()

nb_frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
fps = 25.0 if (fps <= 0 or np.isnan(fps)) else fps

# Répartition régulière des indices d'images sur toute la durée de la vidéo
if nb_frames_total <= nb_frames_voulues:
    indices_a_traiter = np.arange(nb_frames_total)
else:
    indices_a_traiter = np.linspace(
        0, nb_frames_total - 1, num=nb_frames_voulues, dtype=int
    )

print(
    f"Vidéo chargée : {nb_frames_total} frames ({nb_frames_total/fps:.1f}s à {fps:.1f} FPS)."
)
print(
    f"{len(indices_a_traiter)} frames sélectionnées pour traitement par le modèle.\n"
)

# Registre global consolidant toutes les frames
registre_global = []

# --------------------------------------------------
### 3. BOUCLE DE TRAITEMENT ET EXTRACTION DE TRAJECTOIRE
# --------------------------------------------------

for numero_sequentiel, frame_idx in enumerate(indices_a_traiter, start=1):
    # Positionnement direct du curseur de lecture sur la frame cible
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ret, frame = cap.read()
    if not ret:
        print(f"Frame {frame_idx} inaccessible, ignorée.")
        continue

    timestamp_s = round(frame_idx / fps, 2)
    print(
        f"Traitement Frame {numero_sequentiel}/{len(indices_a_traiter)} (Source: {frame_idx}, T={timestamp_s}s)..."
    )

    # Inférence sémantique YOLO
    results = model(
        frame, conf=0.6, imgsz=640, verbose=False, device=device_choisi
    )

    if (
        not hasattr(results[0], "semantic_mask")
        or results[0].semantic_mask is None
    ):
        print(f" -> Aucun masque détecté sur la frame {numero_sequentiel}.")
        continue

    # Isolation de la composante connexe principale
    masque_matrice = results[0].semantic_mask.data.squeeze().cpu().numpy()
    masque_rail = (masque_matrice == 1).astype(np.uint8)

    # Redimensionnement du masque si nécessaire
    hauteur_f, largeur_f = frame.shape[:2]
    if masque_rail.shape[:2] != (hauteur_f, largeur_f):
        masque_rail = cv2.resize(
            masque_rail,
            (largeur_f, hauteur_f),
            interpolation=cv2.INTER_NEAREST,
        )

    nb_labels, labels, stats, _ = cv2.connectedComponentsWithStats(masque_rail)
    if nb_labels > 1:
        id_principale = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        masque_propre = (labels == id_principale).astype(np.uint8)
    else:
        masque_propre = masque_rail

    lignes_actives = np.where(masque_propre.any(axis=1))[0]
    if len(lignes_actives) < 20:
        print(
            f" -> Surface insuffisante sur la frame {numero_sequentiel}, ignorée."
        )
        continue

    y_min, y_max = int(np.min(lignes_actives)), int(np.max(lignes_actives))

    # Échantillonnage vertical
    pas = 4
    pts_y, pts_xc, pts_w, pts_xg, pts_xd = [], [], [], [], []

    for y in range(y_max, y_min, -pas):
        indices_x = np.where(masque_propre[y, :] > 0)[0]
        if len(indices_x) > 0:
            x_g = float(np.min(indices_x))
            x_d = float(np.max(indices_x))
            pts_y.append(y)
            pts_xc.append((x_g + x_d) / 2.0)
            pts_w.append(x_d - x_g)
            pts_xg.append(x_g)
            pts_xd.append(x_d)

    if len(pts_y) <= 6:
        continue

    pts_y = np.array(pts_y)
    pts_xc = np.array(pts_xc)
    pts_w = np.array(pts_w)

    try:
        # Modélisation par splines cubiques
        spline_centre = UnivariateSpline(
            pts_y[::-1], pts_xc[::-1], k=3, s=len(pts_y) * 4
        )
        spline_largeur = UnivariateSpline(
            pts_y[::-1], pts_w[::-1], k=2, s=len(pts_y) * 8
        )

        y_eval = pts_y
        x_centre_lisse = spline_centre(y_eval)
        largeur_lisse = np.clip(spline_largeur(y_eval), a_min=2.0, a_max=None)
        demi_largeur = largeur_lisse / 2.0

        x_gauche_lisse = x_centre_lisse - demi_largeur
        x_droit_lisse = x_centre_lisse + demi_largeur

        # Calcul d'incertitude statistique (corridor 95%)
        _, cov_axe = np.polyfit(pts_y, pts_xc, deg=2, cov=True)
        M = np.column_stack([y_eval**2, y_eval, np.ones_like(y_eval)])
        var_pred = np.sum((M @ cov_axe) * M, axis=1)
        sigma_px = np.sqrt(np.maximum(var_pred, 1e-6))
        marge_95_px = 1.96 * sigma_px
        incertitude_cm = (marge_95_px * (1.435 / largeur_lisse)) * 100

        # Ajout des données de cette frame au registre global
        for i in range(len(y_eval)):
            registre_global.append(
                {
                    "frame": numero_sequentiel,  # Numérotation séquentielle : 1, 2, 3...
                    "timestamp_s": timestamp_s,
                    "y": int(y_eval[i]),
                    "x_centre": round(float(x_centre_lisse[i]), 2),
                    "x_rail_gauche": round(float(x_gauche_lisse[i]), 2),
                    "x_rail_droit": round(float(x_droit_lisse[i]), 2),
                    "largeur_pixels": round(float(largeur_lisse[i]), 2),
                    "sigma_px": round(float(sigma_px[i]), 2),
                    "incertitude_95_cm": round(float(incertitude_cm[i]), 2),
                }
            )

        # --------------------------------------------------
        ### 4. SAUVEGARDE DU RENDU VISUEL ANNOTÉ DE LA FRAME
        # --------------------------------------------------
        img_visu = results[0].plot()

        # Tracé des rails et de l'axe central
        poly_centre = np.column_stack((x_centre_lisse, y_eval)).astype(np.int32)
        poly_gauche = np.column_stack((x_gauche_lisse, y_eval)).astype(np.int32)
        poly_droit = np.column_stack((x_droit_lisse, y_eval)).astype(np.int32)

        cv2.polylines(
            img_visu,
            [poly_gauche.reshape((-1, 1, 2))],
            False,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.polylines(
            img_visu,
            [poly_droit.reshape((-1, 1, 2))],
            False,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.polylines(
            img_visu,
            [poly_centre.reshape((-1, 1, 2))],
            False,
            (255, 220, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            img_visu,
            f"Frame {numero_sequentiel} (T={timestamp_s}s) | Incertitude: +/-{incertitude_cm[0]:.1f}cm",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )

        nom_image = os.path.join(
            dossier_rendus, f"frame_{numero_sequentiel:03d}.jpg"
        )
        cv2.imwrite(nom_image, img_visu)

    except Exception as e:
        print(f"Erreur sur la frame {numero_sequentiel} : {e}")

cap.release()

# --------------------------------------------------
### 5. EXPORT DU CSV CONSOLIDÉ
# --------------------------------------------------

if len(registre_global) > 0:
    df_global = pd.DataFrame(registre_global)
    df_global.to_csv(fichier_csv, index=False, sep=",")
    print("\n--------------------------------------------------")
    print(
        f"Export terminé avec succès : {len(df_global)} lignes enregistrées dans '{fichier_csv}'."
    )
    print(
        f"Frames traitées : de la frame {df_global['frame'].min()} à {df_global['frame'].max()}."
    )
    print(f"Images annotées sauvegardées dans le dossier : '{dossier_rendus}/'")
    print("--------------------------------------------------")
else:
    print(
        "\nAucune coordonnée extraite : vérifiez les détections du modèle sur cette vidéo."
    )
