import sys
import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
import torch
from ultralytics import YOLO

# 1. Configuration
chemin_modele = "runs/semantic/train-3/weights/best.pt"
video_entree = "video.mp4"
video_sortie = "video_analyse_gabarit.avi"
csv_sortie = "trajectoire_video_complete.csv"

# Sélection automatique du device (GPU si disponible, sinon CPU)
device_choisi = 0 if torch.cuda.is_available() else "cpu"
print(f"Inférence exécutée sur : {device_choisi}")

model = YOLO(chemin_modele)

cap = cv2.VideoCapture(video_entree)
if not cap.isOpened():
    print(f"Erreur : Impossible d'ouvrir '{video_entree}'.")
    sys.exit()

largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fps = 25.0 if (fps <= 0 or np.isnan(fps)) else fps

out = cv2.VideoWriter(
    video_sortie, cv2.VideoWriter_fourcc(*"XVID"), fps, (largeur, hauteur)
)

# Structure pour stocker les coordonnées de toutes les frames
registre_global = []

compteur_frames = 0
derniere_trajectoire = None

nom_fenetre = "HUD Trajectoire & Gabarit"
cv2.namedWindow(nom_fenetre, cv2.WINDOW_NORMAL)
cv2.resizeWindow(nom_fenetre, 960, 540)

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        compteur_frames += 1
        timestamp_s = round(compteur_frames / fps, 3)

        results = model(
            frame, imgsz=640, verbose=False, device=device_choisi
        )[0]
        trajectoire_courante = None

        # Traitement du masque de segmentation
        if (
            hasattr(results, "semantic_mask")
            and results.semantic_mask is not None
        ):
            masque_matrice = results.semantic_mask.data.squeeze().cpu().numpy()
            masque_rail = (masque_matrice == 1).astype(np.uint8)

            if masque_rail.shape[:2] != (hauteur, largeur):
                masque_rail = cv2.resize(
                    masque_rail,
                    (largeur, hauteur),
                    interpolation=cv2.INTER_NEAREST,
                )

            nb_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                masque_rail
            )
            if nb_labels > 1:
                id_principale = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                masque_propre = (labels == id_principale).astype(np.uint8)
            else:
                masque_propre = masque_rail

            lignes_actives = np.where(masque_propre.any(axis=1))[0]
            if len(lignes_actives) > 20:
                y_min = int(np.min(lignes_actives))
                y_max = int(np.max(lignes_actives))

                pas = 8
                pts_y, pts_xc, pts_w = [], [], []

                for y in range(y_max, y_min, -pas):
                    idx_x = np.where(masque_propre[y, :] > 0)[0]
                    if len(idx_x) > 0:
                        x_g, x_d = np.min(idx_x), np.max(idx_x)
                        pts_y.append(y)
                        pts_xc.append((x_g + x_d) / 2.0)
                        pts_w.append(x_d - x_g)

                if len(pts_y) > 6:
                    pts_y = np.array(pts_y)
                    pts_xc = np.array(pts_xc)
                    pts_w = np.array(pts_w)

                    try:
                        # 1. Ajustement des splines
                        spline_c = UnivariateSpline(
                            pts_y[::-1], pts_xc[::-1], k=3, s=len(pts_y) * 4
                        )
                        spline_w = UnivariateSpline(
                            pts_y[::-1], pts_w[::-1], k=2, s=len(pts_y) * 8
                        )

                        y_eval = pts_y
                        x_c = spline_c(y_eval)
                        largeur_lisse = np.clip(
                            spline_w(y_eval), a_min=2.0, a_max=None
                        )
                        demi_w = largeur_lisse / 2.0

                        # --- AJOUT INCERTITUDE : Matrice de covariance & corridor 95% ---
                        _, cov_axe = np.polyfit(pts_y, pts_xc, deg=2, cov=True)
                        M = np.column_stack([y_eval**2, y_eval, np.ones_like(y_eval)])
                        var_pred = np.sum((M @ cov_axe) * M, axis=1)
                        sigma_px = np.sqrt(np.maximum(var_pred, 1e-6))
                        marge_95_px = 1.96 * sigma_px

                        # Conversion en centimètres via l'écartement standard (1.435 m)
                        incertitude_cm = (marge_95_px * (1.435 / largeur_lisse)) * 100

                        # Polygone du corridor d'incertitude pour le tracé HUD
                        pts_g_inc = np.column_stack([x_c - marge_95_px, y_eval]).astype(np.int32)
                        pts_d_inc = np.column_stack([x_c + marge_95_px, y_eval]).astype(np.int32)[::-1]
                        poly_incertitude = np.vstack([pts_g_inc, pts_d_inc]).reshape((-1, 1, 2))
                        # -----------------------------------------------------------------

                        trajectoire_courante = {
                            "y": y_eval,
                            "x_c": x_c,
                            "largeur": largeur_lisse,
                            "demi_w": demi_w,
                            "sigma_px": sigma_px,
                            "marge_95_px": marge_95_px,
                            "incertitude_cm": incertitude_cm,
                            "poly_incertitude": poly_incertitude,
                            "poly_c": np.column_stack((x_c, y_eval))
                            .astype(np.int32)
                            .reshape((-1, 1, 2)),
                            "poly_g": np.column_stack((x_c - demi_w, y_eval))
                            .astype(np.int32)
                            .reshape((-1, 1, 2)),
                            "poly_d": np.column_stack((x_c + demi_w, y_eval))
                            .astype(np.int32)
                            .reshape((-1, 1, 2)),
                            "pt_base_g": (
                                int(x_c[0] - demi_w[0]),
                                int(y_eval[0]),
                            ),
                            "pt_base_d": (
                                int(x_c[0] + demi_w[0]),
                                int(y_eval[0]),
                            ),
                        }
                        derniere_trajectoire = trajectoire_courante
                    except Exception:
                        pass

        # Détermination de la trajectoire à exploiter
        statut_detection = (
            "detecte" if trajectoire_courante is not None else "interpole"
        )
        traj = (
            trajectoire_courante
            if trajectoire_courante is not None
            else derniere_trajectoire
        )

        # Enregistrement des points dans le registre global CSV
        if traj is not None:
            for y_pt, xc_pt, w_pt, dw_pt, sig_pt, mrg_pt, inc_pt in zip(
                traj["y"],
                traj["x_c"],
                traj["largeur"],
                traj["demi_w"],
                traj["sigma_px"],
                traj["marge_95_px"],
                traj["incertitude_cm"],
            ):
                registre_global.append(
                    {
                        "frame": compteur_frames,
                        "timestamp_s": timestamp_s,
                        "y": int(y_pt),
                        "x_centre": round(float(xc_pt), 2),
                        "x_rail_gauche": round(float(xc_pt - dw_pt), 2),
                        "x_rail_droit": round(float(xc_pt + dw_pt), 2),
                        "largeur_pixels": round(float(w_pt), 2),
                        # --- AJOUT CSV : Incertitudes statistiques et physiques ---
                        "sigma_px": round(float(sig_pt), 2),
                        "marge_95_px": round(float(mrg_pt), 2),
                        "incertitude_95_cm": round(float(inc_pt), 2),
                        # -----------------------------------------------------------
                        "statut": statut_detection,
                    }
                )

        # Dessin sur la frame
        frame_rendu = frame.copy()
        if traj is not None:
            # --- AJOUT HUD : Affichage du corridor d'incertitude semi-transparent ---
            overlay = frame_rendu.copy()
            cv2.fillPoly(overlay, [traj["poly_incertitude"]], (0, 215, 255))
            cv2.addWeighted(overlay, 0.25, frame_rendu, 0.75, 0, frame_rendu)
            # ------------------------------------------------------------------------

            cv2.polylines(
                frame_rendu,
                [traj["poly_g"]],
                False,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.polylines(
                frame_rendu,
                [traj["poly_d"]],
                False,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.polylines(
                frame_rendu,
                [traj["poly_c"]],
                False,
                (255, 220, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.line(
                frame_rendu,
                traj["pt_base_g"],
                traj["pt_base_d"],
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

            # --- AJOUT HUD : Affichage des valeurs d'incertitude en cm ---
            inc_base = traj["incertitude_cm"][0]
            inc_loin = traj["incertitude_cm"][-1]
            cv2.putText(
                frame_rendu,
                f"Incertitude 95%: +/-{inc_base:.1f} cm (base) | +/-{inc_loin:.1f} cm (horizon)",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 120),
                2,
                cv2.LINE_AA,
            )
            # -------------------------------------------------------------

        if frame_rendu.shape[:2] != (hauteur, largeur):
            frame_rendu = cv2.resize(frame_rendu, (largeur, hauteur))

        out.write(frame_rendu)
        cv2.imshow(nom_fenetre, frame_rendu)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Interruption par l'utilisateur.")
            break

finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Sauvegarde du fichier CSV complet
    if len(registre_global) > 0:
        df_total = pd.DataFrame(registre_global)
        df_total.to_csv(csv_sortie, index=False, sep=",")
        print(f"Export CSV réussi : {len(df_total)} lignes dans '{csv_sortie}'")
        print(
            f"Frames enregistrées : de la frame {df_total['frame'].min()} à {df_total['frame'].max()}"
        )
    else:
        print("Aucune coordonnée n'a été extraite pour générer le CSV.")