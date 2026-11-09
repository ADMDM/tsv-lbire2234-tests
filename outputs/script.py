import os
import glob
import re
import json
import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES DU GABARIT (UIC STANDARD)
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # Écartement métrique normalisé UIC
NB_POINTS_IGNORE = 3        # Évite le bruit au ras du capteur

# Profil transversal hexagonal standard (u = latéral X, v = vertical Y en mètres)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # P1 : Bas droit (sol / ballast)
    [ 1.5, 2.2],  # P2 : Épaulement droit
    [ 0.8, 3.2],  # P3 : Toit droit (dégagement caténaire)
    [-0.8, 3.2],  # P4 : Toit gauche
    [-1.5, 2.2],  # P5 : Épaulement gauche
    [-1.5, 0.0]   # P6 : Bas gauche (sol / ballast)
])

def resoudre_chemin_csv(nom_base):
    """Localise le fichier CSV avec ou sans extension, à la racine ou dans dataset/."""
    candidats = [
        nom_base if nom_base.endswith(".csv") else f"{nom_base}.csv",
        nom_base,
        os.path.join("dataset", nom_base if nom_base.endswith(".csv") else f"{nom_base}.csv"),
        os.path.join("dataset", nom_base)
    ]
    for c in candidats:
        if os.path.exists(c):
            return c
    trouves = glob.glob(f"*{nom_base}*.csv") + glob.glob(f"dataset/*{nom_base}*.csv")
    return trouves[0] if trouves else None

# =============================================================================
# 2. EXTRACTION DU VECTEUR RAIL DEPUIS AXE_03383_180_FRAMES (JSON OU COLONNES)
# =============================================================================
def extraire_points_rail(df_trajectoire, sec_id, W, H):
    """
    Extrait les coordonnées (u, v, w) pour la seconde demandée,
    que le CSV utilise la colonne JSON 'axis_segments_json' ou des colonnes tabulaires.
    """
    # Cas A : Format compact avec axis_segments_json (AXE_03383_180_FRAMES)
    if "axis_segments_json" in df_trajectoire.columns:
        col_idx = "sample_index" if "sample_index" in df_trajectoire.columns else (
            "second" if "second" in df_trajectoire.columns else "frame_index"
        )
        
        # Sélection de la ligne correspondant à sec_id
        if sec_id < len(df_trajectoire):
            row = df_trajectoire.iloc[sec_id]
        else:
            row = df_trajectoire.iloc[-1]

        data_json = row["axis_segments_json"]
        if pd.isna(data_json):
            return None, None, None

        segments = json.loads(data_json)
        if not segments or len(segments[0]) < 2:
            return None, None, None

        pts = np.array(segments[0], dtype=np.float64)  # Liste de [u, v]
        
        # Tri du bas de l'image (premier plan, v grand) vers l'horizon (v petit)
        pts = pts[np.argsort(-pts[:, 1])]
        
        # Retrait des points extrêmes au ras du pare-brise
        if len(pts) > NB_POINTS_IGNORE + 5:
            pts = pts[NB_POINTS_IGNORE:]

        u_centre = pts[:, 0]
        v_centre = pts[:, 1]

        # Calcul de l'échelle caméra (résolution native de captation = 1920x1080)
        ref_w = float(row.get("image_width_px", 1920))
        ref_h = float(row.get("image_height_px", 1080))
        
        # Modèle de perspective optique calibré de la caméra :
        # À l'horizon (v ≈ 230), la largeur tend vers 0 ; au premier plan (v ≈ 1072), w ≈ 360 px
        v_horizon = np.min(v_centre) - 10.0
        pente_perspective = 360.0 / (1072.0 - 235.0)  # ≈ 0.43 px de largeur par pixel vertical
        w_px = np.maximum(5.0, (v_centre - v_horizon) * pente_perspective)

        # Mise à l'échelle si l'image à traiter n'est pas en 1920x1080
        if W != ref_w:
            scale_x = W / ref_w
            scale_y = H / ref_h
            u_centre = u_centre * scale_x
            v_centre = v_centre * scale_y
            w_px = w_px * scale_x

        return u_centre, v_centre, w_px

    # Cas B : Format tabulaire classique (lignes multiples par frame)
    col_sec = next((c for c in ["second", "seconds", "frame_index", "frame"] if c in df_trajectoire.columns), None)
    if col_sec is not None:
        secondes_dispo = df_trajectoire[col_sec].unique()
        if sec_id in secondes_dispo:
            df_frame = df_trajectoire[df_trajectoire[col_sec] == sec_id].copy()
        else:
            idx_proche = np.argmin(np.abs(secondes_dispo - sec_id))
            df_frame = df_trajectoire[df_trajectoire[col_sec] == secondes_dispo[idx_proche]].copy()
    else:
        df_frame = df_trajectoire.copy()

    col_u = next((c for c in ["center_x_smoothed_px", "center_x_px", "x_centre"] if c in df_frame.columns), None)
    col_v = next((c for c in ["y_px", "y_centre", "y"] if c in df_frame.columns), None)
    col_w = next((c for c in ["width_smoothed_px", "apparent_width_px", "largeur_pixels"] if c in df_frame.columns), None)

    if not col_u or not col_v or not col_w:
        return None, None, None

    df_sorted = df_frame.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) > NB_POINTS_IGNORE + 5:
        df_sorted = df_sorted.iloc[NB_POINTS_IGNORE:]

    if len(df_sorted) < 2:
        return None, None, None

    return df_sorted[col_u].values.astype(float), df_sorted[col_v].values.astype(float), df_sorted[col_w].values.astype(float)

# =============================================================================
# 3. PROJECTION ET CALCUL D'INTERSECTION PAR IMAGE
# =============================================================================
def analyser_et_projeter_frame(chemin_img, df_trajectoire, chemin_label, sec_id, dossier_sortie="sorties_analyse"):
    img = cv2.imread(chemin_img)
    if img is None:
        print(f"[ERREUR] Image introuvable : {chemin_img}")
        return None
    H, W = img.shape[:2]

    # Récupération de l'axe réel centré
    u_centre, v_centre, w_px = extraire_points_rail(df_trajectoire, sec_id, W, H)
    if u_centre is None or len(u_centre) < 2:
        print(f"[AVERTISSEMENT] Trajectoire de rail insuffisante pour {os.path.basename(chemin_img)} (sec {sec_id})")
        return None

    echelle_px_m = w_px / ECARTEMENT_RAILS_M

    # Construction des sections transversales 2D
    sections_2d = []
    polys_tranches = []
    for k in range(len(u_centre)):
        uc, vc, ech = u_centre[k], v_centre[k], echelle_px_m[k]
        pts_tranche = [[uc + (u_loc * ech), vc - (v_loc * ech)] for (u_loc, v_loc) in PROFIL_HEXAGONE]
        poly = Polygon(pts_tranche)
        if poly.is_valid:
            sections_2d.append(np.array(pts_tranche, dtype=np.int32))
            polys_tranches.append(poly)

    if not sections_2d:
        return None

    # Rendu visuel transparent du gabarit
    overlay = img.copy()

    # Anneaux transversaux magenta
    for i in range(0, len(sections_2d), max(1, len(sections_2d) // 12)):
        cv2.polylines(overlay, [sections_2d[i]], isClosed=True, color=(255, 0, 255), thickness=1)

    # Arêtes longitudinales jaunes
    for sommet_idx in [0, 2, 3, 5]:
        ligne = np.array([sections_2d[k][sommet_idx] for k in range(len(sections_2d))], dtype=np.int32)
        cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 255, 255), thickness=2)

    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Traitement des labels d'obstacles (dataset/labels)
    resultats_objets = []
    if os.path.exists(chemin_label):
        with open(chemin_label, "r") as f:
            lignes = [l.strip() for l in f.readlines() if l.strip()]

        for ligne in lignes:
            parts = ligne.split()
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])

            xmin = int((xc - bw / 2.0) * W)
            xmax = int((xc + bw / 2.0) * W)
            ymin = int((yc - bh / 2.0) * H)
            ymax = int((yc + bh / 2.0) * H)

            poly_obs = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
            aire_obs = poly_obs.area

            idx_profondeur = np.argmin(np.abs(v_centre - ymax))
            tranche_locale = polys_tranches[idx_profondeur]

            collision = tranche_locale.intersects(poly_obs)

            pct_intrusion = (tranche_locale.intersection(poly_obs).area / aire_obs * 100.0) if collision else 0.0

            couleur = (0, 0, 255) if collision else (0, 255, 0)
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), couleur, 2)
            cv2.putText(img, f"{'COLLISION' if collision else 'DEGAGE'} ({pct_intrusion:.0f}%)", 
                        (xmin, max(20, ymin - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)

            resultats_objets.append({
                "classe": cls_id,
                "collision": collision,
                "pourcentage": pct_intrusion,
                "bbox": [xmin, ymin, xmax, ymax]
            })

    # Sauvegarde
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_base = os.path.splitext(os.path.basename(chemin_img))[0]
    chemin_sortie = os.path.join(dossier_sortie, f"resultat_{nom_base}.jpg")
    cv2.imwrite(chemin_sortie, img)

    return resultats_objets

# =============================================================================
# 4. EXÉCUTION DU DATASET (180 FRAMES)
# =============================================================================
def tri_naturel(chaine):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', chaine)]

def executer_analyse_complete(nom_csv="AXE_03383_180_FRAMES", dossier_dataset="dataset", nb_frames=180):
    print("=" * 75)
    print(f" ANALYSE GABARIT FERROVIAIRE | TRAJECTOIRE : '{nom_csv}'")
    print(f" DOSSIERS SOURCES : {dossier_dataset}/images & {dossier_dataset}/labels")
    print("=" * 75)

    chemin_csv = resoudre_chemin_csv(nom_csv)
    if chemin_csv is None:
        raise FileNotFoundError(f"Impossible de localiser le CSV '{nom_csv}'.")

    print(f"[INFO] Trajectoire rails chargée depuis : {chemin_csv}")
    df_trajectoire = pd.read_csv(chemin_csv)

    dir_images = os.path.join(dossier_dataset, "images")
    dir_labels = os.path.join(dossier_dataset, "labels")

    fichiers_images = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        fichiers_images.extend(glob.glob(os.path.join(dir_images, ext)))
    fichiers_images = sorted(fichiers_images, key=tri_naturel)

    if not fichiers_images:
        print(f"[ERREUR] Aucune image trouvée dans : {dir_images}")
        return

    total = min(len(fichiers_images), nb_frames)
    print(f"[INFO] {len(fichiers_images)} image(s) trouvée(s) | Traitement des {total} premières frames.\n")

    for idx, img_path in enumerate(fichiers_images[:total], start=1):
        nom_base = os.path.splitext(os.path.basename(img_path))[0]

        txt_path = os.path.join(dir_labels, f"{nom_base}.txt")
        if not os.path.exists(txt_path):
            candidats = glob.glob(os.path.join(dir_labels, f"*{nom_base}*.txt"))
            txt_path = candidats[0] if candidats else None

        if txt_path is None or not os.path.exists(txt_path):
            print(f"[{idx:03d}/{total}] Label manquant pour {nom_base} (ignorée)")
            continue

        chiffres = re.findall(r'\d+', nom_base)
        sec_id = int(chiffres[-1]) if chiffres else (idx - 1)

        res = analyser_et_projeter_frame(
            chemin_img=img_path,
            df_trajectoire=df_trajectoire,
            chemin_label=txt_path,
            sec_id=sec_id,
            dossier_sortie="sorties_analyse"
        )

        if res:
            collisions = [o for o in res if o["collision"]]
            if collisions:
                max_pct = max(o["pourcentage"] for o in collisions)
                statut_str = f"OUI ({len(collisions)} collision(s))"
                pct_str = f"{max_pct:5.1f} %"
            else:
                statut_str = "NON (DÉGAGÉ)"
                pct_str = "  0.0 %"
            print(f"[{idx:03d}/{total}] {nom_base:<25} | Seconde : {sec_id:03d} | Statut : {statut_str:<22} | Intrusion max : {pct_str}")

    print("-" * 75)
    print("Toutes les images annotées sont sauvegardées dans : ./sorties_analyse/")

if __name__ == "__main__":
    executer_analyse_complete(nom_csv="AXE_03383_180_FRAMES", dossier_dataset="dataset_vehicules", nb_frames=180)
