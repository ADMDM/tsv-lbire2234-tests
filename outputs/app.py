# CODE ECRIT AVEC L'AIDE DE L'IA, PAS ENCORE VERIFIER ET SIMPLIFIER


import os
import glob
import re
import json
import numpy as np
import pandas as pd
import cv2
from shapely.geometry import Polygon

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES, 3 GABARITS DISTINCTS & CINÉMATIQUES
# =============================================================================
ECARTEMENT_RAILS_M = 1.435
VITESSE_KMH = 30.0
VITESSE_MS = VITESSE_KMH / 3.6  # ~8.33 m/s
PK_DEPART_KM = 10.0
NB_POINTS_IGNORE = 3

CLASSES_PIETONS = {0}
CLASSES_VEHICULES = {2, 3, 5, 7}

SEUIL_VITESSE_MOUVEMENT_MS = 1.2
SEUIL_IOU_MEME_OBJET = 0.25
SEUIL_DIST_PX_MEME_OBJET = 90.0

DOSSIER_SORTIE = "output"
DOSSIER_ANALYSE_IMG = "sorties_analyse"
os.makedirs(DOSSIER_SORTIE, exist_ok=True)
os.makedirs(DOSSIER_ANALYSE_IMG, exist_ok=True)

# Gabarit 1 : Gabarit normal = Danger zone (+0.0 m) — Profil transversal UIC
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # P1 : Bas droit (ballast)
    [ 1.5, 2.2],  # P2 : Épaulement droit
    [ 0.8, 3.2],  # P3 : Toit droit (caténaire)
    [-0.8, 3.2],  # P4 : Toit gauche
    [-1.5, 2.2],  # P5 : Épaulement gauche
    [-1.5, 0.0]   # P6 : Bas gauche (ballast)
])

NOM_GABARIT_1 = "Gabarit normal / Danger (+0.0 m)"

# Gabarits 2 et 3 élargis (invisibles sur les frames, évalués en arrière-plan)
MARGES_ZONES_RISQUE = [
    ("Warning zone (+1.0 m)", 1.0, (0, 165, 255)),    # Gabarit 2 : Orange
    ("Vigilance zone (+2.5 m)", 2.5, (0, 220, 255)),  # Gabarit 3 : Jaune
]

def elargir_profil(profil_2d, marge):
    """Décale chaque côté du profil de `marge` mètres vers l'extérieur (sol fixe à v=0)."""
    n = len(profil_2d)
    centre = profil_2d.mean(axis=0)
    normales, decalages = [], []
    for i in range(n):
        p, q = profil_2d[i], profil_2d[(i + 1) % n]
        d = q - p
        normale = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if np.dot(normale, (p + q) / 2 - centre) < 0:
            normale = -normale
        normales.append(normale)
        au_sol = abs(p[1]) < 1e-9 and abs(q[1]) < 1e-9
        decalages.append(0.0 if au_sol else marge)

    nouveau = []
    for i in range(n):
        A = np.array([normales[i - 1], normales[i]])
        b = np.array([normales[i - 1] @ profil_2d[i] + decalages[i - 1],
                      normales[i] @ profil_2d[i] + decalages[i]])
        if abs(np.linalg.det(A)) < 1e-9:
            nouveau.append(profil_2d[i] + normales[i] * decalages[i])
        else:
            nouveau.append(np.linalg.solve(A, b))
    return np.array(nouveau)

def construire_zones_risque(profil_2d):
    return [(nom, elargir_profil(profil_2d, marge), couleur)
            for nom, marge, couleur in MARGES_ZONES_RISQUE]

ZONES_GABARIT_INVISIBLES = construire_zones_risque(PROFIL_HEXAGONE)

def tri_naturel(chaine):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', chaine)]

def resoudre_chemin_csv(nom_base):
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
# 2. LOCALISATION DU DOSSIER VÉGÉTATION
# =============================================================================
def localiser_dossier_vegetation(racine="vegetation"):
    if not os.path.exists(racine):
        candidats = glob.glob("**/vegetation", recursive=True)
        racine = candidats[0] if candidats else racine

    dossiers_masques = glob.glob(os.path.join(racine, "*masque*")) + glob.glob(os.path.join(racine, "*mask*"))
    dir_masques = dossiers_masques[0] if dossiers_masques else os.path.join(racine, "masques")

    dossiers_labels = glob.glob(os.path.join(racine, "*label*"))
    dir_labels = dossiers_labels[0] if dossiers_labels else os.path.join(racine, "labels")

    csv_candidats = glob.glob(os.path.join(racine, "*.csv"))
    chemin_csv_veg = csv_candidats[0] if csv_candidats else None

    df_vegetation = None
    if chemin_csv_veg and os.path.exists(chemin_csv_veg):
        try:
            df_vegetation = pd.read_csv(chemin_csv_veg)
        except Exception:
            df_vegetation = None

    return {
        "dir_masques": dir_masques,
        "dir_labels": dir_labels,
        "df_veg": df_vegetation
    }

# =============================================================================
# 3. EXTRACTION DU VECTEUR DE RAIL (MÉTHODE FIDÈLE POUR TRAJECTOIRE_VIDEO_3MIN)
# =============================================================================
def extraire_points_rail(df_trajectoire, sec_id, W, H):
    """
    Extrait les coordonnées réelles mesurées (center_x_smoothed_px, y_px, width_smoothed_px)
    de trajectoire_video_3min.csv avec mise à l'échelle adaptative (base 1280x720)
    pour un rendu sans écrasement en profondeur.
    """
    # Cas tabulaire (trajectoire_video_3min.csv)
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
        return None, None, None, None

    df_sorted = df_frame.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) > NB_POINTS_IGNORE:
        df_sorted = df_sorted.iloc[NB_POINTS_IGNORE:]

    if len(df_sorted) < 2:
        return None, None, None, None

    u_centre = df_sorted[col_u].values.astype(float)
    v_centre = df_sorted[col_v].values.astype(float)
    w_px = df_sorted[col_w].values.astype(float)

    # Mise à l'échelle exacte depuis la résolution native du CSV (1280x720) vers (W, H)
    # Si le CSV est déjà en 1920x1080 (max_u > 1280), on adapte automatiquement le ratio
    if np.nanmax(u_centre) <= 1280.0 and np.nanmax(v_centre) <= 720.0:
        scale_x = W / 1280.0
        scale_y = H / 720.0
    else:
        scale_x = W / 1920.0
        scale_y = H / 1080.0

    u_centre = u_centre * scale_x
    v_centre = v_centre * scale_y
    w_px = w_px * scale_x
    focale = float(W)

    return u_centre, v_centre, w_px, focale

def calculer_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

# =============================================================================
# 4. VÉGÉTATION : MASQUE ROUGE SUR L'INTRUSION & FILTRE ANTI-ARRIÈRE-PLAN
# =============================================================================
def analyser_masque_vegetation(mask_bin, sections_principal, zones_sections_invisibles, H, W):
    masque_rouge_intrusion = np.zeros((H, W), dtype=np.uint8)
    if len(sections_principal) < 4:
        return False, None, 0.0, masque_rouge_intrusion

    nb_tranches_utiles = max(2, int(len(sections_principal) * 0.85))
    sections_utiles = sections_principal[:nb_tranches_utiles]

    col_veg = False
    pct_veg_max = 0.0

    for s_locale in sections_utiles:
        masque_tranche = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(masque_tranche, [s_locale], 255)
        aire_tranche = cv2.countNonZero(masque_tranche)
        if aire_tranche < 150:
            continue

        inter_tranche = cv2.bitwise_and(mask_bin, masque_tranche)
        cnt_pix = cv2.countNonZero(inter_tranche)
        ratio = cnt_pix / float(aire_tranche)

        if cnt_pix >= 180 and ratio >= 0.12:
            col_veg = True
            pct_veg_max = max(pct_veg_max, min(100.0, ratio * 100.0))
            masque_rouge_intrusion = cv2.bitwise_or(masque_rouge_intrusion, inter_tranche)

    zone_veg_touchee = NOM_GABARIT_1 if col_veg else None
    if not col_veg:
        for nom_zone, _, sections_zone, _ in zones_sections_invisibles:
            sec_z_utiles = sections_zone[:nb_tranches_utiles]
            for s_z in sec_z_utiles:
                masque_tz = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(masque_tz, [s_z], 255)
                aire_tz = cv2.countNonZero(masque_tz)
                if aire_tz < 150:
                    continue
                inter_tz = cv2.bitwise_and(mask_bin, masque_tz)
                cnt_z = cv2.countNonZero(inter_tz)
                if cnt_z >= 220 and (cnt_z / float(aire_tz)) >= 0.14:
                    zone_veg_touchee = nom_zone
                    break
            if zone_veg_touchee is not None:
                break

    return col_veg, zone_veg_touchee, pct_veg_max, masque_rouge_intrusion

# =============================================================================
# 5. TRAITEMENT GLOBAL, INDEXATION, TABLEAU & EXPORT CSV DÉTAILLÉ DES IDs
# =============================================================================
def traiter_donnees(nom_csv="trajectoire_video_3min", dossier_dataset="dataset_vehicules", dossier_veg="vegetation", nb_frames_max=180):
    chemin_csv = resoudre_chemin_csv(nom_csv)
    if chemin_csv is None:
        raise FileNotFoundError(f"CSV de rails '{nom_csv}' introuvable.")

    print(f"[INFO] Trajectoire rails chargée depuis : {chemin_csv}")
    df_trajectoire = pd.read_csv(chemin_csv)

    dir_images = os.path.join(dossier_dataset, "images")
    dir_labels = os.path.join(dossier_dataset, "labels")

    veg_info = localiser_dossier_vegetation(dossier_veg)
    dir_masques_veg = veg_info["dir_masques"]
    df_veg = veg_info["df_veg"]

    fichiers_img = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        fichiers_img.extend(glob.glob(os.path.join(dir_images, ext)))
    fichiers_img = sorted(fichiers_img, key=tri_naturel)

    nb_total = min(len(fichiers_img), nb_frames_max) if fichiers_img else nb_frames_max
    frames_data = []

    previous_tracked_objects = []
    next_global_id = 1
    historique_objets = {}

    noms_3_gabarits = [NOM_GABARIT_1] + [z[0] for z in MARGES_ZONES_RISQUE]
    historique_veg_zones = {
        nom_g: {"frames": [], "secs": [], "pks": [], "pct_max": 0.0}
        for nom_g in noms_3_gabarits
    }

    for i in range(nb_total):
        sec = i
        dist_m = sec * VITESSE_MS
        pk_km = PK_DEPART_KM + (dist_m / 1000.0)
        km_p = int(pk_km)
        m_p = int(round((pk_km - km_p) * 1000.0))
        pk_str = f"PK {km_p}+{m_p:03d}"

        if fichiers_img and i < len(fichiers_img):
            img_path = fichiers_img[i]
            nom_frame = os.path.splitext(os.path.basename(img_path))[0]
        else:
            nom_frame = f"frame_{sec:04d}"
            img_path = os.path.join(dir_images, f"{nom_frame}.jpg")

        txt_candidates = glob.glob(os.path.join(dir_labels, f"*{nom_frame}*.txt"))
        label_path = txt_candidates[0] if txt_candidates else os.path.join(dir_labels, f"{nom_frame}.txt")

        chiffres = re.findall(r'\d+', nom_frame)
        sec_id = int(chiffres[-1]) if chiffres else i

        collision = False
        zone_alerte_max = "Dégagé"
        intrusion_pct = 0.0
        nb_personnes = 0
        nb_voitures = 0
        collision_labels = []
        img_annot_path = ""
        current_tracked_objects = []

        pct_vegetation_frame = 0.0
        if df_veg is not None:
            col_pct = next((c for c in df_veg.columns if "pourcent" in c.lower() or "pct" in c.lower() or "veg" in c.lower()), None)
            if col_pct is not None and sec_id < len(df_veg):
                pct_vegetation_frame = float(df_veg.iloc[sec_id][col_pct])

        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            H, W = img.shape[:2]

            u_centre, v_centre, w_px, focale = extraire_points_rail(df_trajectoire, sec_id, W, H)

            if u_centre is not None and len(u_centre) >= 2:
                echelle_px_m = w_px / ECARTEMENT_RAILS_M

                def projeter_profil(profil_2d):
                    sections, polys = [], []
                    for uc, vc, ech in zip(u_centre, v_centre, echelle_px_m):
                        pts = [[uc + (u_l * ech), vc - (v_l * ech)] for (u_l, v_l) in profil_2d]
                        sections.append(np.array(pts, dtype=np.int32))
                        polys.append(Polygon(pts))
                    return sections, polys

                # 1. Gabarit 1 : Gabarit normal = Danger zone (+0.0 m) — seul tracé à l'écran
                sections_2d, polys_tranches = projeter_profil(PROFIL_HEXAGONE)
                valides = [k for k, p in enumerate(polys_tranches) if p.is_valid]
                v_centre = v_centre[valides]
                w_px = w_px[valides]
                sections_2d = [sections_2d[k] for k in valides]
                polys_tranches = [polys_tranches[k] for k in valides]

                # 2. Gabarits 2 & 3 (+1.0 m et +2.5 m) — INVISIBLES sur l'image
                zones_invisibles = []
                for nom_zone, profil_zone, couleur_zone in ZONES_GABARIT_INVISIBLES:
                    s_z, p_z = projeter_profil(profil_zone)
                    zones_invisibles.append((
                        nom_zone,
                        couleur_zone,
                        [s_z[k] for k in valides],
                        [p_z[k] for k in valides]
                    ))

                # Rendu visuel propre du Gabarit 1 (identique au rendu de ton script fixe)
                overlay = img.copy()
                nb_s = len(sections_2d)

                for idx_s in range(0, nb_s, max(1, nb_s // 12)):
                    cv2.polylines(overlay, [sections_2d[idx_s]], isClosed=True, color=(255, 0, 255), thickness=1)

                for sommet_idx in [0, 2, 3, 5]:
                    ligne = np.array([sections_2d[k][sommet_idx] for k in range(nb_s)], dtype=np.int32)
                    cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 255, 255), thickness=2)

                # --- MASQUE DE VÉGÉTATION : VERT HORS GABARIT, ROUGE SUR L'INTRUSION ---
                mask_candidates = glob.glob(os.path.join(dir_masques_veg, f"*{nom_frame}*"))
                if mask_candidates and os.path.exists(mask_candidates[0]):
                    mask_img = cv2.imread(mask_candidates[0], cv2.IMREAD_GRAYSCALE)
                    if mask_img is not None:
                        if mask_img.shape[:2] != (H, W):
                            mask_img = cv2.resize(mask_img, (W, H))

                        mask_bin = (mask_img > 120).astype(np.uint8) * 255
                        col_veg, zone_veg, pct_veg_col, masque_rouge_veg = analyser_masque_vegetation(
                            mask_bin, sections_2d, zones_invisibles, H, W
                        )

                        overlay[mask_bin > 0] = [34, 197, 94]
                        if cv2.countNonZero(masque_rouge_veg) > 0:
                            overlay[masque_rouge_veg > 0] = [0, 0, 255]

                        if zone_veg is not None:
                            hv = historique_veg_zones[zone_veg]
                            deja_vu_v = (len(hv["frames"]) > 0 and hv["frames"][-1] == i - 1)
                            hv["frames"].append(i)
                            hv["secs"].append(sec)
                            hv["pks"].append(pk_str)
                            hv["pct_max"] = max(hv["pct_max"], pct_veg_col)

                            if col_veg:
                                collision = True
                                zone_alerte_max = NOM_GABARIT_1
                                intrusion_pct = max(intrusion_pct, pct_veg_col)
                                suffixe_v = " (suite)" if deja_vu_v else " (NOUVEAU)"
                                collision_labels.append(f"Végétation{suffixe_v}")
                            elif zone_alerte_max != NOM_GABARIT_1:
                                if zone_alerte_max == "Dégagé" or "Warning" in zone_veg:
                                    zone_alerte_max = zone_veg

                cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

                # --- PIÉTONS ET VÉHICULES (TEST DANS LES 3 GABARITS) ---
                if os.path.exists(label_path):
                    with open(label_path, "r") as f:
                        lignes = [l.strip() for l in f.readlines() if l.strip()]

                    v_sol_max = np.max(v_centre)
                    v_horizon = np.min(v_centre)
                    cx_optique = W / 2.0

                    for ligne in lignes:
                        parts = ligne.split()
                        cls_id = int(parts[0])

                        type_str = "Autre"
                        if cls_id in CLASSES_PIETONS:
                            nb_personnes += 1
                            type_str = "Personne"
                        elif cls_id in CLASSES_VEHICULES:
                            nb_voitures += 1
                            type_str = "Voiture"

                        xc, yc, bw, bh = map(float, parts[1:5])
                        xmin = int((xc - bw / 2.0) * W)
                        xmax = int((xc + bw / 2.0) * W)
                        ymin = int((yc - bh / 2.0) * H)
                        ymax = int((yc + bh / 2.0) * H)
                        cx_box = (xmin + xmax) // 2
                        cy_box = (ymin + ymax) // 2

                        poly_obs = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
                        aire_obs = poly_obs.area

                        idx_prof = np.argmin(np.abs(v_centre - ymax))
                        w_rail_local = w_px[idx_prof]
                        Z_m = (focale * ECARTEMENT_RAILS_M) / max(w_rail_local, 5.0)
                        X_m = ((cx_box - cx_optique) * Z_m) / focale

                        zone_touchee = None
                        if ymax > (v_sol_max + 80) or ymax < (v_horizon - 20):
                            col_obj = False
                            pct = 0.0
                        else:
                            tranche = polys_tranches[idx_prof]
                            col_obj = tranche.intersects(poly_obs)
                            pct = (tranche.intersection(poly_obs).area / aire_obs * 100.0) if col_obj else 0.0

                            if not col_obj:
                                for nom_zone, couleur_zone, _, polys_zone in zones_invisibles:
                                    if polys_zone[idx_prof].intersects(poly_obs):
                                        zone_touchee = (nom_zone, couleur_zone)
                                        break

                        current_tracked_objects.append({
                            "bbox": [xmin, ymin, xmax, ymax],
                            "center": (cx_box, cy_box),
                            "pos_3d": (X_m, Z_m),
                            "cls_id": cls_id,
                            "type_str": type_str,
                            "collision": col_obj,
                            "zone": NOM_GABARIT_1 if col_obj else (zone_touchee[0] if zone_touchee else None),
                            "zone_couleur": (0, 0, 255) if col_obj else (zone_touchee[1] if zone_touchee else (0, 255, 0)),
                            "pct": pct,
                            "assigned_id": None,
                            "vitesse_reelle_kmh": 0.0,
                            "est_en_mouvement": False,
                            "deja_vu_collision": False
                        })

                    # Association 1-pour-1 entre frames consécutives
                    paires_candidates = []
                    for cur_idx, cur in enumerate(current_tracked_objects):
                        for prev_idx, prev in enumerate(previous_tracked_objects):
                            if cur["cls_id"] != prev["cls_id"]:
                                continue
                            iou = calculer_iou(cur["bbox"], prev["bbox"])
                            dist_px = np.hypot(cur["center"][0] - prev["center"][0],
                                               cur["center"][1] - prev["center"][1])
                            if iou >= SEUIL_IOU_MEME_OBJET or dist_px <= SEUIL_DIST_PX_MEME_OBJET:
                                score = iou * 2.0 + max(0.0, 1.0 - dist_px / SEUIL_DIST_PX_MEME_OBJET)
                                paires_candidates.append((score, cur_idx, prev_idx))

                    paires_candidates.sort(key=lambda x: x[0], reverse=True)
                    cur_associes = set()
                    prev_associes = set()

                    for score, cur_idx, prev_idx in paires_candidates:
                        if cur_idx in cur_associes or prev_idx in prev_associes:
                            continue
                        cur_associes.add(cur_idx)
                        prev_associes.add(prev_idx)

                        cur = current_tracked_objects[cur_idx]
                        prev = previous_tracked_objects[prev_idx]
                        obj_id = prev["assigned_id"]
                        cur["assigned_id"] = obj_id

                        cur_X, cur_Z = cur["pos_3d"]
                        prev_X, prev_Z = prev["pos_3d"]
                        delta_X_reel = cur_X - prev_X
                        delta_Z_reel = (cur_Z - prev_Z) + VITESSE_MS
                        vitesse_reelle_ms = np.hypot(delta_X_reel, delta_Z_reel)
                        cur["vitesse_reelle_kmh"] = vitesse_reelle_ms * 3.6
                        cur["est_en_mouvement"] = vitesse_reelle_ms >= SEUIL_VITESSE_MOUVEMENT_MS

                    for cur_idx, cur in enumerate(current_tracked_objects):
                        if cur["assigned_id"] is None:
                            cur["assigned_id"] = next_global_id
                            next_global_id += 1

                    for obj in current_tracked_objects:
                        obj_id = obj["assigned_id"]
                        if obj_id not in historique_objets:
                            historique_objets[obj_id] = {
                                "id": obj_id,
                                "type": obj["type_str"],
                                "frames_vues": [],
                                "pks_vues": [],
                                "zones_touchees": set(),
                                "frames_par_zone": {g: [] for g in noms_3_gabarits},
                                "pks_par_zone": {g: [] for g in noms_3_gabarits},
                                "frames_collision": [],
                                "secs_collision": [],
                                "pks_collision": [],
                                "pct_max": 0.0,
                                "est_mobile": False
                            }

                        hist = historique_objets[obj_id]
                        hist["frames_vues"].append(i)
                        hist["pks_vues"].append(pk_str)
                        if obj["est_en_mouvement"]:
                            hist["est_mobile"] = True

                        if obj["zone"] is not None:
                            hist["zones_touchees"].add(obj["zone"])
                            hist["frames_par_zone"][obj["zone"]].append(i)
                            hist["pks_par_zone"][obj["zone"]].append(pk_str)

                        if obj["collision"]:
                            obj["deja_vu_collision"] = len(hist["frames_collision"]) > 0
                            hist["frames_collision"].append(i)
                            hist["secs_collision"].append(sec)
                            hist["pks_collision"].append(pk_str)
                            hist["pct_max"] = max(hist["pct_max"], obj["pct"])

                            collision = True
                            zone_alerte_max = NOM_GABARIT_1
                            intrusion_pct = max(intrusion_pct, obj["pct"])
                            suffixe = " (suite)" if obj["deja_vu_collision"] else " (NOUVEAU)"
                            collision_labels.append(f"ID:{obj_id} {obj['type_str']}{suffixe}")
                        elif obj["zone"] is not None and zone_alerte_max != NOM_GABARIT_1:
                            if zone_alerte_max == "Dégagé" or "Warning" in obj["zone"]:
                                zone_alerte_max = obj["zone"]

                        xmin, ymin, xmax, ymax = obj["bbox"]
                        col_box = obj["zone_couleur"]
                        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), col_box, 2)

                        statut_dyn = f"{obj['vitesse_reelle_kmh']:.0f}km/h" if obj["est_en_mouvement"] else "Fixe"
                        tag = f"ID:{obj_id} {obj['type_str']} [{statut_dyn}]"
                        if obj["collision"]:
                            tag += f" | DANGER {obj['pct']:.0f}%"
                        elif obj["zone"] is not None:
                            tag += f" | {obj['zone'].upper()}"
                        cv2.putText(img, tag, (xmin, max(22, ymin - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_box, 2)

                    previous_tracked_objects = current_tracked_objects
                else:
                    previous_tracked_objects = []

                out_img_name = f"resultat_{nom_frame}.jpg"
                out_full_path = os.path.join(DOSSIER_ANALYSE_IMG, out_img_name)
                cv2.imwrite(out_full_path, img)
                img_annot_path = f"../{DOSSIER_ANALYSE_IMG}/{out_img_name}".replace("\\", "/")

        label_col = " + ".join(collision_labels) if collision else zone_alerte_max

        frames_data.append({
            "sec": sec,
            "frame_nom": nom_frame,
            "dist_m": round(dist_m, 1),
            "pk": pk_str,
            "collision": collision,
            "zone_alerte": zone_alerte_max,
            "collision_type": label_col,
            "intrusion_pct": round(intrusion_pct, 1),
            "nb_personnes": nb_personnes,
            "nb_voitures": nb_voitures,
            "pct_vegetation": round(pct_vegetation_frame, 1),
            "img_path": img_annot_path
        })

    # =========================================================================
    # DÉCOUPE DES INTRUSIONS UNIQUES, EXPORT CSV DES IDs & SYNTHÈSE HTML
    # =========================================================================
    intrusions_uniques = []

    for obj_id, hist in sorted(historique_objets.items()):
        f_cols = hist["frames_collision"]
        if not f_cols:
            continue

        epis_debut = 0
        for idx in range(1, len(f_cols) + 1):
            if idx == len(f_cols) or f_cols[idx] != f_cols[idx - 1] + 1:
                sub_frames = f_cols[epis_debut:idx]
                sub_secs = hist["secs_collision"][epis_debut:idx]
                sub_pks = hist["pks_collision"][epis_debut:idx]

                intrusions_uniques.append({
                    "id": f"ID:{obj_id}",
                    "type": hist["type"],
                    "frame_debut": sub_frames[0],
                    "frame_fin": sub_frames[-1],
                    "sec_debut": sub_secs[0],
                    "sec_fin": sub_secs[-1],
                    "pk_debut": sub_pks[0],
                    "pk_fin": sub_pks[-1],
                    "duree_frames": len(sub_frames),
                    "intrusion_max_pct": round(hist["pct_max"], 1)
                })
                epis_debut = idx

    hv_gab = historique_veg_zones[NOM_GABARIT_1]
    v_cols = hv_gab["frames"]
    veg_ids_gabarit = []
    if v_cols:
        epis_debut = 0
        veg_idx = 1
        for idx in range(1, len(v_cols) + 1):
            if idx == len(v_cols) or v_cols[idx] != v_cols[idx - 1] + 1:
                sub_frames = v_cols[epis_debut:idx]
                sub_secs = hv_gab["secs"][epis_debut:idx]
                sub_pks = hv_gab["pks"][epis_debut:idx]
                vid = f"VEG:{veg_idx}"
                veg_ids_gabarit.append(vid)

                intrusions_uniques.append({
                    "id": vid,
                    "type": "Végétation",
                    "frame_debut": sub_frames[0],
                    "frame_fin": sub_frames[-1],
                    "sec_debut": sub_secs[0],
                    "sec_fin": sub_secs[-1],
                    "pk_debut": sub_pks[0],
                    "pk_fin": sub_pks[-1],
                    "duree_frames": len(sub_frames),
                    "intrusion_max_pct": round(hv_gab["pct_max"], 1)
                })
                veg_idx += 1
                epis_debut = idx

    intrusions_uniques.sort(key=lambda x: (x["frame_debut"], x["id"]))

    # --- EXPORT CSV DÉTAILLÉ DES IDs PAR GABARIT ---
    lignes_csv_ids = []
    for nom_g in noms_3_gabarits:
        for oid, h in sorted(historique_objets.items()):
            if nom_g in h["zones_touchees"]:
                fz = h["frames_par_zone"][nom_g]
                pz = h["pks_par_zone"][nom_g]
                lignes_csv_ids.append({
                    "Type_Gabarit": nom_g,
                    "Index_Objet": f"ID:{oid}",
                    "Categorie": h["type"],
                    "Cinematique": "Mobile" if h["est_mobile"] else "Fixe",
                    "Nb_Frames_Zone": len(fz),
                    "Frame_Debut": fz[0],
                    "Frame_Fin": fz[-1],
                    "Frames_Exactes": ";".join(map(str, fz)),
                    "PK_Debut": pz[0],
                    "PK_Fin": pz[-1],
                    "Intrusion_Max_Pct": round(h["pct_max"], 1) if nom_g == NOM_GABARIT_1 else 0.0
                })

        hv = historique_veg_zones[nom_g]
        if hv["frames"]:
            lignes_csv_ids.append({
                "Type_Gabarit": nom_g,
                "Index_Objet": "VEG",
                "Categorie": "Végétation",
                "Cinematique": "Fixe",
                "Nb_Frames_Zone": len(hv["frames"]),
                "Frame_Debut": hv["frames"][0],
                "Frame_Fin": hv["frames"][-1],
                "Frames_Exactes": ";".join(map(str, hv["frames"])),
                "PK_Debut": hv["pks"][0],
                "PK_Fin": hv["pks"][-1],
                "Intrusion_Max_Pct": round(hv["pct_max"], 1)
            })

    chemin_csv_ids = os.path.join(DOSSIER_SORTIE, "details_index_par_gabarit.csv")
    pd.DataFrame(lignes_csv_ids).to_csv(chemin_csv_ids, index=False, encoding="utf-8-sig")
    print(f"[SUCCES] CSV détaillé des index généré : {chemin_csv_ids}")

    # --- TABLEAU RÉCAPITULATIF SYNTHÉTIQUE POUR LE HTML ---
    tableau_gabarits = []
    for nom_g in noms_3_gabarits:
        objs_g = [h for h in historique_objets.values() if nom_g in h["zones_touchees"]]
        nb_pietons = sum(1 for h in objs_g if h["type"] == "Personne")
        nb_voitures = sum(1 for h in objs_g if h["type"] == "Voiture")
        nb_mobiles = sum(1 for h in objs_g if h["est_mobile"])
        nb_veg = len(veg_ids_gabarit) if nom_g == NOM_GABARIT_1 else (1 if historique_veg_zones[nom_g]["frames"] else 0)

        frames_touchees = set()
        pks_touches = []
        for h in objs_g:
            frames_touchees.update(h["frames_par_zone"][nom_g])
            pks_touches.extend(h["pks_par_zone"][nom_g])
        frames_touchees.update(historique_veg_zones[nom_g]["frames"])
        pks_touches.extend(historique_veg_zones[nom_g]["pks"])

        pct_trajet = round((len(frames_touchees) / max(1, nb_total)) * 100.0, 1)
        intr_max = max([h["pct_max"] for h in objs_g] + [historique_veg_zones[nom_g]["pct_max"]], default=0.0)

        if pks_touches:
            pks_tries = sorted(set(pks_touches))
            pk_plage = pks_tries[0] if len(pks_tries) == 1 else f"{pks_tries[0]} → {pks_tries[-1]}"
        else:
            pk_plage = "-"

        tableau_gabarits.append({
            "gabarit": nom_g,
            "total_objets": len(objs_g) + nb_veg,
            "nb_personnes": nb_pietons,
            "nb_voitures": nb_voitures,
            "nb_vegetation": nb_veg,
            "nb_mobiles": nb_mobiles,
            "frames_pct": pct_trajet,
            "intrusion_max": round(intr_max, 1),
            "pk_zone": pk_plage
        })

    return {
        "frames": frames_data,
        "intrusions_uniques": intrusions_uniques,
        "tableau_gabarits": tableau_gabarits
    }

# =============================================================================
# 6. EXPORT PNG RECTILIGNE
# =============================================================================
def exporter_png_rectiligne(resultat, nom_fichier="trace_rectiligne.png"):
    frames_data = resultat["frames"]
    chemin_sortie = os.path.join(DOSSIER_SORTIE, nom_fichier)
    nb_frames = len(frames_data)

    px_par_sec = 26
    largeur_px = 960
    img = np.full((nb_frames * px_par_sec + 100, largeur_px, 3), 20, dtype=np.uint8)

    cx = 240
    larg_box = 44

    for i, f in enumerate(frames_data):
        y_top = 50 + i * px_par_sec
        y_bot = y_top + px_par_sec
        y_mid = (y_top + y_bot) // 2

        total_mobiles = f["nb_personnes"] + f["nb_voitures"]
        if total_mobiles > 0:
            rayon = int(larg_box / 2 + total_mobiles * 10)
            cv2.ellipse(img, (cx, y_mid), (rayon, px_par_sec // 2 + 4), 0, 0, 360, (230, 160, 20), -1)

        if f["pct_vegetation"] > 0:
            h_bar = int(px_par_sec * (min(100.0, f["pct_vegetation"]) / 100.0))
            cv2.rectangle(img, (cx - larg_box // 2 - 8, y_bot - h_bar), (cx - larg_box // 2 - 3, y_bot), (34, 197, 94), -1)

        if f["collision"]:
            col = (45, 45, 230)
        elif "Warning" in f["zone_alerte"]:
            col = (0, 165, 255)
        elif "Vigilance" in f["zone_alerte"]:
            col = (0, 220, 255)
        else:
            col = (210, 150, 40)

        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), col, -1)
        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), (255, 255, 255), 1)

        if i % 5 == 0 or f["collision"] or f["zone_alerte"] != "Dégagé":
            cv2.line(img, (cx + larg_box // 2 + 8, y_mid), (cx + larg_box // 2 + 25, y_mid), (150, 150, 150), 1)

            if f["collision"]:
                txt = f"{f['pk']} ({f['sec']}s) - DANGER: {f['collision_type']} ({f['intrusion_pct']}%)"
                col_t = (80, 80, 255)
            elif f["zone_alerte"] != "Dégagé":
                txt = f"{f['pk']} ({f['sec']}s) - {f['zone_alerte']}"
                col_t = (0, 195, 255)
            else:
                txt = f"{f['pk']} ({f['sec']}s - {f['dist_m']}m)"
                col_t = (200, 200, 200)

            cv2.putText(img, txt, (cx + larg_box // 2 + 32, y_mid + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_t, 1, cv2.LINE_AA)

    nb_u = len(resultat["intrusions_uniques"])
    cv2.putText(img, f"TRACE RECTILIGNE 3 GABARITS - {nb_u} INTRUSION(S) DANGER", (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    cv2.imwrite(chemin_sortie, img)
    print(f"[SUCCES] PNG généré : {chemin_sortie}")

# =============================================================================
# 7. DASHBOARD INTERACTIF HTML
# =============================================================================
def exporter_dashboard_interactif(resultat, nom_fichier="trace_interactif.html"):
    chemin_sortie = os.path.join(DOSSIER_SORTIE, nom_fichier)
    donnees_json = json.dumps(resultat["frames"], ensure_ascii=False)
    uniques_json = json.dumps(resultat["intrusions_uniques"], ensure_ascii=False)
    tableau_json = json.dumps(resultat["tableau_gabarits"], ensure_ascii=False)

    html_code = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Moniteur Tracé Rectiligne — 3 Gabarits</title>
    <style>
        :root {{
            --bg: #070d19;
            --surface: #131d31;
            --accent: #38bdf8;
            --danger: #ef4444;
            --safe: #22c55e;
            --border: #243552;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, sans-serif; }}
        body {{ background: var(--bg); color: #f8fafc; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
        header {{ background: var(--surface); padding: 10px 20px; border-bottom: 1px solid var(--border); font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
        .layout {{ flex: 1; display: grid; grid-template-columns: 1fr 560px; height: calc(100vh - 42px); }}
        
        .canvas-wrapper {{ position: relative; width: 100%; height: 100%; background: #0b1526; overflow: hidden; }}
        #traceCanvas {{ width: 100%; height: 100%; cursor: grab; }}
        #traceCanvas:active {{ cursor: grabbing; }}

        .toolbar {{ position: absolute; top: 12px; left: 16px; display: flex; gap: 8px; z-index: 10; }}
        .btn {{ background: var(--surface); border: 1px solid var(--border); color: #fff; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-size: 0.8rem; font-weight: 600; }}
        .btn:hover {{ background: #1e3a5f; }}

        .sidebar {{ background: var(--surface); border-left: 1px solid var(--border); padding: 12px 16px; display: flex; flex-direction: column; gap: 8px; height: 100%; overflow: hidden; }}
        .section-title {{ color: var(--accent); font-size: 0.88rem; font-weight: 700; flex-shrink: 0; display: flex; justify-content: space-between; }}
        
        .summary-table {{ width: 100%; border-collapse: collapse; background: #070d19; border: 1px solid var(--border); font-size: 0.74rem; flex-shrink: 0; }}
        .summary-table th, .summary-table td {{ border: 1px solid var(--border); padding: 5px 6px; text-align: left; }}
        .summary-table th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}

        .alerts-scroll-box {{
            background: #070d19;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 6px 8px;
            max-height: 115px;
            min-height: 54px;
            overflow-y: auto;
            flex-shrink: 0;
            font-size: 0.78rem;
        }}
        .alerts-scroll-box::-webkit-scrollbar {{ width: 6px; }}
        .alerts-scroll-box::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 3px; }}

        .img-container {{ width: 100%; height: 245px; flex-shrink: 0; background: #070d19; border: 1px solid var(--border); border-radius: 6px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
        .img-container img {{ width: 100%; height: 100%; object-fit: contain; }}
        
        .info-card {{ background: #070d19; border: 1px solid var(--border); padding: 8px 10px; border-radius: 6px; font-size: 0.80rem; line-height: 1.45; overflow-y: auto; flex: 1; }}
        .badge-alert {{ background: rgba(239,68,68,0.15); border: 1px solid #ef4444; padding: 4px 7px; border-radius: 4px; margin-top: 4px; cursor: pointer; }}
        .badge-alert:hover {{ background: rgba(239,68,68,0.28); }}
    </style>
</head>
<body>
    <header>
        <div>Vérification Visuelle : 3 Gabarits (Danger +0m | Warning +1.0m | Vigilance +2.5m)</div>
        <div style="font-weight:400; font-size:0.82rem; color:#94a3b8;">Zoom : Molette | Déplacement : Clic maintenu</div>
    </header>
    <div class="layout">
        <div class="canvas-wrapper">
            <div class="toolbar">
                <button class="btn" onclick="zoomIn()">Zoom +</button>
                <button class="btn" onclick="zoomOut()">Zoom -</button>
                <button class="btn" onclick="resetView()">Réinitialiser vue</button>
            </div>
            <canvas id="traceCanvas"></canvas>
        </div>
        <div class="sidebar">
            <div class="section-title">
                <span>Synthèse par Type de Gabarit</span>
                <span style="font-weight:400; font-size:0.74rem; color:#94a3b8;">IDs détaillés → details_index_par_gabarit.csv</span>
            </div>
            <table class="summary-table" id="gabaritTable">
                <thead>
                    <tr>
                        <th>Gabarit</th>
                        <th>Objets</th>
                        <th>Répartition</th>
                        <th>Trajet</th>
                        <th>Max</th>
                        <th>Zone PK</th>
                    </tr>
                </thead>
                <tbody></tbody>
            </table>

            <div class="section-title"><span>Intrusions Uniques Danger (<span id="countUniques">0</span>)</span></div>
            <div class="alerts-scroll-box" id="uniqueSummaryBox"></div>

            <div class="section-title"><span>Vérification de l'Image</span></div>
            <div class="img-container" id="imgBox">
                <span style="color:#64748b; font-size:0.85rem;">Cliquez sur une boîte ou une alerte</span>
            </div>
            <div class="info-card" id="infoBox">
                Sélectionnez une portion du tracé pour inspecter l'image (végétation intruse surlignée en rouge).
            </div>
        </div>
    </div>

    <script>
        const DATA = {donnees_json};
        const UNIQUES = {uniques_json};
        const TABLEAU_GAB = {tableau_json};

        const canvas = document.getElementById('traceCanvas');
        const ctx = canvas.getContext('2d');

        let zoom = 1.0;
        let panX = 0;
        let panY = 40;
        let isDragging = false;
        let startX, startY;
        let selectedIdx = null;

        const largBox = 44;
        const stepY = 28;

        function renderGabaritTable() {{
            const tbody = document.querySelector('#gabaritTable tbody');
            tbody.innerHTML = TABLEAU_GAB.map(r => {{
                const color = r.gabarit.includes('Danger') ? '#ef4444' : (r.gabarit.includes('Warning') ? '#f59e0b' : '#eab308');
                const detail = `P:${{r.nb_personnes}} V:${{r.nb_voitures}} Vég:${{r.nb_vegetation}} (${{r.nb_mobiles}} mob.)`;
                const maxTxt = r.gabarit.includes('Danger') ? `${{r.intrusion_max}}%` : '-';
                return `<tr>
                    <td style="color:${{color}}; font-weight:600;">${{r.gabarit}}</td>
                    <td style="font-weight:700;">${{r.total_objets}}</td>
                    <td>${{detail}}</td>
                    <td>${{r.frames_pct}}%</td>
                    <td>${{maxTxt}}</td>
                    <td style="color:#cbd5e1;">${{r.pk_zone}}</td>
                </tr>`;
            }}).join('');
        }}

        function renderUniqueSummary() {{
            document.getElementById('countUniques').textContent = UNIQUES.length;
            const box = document.getElementById('uniqueSummaryBox');
            if (UNIQUES.length === 0) {{
                box.innerHTML = `<div style="color:#22c55e; font-weight:600; padding:4px 0;">Aucune intrusion directe dans le Gabarit normal / Danger.</div>`;
                return;
            }}
            let html = '';
            UNIQUES.forEach(u => {{
                const dureeLabel = u.duree_frames === 1 ? "1 frame" : `${{u.duree_frames}} frames`;
                html += `<div class="badge-alert" onclick="selectFrame(${{u.frame_debut}})">
                    <strong>${{u.id}} (${{u.type}})</strong> — ${{dureeLabel}} (F${{u.frame_debut}} → F${{u.frame_fin}}) | Max : ${{u.intrusion_max_pct}}%
                </div>`;
            }});
            box.innerHTML = html;
        }}

        function resize() {{
            canvas.width = canvas.parentElement.clientWidth;
            canvas.height = canvas.parentElement.clientHeight;
            draw();
        }}

        function draw() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.save();
            ctx.translate(canvas.width / 2 + panX, panY);
            ctx.scale(zoom, zoom);

            const cx = 0;

            DATA.forEach((d, i) => {{
                const yTop = i * stepY;
                const yMid = yTop + stepY / 2;

                const totalMob = d.nb_personnes + d.nb_voitures;
                if (totalMob > 0) {{
                    const r = (largBox / 2) + (totalMob * 10);
                    ctx.beginPath();
                    ctx.ellipse(cx, yMid, r, stepY / 2 + 4, 0, 0, Math.PI * 2);
                    ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
                    ctx.fill();
                    ctx.strokeStyle = '#38bdf8';
                    ctx.stroke();
                }}

                if (d.pct_vegetation > 0) {{
                    const hBar = stepY * (Math.min(100, d.pct_vegetation) / 100);
                    ctx.fillStyle = '#22c55e';
                    ctx.fillRect(cx - largBox / 2 - 8, yTop + (stepY - hBar), 5, hBar);
                }}

                if (d.collision) {{
                    ctx.fillStyle = '#ef4444';
                }} else if (d.zone_alerte.includes('Warning')) {{
                    ctx.fillStyle = '#f59e0b';
                }} else if (d.zone_alerte.includes('Vigilance')) {{
                    ctx.fillStyle = '#eab308';
                }} else {{
                    ctx.fillStyle = '#0284c7';
                }}
                ctx.fillRect(cx - largBox / 2, yTop, largBox, stepY);

                ctx.strokeStyle = (i === selectedIdx) ? '#facc15' : 'rgba(255, 255, 255, 0.4)';
                ctx.lineWidth = (i === selectedIdx) ? 3 : 1;
                ctx.strokeRect(cx - largBox / 2, yTop, largBox, stepY);

                if (i % 5 === 0 || d.collision || d.zone_alerte !== 'Dégagé') {{
                    ctx.fillStyle = d.collision ? '#ef4444' : (d.zone_alerte !== 'Dégagé' ? '#f59e0b' : '#94a3b8');
                    ctx.font = '11px sans-serif';
                    let label = `${{d.pk}} (${{d.sec}}s)`;
                    if (d.collision) {{
                        label += ` - ⚠ ${{d.collision_type}}`;
                    }} else if (d.zone_alerte !== 'Dégagé') {{
                        label += ` - ⚡ ${{d.zone_alerte}}`;
                    }}
                    ctx.fillText(label, largBox / 2 + 14, yMid + 4);
                }}
            }});

            ctx.restore();
        }}

        function selectFrame(i) {{
            selectedIdx = i;
            draw();

            const d = DATA[i];
            const imgBox = document.getElementById('imgBox');
            const infoBox = document.getElementById('infoBox');

            if (d.img_path) {{
                imgBox.innerHTML = `<a href="${{d.img_path}}" target="_blank" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;"><img src="${{d.img_path}}" alt="${{d.frame_nom}}"></a>`;
            }} else {{
                imgBox.innerHTML = `<span style="color:#64748b; font-size:0.85rem;">Image absente (${{d.frame_nom}})</span>`;
            }}

            let statutHtml = '<span style="color:#22c55e; font-weight:700;">VOIE LIBRE</span>';
            if (d.collision) {{
                statutHtml = `<span style="color:#ef4444; font-weight:700;">DANGER / COLLISION (${{d.collision_type}})</span>`;
            }} else if (d.zone_alerte !== 'Dégagé') {{
                statutHtml = `<span style="color:#f59e0b; font-weight:700;">${{d.zone_alerte}}</span>`;
            }}

            infoBox.innerHTML = `
                <div><strong>Frame :</strong> ${{d.frame_nom}} (${{d.sec}}s) | <strong>PK :</strong> ${{d.pk}} (${{d.dist_m}} m)</div>
                <div><strong>Statut :</strong> ${{statutHtml}} | <strong>Intrusion max :</strong> ${{d.intrusion_pct}} %</div>
                <div><strong>Personnes :</strong> ${{d.nb_personnes}} | <strong>Véhicules :</strong> ${{d.nb_voitures}} | <strong>Végétation :</strong> ${{d.pct_vegetation}} %</div>
            `;
        }}

        canvas.addEventListener('click', (e) => {{
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;

            const worldX = (mouseX - (canvas.width / 2 + panX)) / zoom;
            const worldY = (mouseY - panY) / zoom;

            if (worldX >= -largBox / 2 - 20 && worldX <= largBox / 2 + 220) {{
                const idx = Math.floor(worldY / stepY);
                if (idx >= 0 && idx < DATA.length) {{
                    selectFrame(idx);
                }}
            }}
        }});

        canvas.addEventListener('wheel', (e) => {{
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.12 : 0.88;
            zoom = Math.max(0.3, Math.min(4.0, zoom * factor));
            draw();
        }});

        canvas.addEventListener('mousedown', (e) => {{
            isDragging = true;
            startX = e.clientX - panX;
            startY = e.clientY - panY;
        }});
        window.addEventListener('mouseup', () => isDragging = false);
        window.addEventListener('mousemove', (e) => {{
            if (isDragging) {{
                panX = e.clientX - startX;
                panY = e.clientY - startY;
                draw();
            }}
        }});

        function zoomIn() {{ zoom = Math.min(4.0, zoom * 1.25); draw(); }}
        function zoomOut() {{ zoom = Math.max(0.3, zoom / 1.25); draw(); }}
        function resetView() {{ zoom = 1.0; panX = 0; panY = 40; draw(); }}

        window.addEventListener('resize', resize);
        window.onload = () => {{ renderGabaritTable(); renderUniqueSummary(); resize(); if (DATA.length > 0) selectFrame(0); }};
    </script>
</body>
</html>
"""
    with open(chemin_sortie, "w", encoding="utf-8") as f:
        f.write(html_code)
    print(f"[SUCCES] Dashboard HTML interactif généré : {chemin_sortie}")

# =============================================================================
# 8. EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    resultat = traiter_donnees(
        nom_csv="trajectoire_video_3min",
        dossier_dataset="dataset_vehicules",
        dossier_veg="vegetation",
        nb_frames_max=180
    )
    exporter_png_rectiligne(resultat)
    exporter_dashboard_interactif(resultat)