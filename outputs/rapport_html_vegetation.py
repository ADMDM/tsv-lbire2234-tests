import os
import glob
import re
import json
from datetime import timedelta
import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

# =============================================================================
# 0. CONFIGURATION UTILISATEUR (À MODIFIER UNE SEULE FOIS ICI)
# =============================================================================
DOSSIER_DATASET = "resultats_video_vegetation_t1"                                    # Dossier contenant 'images' (et éventuellement le CSV/vidéo)
DOSSIER_IMAGES  = r"resultats_video_vegetation_t1\images"
DOSSIER_MASQUES = r"resultats_video_vegetation_t1\masks"       # Dossier contenant les masques PNG
NOM_CSV_ENTREE  = "vegetation_t1.csv"                          # Nom du CSV de trajectoire en entrée
VIDEO_ENTREE    = ""                             # Chemin ou nom de la vidéo d'entrée (laisser "" si images déjà extraites)
NOM_CSV_SORTIE  = "rapport_analyse.csv"                        # Nom du fichier CSV généré en sortie

# Paramètres complémentaires
DOSSIER_SORTIE  = "sorties_analyse_vegetation_t1"
NB_FRAMES_MAX   = 180
VITESSE_KMH     = 50.0
PK_DEPART_KM    = 10.0
FPS_EXTRACTION  = 1                                            # Nombre d'images extraites par seconde de vidéo (si VIDEO_ENTREE est utilisé)
AIRE_MIN_MASQUE_PX = 50                                        # Aire minimale en pixels d'un contour pour ignorer le bruit

CSV_REFERENCE_T0 = r"sorties_analyse_vegetation_t0\rapport_analyse.csv" # Laisser "" s'il n'y a pas de t0
PAS_TRONCON_M    = 5.0  # Regroupe les mesures par tranche de 5m pour comparer t0 et t1 au même endroit
SEUIL_DELTA_PCT  = 1.0  # Seuil minimum de variation (%) pour signaler une évolution significative

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES DU GABARIT (UIC STANDARD)
# =============================================================================
ECARTEMENT_RAILS_M = 1.435
NB_POINTS_IGNORE = 3

PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],
    [ 1.5, 2.2],
    [ 0.8, 3.2],
    [-0.8, 3.2],
    [-1.5, 2.2],
    [-1.5, 0.0]
])

def resoudre_chemin_fichier(nom_fichier, dossier_dataset, extensions=(".csv",)):
    if not nom_fichier:
        return None
    if os.path.exists(nom_fichier):
        return nom_fichier

    candidats = [nom_fichier, os.path.join(dossier_dataset, nom_fichier)]
    for ext in extensions:
        if not nom_fichier.endswith(ext):
            candidats.append(f"{nom_fichier}{ext}")
            candidats.append(os.path.join(dossier_dataset, f"{nom_fichier}{ext}"))

    for c in candidats:
        if os.path.exists(c):
            return c

    for ext in extensions:
        trouves = glob.glob(f"*{nom_fichier}*{ext}") + glob.glob(os.path.join(dossier_dataset, f"*{nom_fichier}*{ext}"))
        if trouves:
            return trouves[0]
    return None

def extraire_frames_si_video(video_entree, dossier_dataset, fps_cible=1, nb_frames_max=180):
    chemin_video = resoudre_chemin_fichier(video_entree, dossier_dataset, extensions=(".mp4", ".avi", ".mov", ".mkv"))
    if chemin_video is None:
        if video_entree:
            print(f"[INFO] Vidéo '{video_entree}' non trouvée, utilisation des images existantes dans '{dossier_dataset}/images'.")
        return

    dir_images = os.path.join(dossier_dataset, "images")
    os.makedirs(dir_images, exist_ok=True)

    cap = cv2.VideoCapture(chemin_video)
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la vidéo : {chemin_video}")
        return

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pas_frames = max(1, int(round(fps_video / fps_cible)))

    print(f"[INFO] Extraction des frames depuis '{chemin_video}' (1 frame toutes les {pas_frames} frames vidéo)...")
    frame_idx = 0
    sec_sauvegardees = 0

    while cap.isOpened() and sec_sauvegardees < nb_frames_max:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % pas_frames == 0:
            nom_img = os.path.join(dir_images, f"frame_{sec_sauvegardees:04d}.jpg")
            cv2.imwrite(nom_img, frame)
            sec_sauvegardees += 1
        frame_idx += 1

    cap.release()
    print(f"[INFO] {sec_sauvegardees} frame(s) extraite(s) dans '{dir_images}'.\n")

# =============================================================================
# 2. EXTRACTION DU VECTEUR RAIL
# =============================================================================
def extraire_points_rail(df_trajectoire, sec_id, W, H):
    if "axis_segments_json" in df_trajectoire.columns:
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

        pts = np.array(segments[0], dtype=np.float64)
        pts = pts[np.argsort(-pts[:, 1])]
        
        if len(pts) > NB_POINTS_IGNORE + 5:
            pts = pts[NB_POINTS_IGNORE:]

        u_centre = pts[:, 0]
        v_centre = pts[:, 1]

        ref_w = float(row.get("image_width_px", 1920))
        ref_h = float(row.get("image_height_px", 1080))
        
        v_horizon = np.min(v_centre) - 10.0
        pente_perspective = 360.0 / (1072.0 - 235.0)
        w_px = np.maximum(5.0, (v_centre - v_horizon) * pente_perspective)

        if W != ref_w:
            scale_x = W / ref_w
            scale_y = H / ref_h
            u_centre = u_centre * scale_x
            v_centre = v_centre * scale_y
            w_px = w_px * scale_x

        return u_centre, v_centre, w_px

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
# 3. PROJECTION ET CALCUL D'INTERSECTION PAR MASQUE PNG
# =============================================================================
def analyser_et_projeter_frame(chemin_img, df_trajectoire, chemin_masque, sec_id, dossier_sortie):
    img = cv2.imread(chemin_img)
    if img is None:
        print(f"[ERREUR] Image introuvable : {chemin_img}")
        return None
    H, W = img.shape[:2]

    u_centre, v_centre, w_px = extraire_points_rail(df_trajectoire, sec_id, W, H)
    if u_centre is None or len(u_centre) < 2:
        print(f"[AVERTISSEMENT] Trajectoire de rail insuffisante pour {os.path.basename(chemin_img)} (sec {sec_id})")
        return None

    echelle_px_m = w_px / ECARTEMENT_RAILS_M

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

    overlay = img.copy()

    # Dessin du gabarit ferroviaire
    for i in range(0, len(sections_2d), max(1, len(sections_2d) // 12)):
        cv2.polylines(overlay, [sections_2d[i]], isClosed=True, color=(255, 0, 255), thickness=1)

    for sommet_idx in [0, 2, 3, 5]:
        ligne = np.array([sections_2d[k][sommet_idx] for k in range(len(sections_2d))], dtype=np.int32)
        cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 255, 255), thickness=2)

    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Lecture et analyse du masque PNG
    resultats_objets = []
    if chemin_masque and os.path.exists(chemin_masque):
        masque = cv2.imread(chemin_masque, cv2.IMREAD_GRAYSCALE)
        if masque is not None:
            # Redimensionne le masque s'il n'a pas exactement la taille de l'image
            if masque.shape[:2] != (H, W):
                masque = cv2.resize(masque, (W, H), interpolation=cv2.INTER_NEAREST)

            # Binarisation (tout pixel > 0 est considéré comme de la végétation)
            _, masque_bin = cv2.threshold(masque, 1, 255, cv2.THRESH_BINARY)

            # Extraction des contours de chaque zone de végétation
            contours, _ = cv2.findContours(masque_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            overlay_masques = img.copy()

            for contour in contours:
                if cv2.contourArea(contour) < AIRE_MIN_MASQUE_PX or len(contour) < 3:
                    continue

                pts_contour = contour.reshape(-1, 2)
                poly_obs = Polygon(pts_contour).buffer(0)

                if not poly_obs.is_valid or poly_obs.is_empty or poly_obs.area == 0:
                    continue

                aire_obs = poly_obs.area
                xmin, ymin, bw, bh = cv2.boundingRect(contour)
                xmax = xmin + bw
                ymax = ymin + bh

                idx_profondeur = np.argmin(np.abs(v_centre - ymax))
                tranche_locale = polys_tranches[idx_profondeur]

                intrusion = tranche_locale.intersects(poly_obs)
                pct_intrusion = (tranche_locale.intersection(poly_obs).area / aire_obs * 100.0) if intrusion else 0.0

                couleur = (0, 0, 255) if intrusion else (0, 255, 0)

                # Remplissage semi-transparent + contour exact du masque
                cv2.drawContours(overlay_masques, [contour], -1, couleur, thickness=cv2.FILLED)
                cv2.drawContours(img, [contour], -1, couleur, thickness=2)

                cv2.putText(
                    img,
                    f"{'INTRUSION' if intrusion else 'DEGAGE'} ({pct_intrusion:.0f}%)",
                    (xmin, max(20, ymin - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    couleur,
                    2
                )

                resultats_objets.append({
                    "intrusion": intrusion,
                    "pourcentage": pct_intrusion,
                    "bbox": [xmin, ymin, xmax, ymax]
                })

            # Applique la transparence sur les zones remplies des masques
            cv2.addWeighted(overlay_masques, 0.25, img, 0.75, 0, img)

    os.makedirs(dossier_sortie, exist_ok=True)
    nom_base = os.path.splitext(os.path.basename(chemin_img))[0]
    chemin_sortie = os.path.join(dossier_sortie, f"resultat_{nom_base}.jpg")
    cv2.imwrite(chemin_sortie, img)

    return resultats_objets

# =============================================================================
# 4. GÉNÉRATION DU RAPPORT HTML
# =============================================================================
def generer_rapport_html(chemin_csv, chemin_html):
    df = pd.read_csv(chemin_csv)
    
    total_frames = len(df)
    df_intrusions = df[df["statut"].str.lower() == "intrusion"]
    nb_intrusions = len(df_intrusions)
    max_intrusion = df["intrusion_max_pct"].max() if not df.empty else 0.0
    
    # Comptage des aggravations / nouvelles intrusions par rapport à t0
    nb_aggravations = len(df_intrusions[df_intrusions["evolution"].isin(["AGGRAVATION", "NOUVELLE_INTRUSION"])]) if "evolution" in df.columns else 0

    cartes_incidents_html = ""
    for _, row in df_intrusions.iterrows():
        nom_img = f"resultat_{row['frame']}.jpg"
        chemin_relatif_img = f"./{nom_img}"
        
        # Badge d'évolution
        badge_evo = ""
        evo = str(row.get("evolution", ""))
        details = str(row.get("details_evolution", ""))
        bordure_carte = ""

        if evo == "AGGRAVATION":
            badge_evo = f'<span class="badge" style="background:#ea580c;">⚠️ AGGRAVATION : {details}</span>'
            bordure_carte = "border-left: 5px solid #ea580c;"
        elif evo == "NOUVELLE_INTRUSION":
            badge_evo = f'<span class="badge" style="background:#7c3aed;">🆕 {details}</span>'
            bordure_carte = "border-left: 5px solid #7c3aed;"
        elif evo == "STABLE":
            badge_evo = f'<span class="badge" style="background:#64748b;">STABLE ({details})</span>'
        elif evo == "AMELIORATION":
            badge_evo = f'<span class="badge" style="background:#16a34a;">📉 {details}</span>'

        cartes_incidents_html += f"""
        <div class="incident-card" style="{bordure_carte}">
            <div class="incident-header">
                <span class="badge badge-danger">INTRUSION</span>
                {badge_evo}
                <div style="margin-top: 6px;">
                    <strong>Position :</strong> <span style="font-weight: bold; color: #0284c7;">{row['pk']}</span> (+{row['distance_parcourue_m']} m) |
                    <strong>Frame :</strong> {row['frame']} | 
                    <strong>Timestamp :</strong> {row['timestamp']} |
                    <strong>Intrusion t1 :</strong> <span style="color: #b91c1c; font-weight: bold;">{row['intrusion_max_pct']}%</span>
                </div>
            </div>
            <div class="incident-body">
                <a href="{chemin_relatif_img}" target="_blank">
                    <img src="{chemin_relatif_img}" alt="Apercu {row['frame']}" loading="lazy"/>
                </a>
                <p class="legend">Cliquer sur l'image pour l'ouvrir en taille reelle.</p>
            </div>
        </div>
        """

    if nb_intrusions > 0:
        contenu_incidents = cartes_incidents_html
    else:
        contenu_incidents = '<div class="empty-state">Aucune intrusion détectée sur l\'ensemble des frames. Voie 100% dégagée.</div>'

    html_content = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Rapport Intrusions & Évolution (t0 vs t1)</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 24px; }}
        .container {{ max-width: 1100px; margin: 0 auto; }}
        h1 {{ margin-bottom: 8px; color: #0f172a; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 24px 0; }}
        .kpi-card {{ background: #fff; padding: 18px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .kpi-title {{ font-size: 0.85rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; }}
        .kpi-value {{ font-size: 1.8rem; font-weight: 700; margin-top: 6px; color: #0f172a; }}
        .kpi-value.danger {{ color: #dc2626; }}
        .kpi-value.warning {{ color: #ea580c; }}
        .incident-card {{ background: #fff; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 24px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.04); }}
        .incident-header {{ background: #f1f5f9; padding: 12px 18px; font-size: 0.95rem; border-bottom: 1px solid #e2e8f0; }}
        .incident-body {{ padding: 16px; text-align: center; }}
        .incident-body img {{ max-width: 70%; max-height: 380px; border-radius: 6px; border: 1px solid #cbd5e1; }}
        .legend {{ font-size: 0.8rem; color: #64748b; margin-top: 6px; }}
        .badge {{ padding: 4px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; color: #fff; display: inline-block; margin-right: 6px; }}
        .badge-danger {{ background: #dc2626; }}
        .empty-state {{ background: #fff; padding: 32px; text-align: center; border-radius: 8px; border: 1px dashed #cbd5e1; color: #16a34a; font-weight: 600; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Rapport Intrusions & Évolution Végétation</h1>
        <p style="color: #64748b;">Détection d'intrusions dans le gabarit et suivi d'évolution temporelle (t0 vs t1).</p>
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Frames analysées</div>
                <div class="kpi-value">{total_frames}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Intrusions détectées (t1)</div>
                <div class="kpi-value {'danger' if nb_intrusions > 0 else ''}">{nb_intrusions}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Aggravations / Nouvelles</div>
                <div class="kpi-value {'warning' if nb_aggravations > 0 else ''}">{nb_aggravations}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Intrusion maximale</div>
                <div class="kpi-value {'danger' if max_intrusion > 0 else ''}">{max_intrusion:.1f}%</div>
            </div>
        </div>
        <h2>Détail des Intrusions ({nb_intrusions})</h2>
        {contenu_incidents}
    </div>
</body>
</html>
"""
    with open(chemin_html, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[SUCCÈS] Rapport visuel HTML prêt : {chemin_html}")

# =============================================================================
# 5. EXÉCUTION DU DATASET
# =============================================================================
def tri_naturel(chaine):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', chaine)]

def executer_analyse_complete(
    dossier_dataset,
    dossier_images,
    dossier_masques,
    nom_csv_entree,
    video_entree,
    nom_csv_sortie,
    dossier_sortie,
    nb_frames,
    vitesse_kmh,
    pk_depart_km,
    csv_reference_t0=""
):

# --- CHARGEMENT DE L'HISTORIQUE T0 ---
    historique_t0 = {}
    if csv_reference_t0 and os.path.exists(csv_reference_t0):
        df_t0 = pd.read_csv(csv_reference_t0)
        for _, row_t0 in df_t0.iterrows():
            # Recalcul ou récupération du tronçon spatial pour t0
            pk_m_t0 = int(round((row_t0["pk_km"] - int(row_t0["pk_km"])) * 1000))
            m_troncon_t0 = int(round(pk_m_t0 / PAS_TRONCON_M) * PAS_TRONCON_M)
            troncon_t0 = f"PK {int(row_t0['pk_km'])}+{m_troncon_t0:03d}"
            
            # On conserve l'intrusion maximale observée à t0 sur ce tronçon
            val_t0 = float(row_t0["intrusion_max_pct"]) if str(row_t0["statut"]).lower() == "intrusion" else 0.0
            historique_t0[troncon_t0] = max(historique_t0.get(troncon_t0, 0.0), val_t0)
        print(f"[INFO] Référence t0 chargée ({len(historique_t0)} tronçons) depuis : {csv_reference_t0}")
    elif csv_reference_t0:
        print(f"[AVERTISSEMENT] Fichier t0 introuvable : {csv_reference_t0}. Analyse sans comparaison.")

    # Résolution du dossier des masques (chemin direct ou relatif à dossier_dataset)
    dir_masks = dossier_masques if os.path.exists(dossier_masques) else os.path.join(dossier_dataset, dossier_masques)
    dir_images = dossier_images if os.path.exists(dossier_images) else os.path.join(dossier_dataset, dossier_images)

    print("=" * 75)
    print(f" ANALYSE GABARIT FERROVIAIRE | TRAJECTOIRE : '{nom_csv_entree}'")
    print(f" IMAGES : {dir_images}")
    print(f" MASQUES : {dir_masks}")
    print("=" * 75)

    # 1. Extraction éventuelle depuis la vidéo d'entrée
    extraire_frames_si_video(video_entree, dossier_dataset, fps_cible=FPS_EXTRACTION, nb_frames_max=nb_frames)

    # 2. Chargement du CSV de trajectoire
    chemin_csv_entree = resoudre_chemin_fichier(nom_csv_entree, dossier_dataset, extensions=(".csv",))
    if chemin_csv_entree is None:
        raise FileNotFoundError(f"Impossible de localiser le CSV '{nom_csv_entree}' dans '.' ou '{dossier_dataset}'.")

    print(f"[INFO] Trajectoire rails chargée depuis : {chemin_csv_entree}")
    df_trajectoire = pd.read_csv(chemin_csv_entree)

    # 3. Construction automatique des chemins de sortie
    nom_csv_sortie_propre = nom_csv_sortie if nom_csv_sortie.endswith(".csv") else f"{nom_csv_sortie}.csv"
    chemin_csv_sortie = (
        nom_csv_sortie_propre if os.path.dirname(nom_csv_sortie_propre) 
        else os.path.join(dossier_sortie, nom_csv_sortie_propre)
    )
    chemin_html_sortie = os.path.splitext(chemin_csv_sortie)[0] + ".html"

    fichiers_images = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        fichiers_images.extend(glob.glob(os.path.join(dir_images, ext)))
    fichiers_images = sorted(fichiers_images, key=tri_naturel)

    if not fichiers_images:
        print(f"[ERREUR] Aucune image trouvée dans : {dir_images}")
        return

    if not os.path.exists(dir_masks):
        print(f"[ERREUR] Dossier des masques introuvable : {dir_masks}")
        return

    total = min(len(fichiers_images), nb_frames)
    print(f"[INFO] {len(fichiers_images)} image(s) trouvée(s) | Traitement des {total} premières frames.\n")

    donnees_csv = []

    for idx, img_path in enumerate(fichiers_images[:total], start=1):
        nom_base = os.path.splitext(os.path.basename(img_path))[0]

        # Recherche du masque PNG correspondant (ex: frame_0001.png ou *frame_0001*.png)
        mask_path = os.path.join(dir_masks, f"{nom_base}.png")
        if not os.path.exists(mask_path):
            candidats = glob.glob(os.path.join(dir_masks, f"*{nom_base}*.png"))
            mask_path = candidats[0] if candidats else None

        if mask_path is None or not os.path.exists(mask_path):
            print(f"[{idx:03d}/{total}] Masque PNG manquant pour {nom_base} (ignorée)")
            continue

        chiffres = re.findall(r'\d+', nom_base)
        sec_id = int(chiffres[-1]) if chiffres else (idx - 1)

        res = analyser_et_projeter_frame(
            chemin_img=img_path,
            df_trajectoire=df_trajectoire,
            chemin_masque=mask_path,
            sec_id=sec_id,
            dossier_sortie=dossier_sortie
        )


        if res is not None:
            intrusions = [o for o in res if o["intrusion"]]
            a_intrusion = len(intrusions) > 0

            statut = "intrusion" if a_intrusion else "dégagé"
            max_pct = max((o["pourcentage"] for o in intrusions), default=0.0)
            timestamp_formatte = str(timedelta(seconds=sec_id))

            distance_parcourue_m = (vitesse_kmh / 3.6) * sec_id
            pk_actuel = pk_depart_km + (vitesse_kmh * (sec_id / 3600.0))
            
            pk_km = int(pk_actuel)
            pk_m = int(round((pk_actuel - pk_km) * 1000))
            pk_formate = f"PK {pk_km}+{pk_m:03d}"

            # Discrétisation spatiale (ex: PK 10+015)
            m_troncon = int(round(pk_m / PAS_TRONCON_M) * PAS_TRONCON_M)
            pk_troncon = f"PK {pk_km}+{m_troncon:03d}"

            # --- COMPARAISON AVEC T0 ---
            pct_t0 = historique_t0.get(pk_troncon, None)
            delta_pct = None
            evolution_statut = "NON_COMPARE"
            message_evo = ""

            if pct_t0 is not None:
                delta_pct = round(max_pct - pct_t0, 2)
                if a_intrusion and pct_t0 == 0.0:
                    evolution_statut = "NOUVELLE_INTRUSION"
                    message_evo = f"Nouvelle intrusion (0.0% -> {max_pct:.1f}%)"
                elif delta_pct > SEUIL_DELTA_PCT:
                    evolution_statut = "AGGRAVATION"
                    message_evo = f"Passage de {pct_t0:.1f}% à {max_pct:.1f}% (+{delta_pct:.1f}%)"
                elif delta_pct < -SEUIL_DELTA_PCT:
                    evolution_statut = "AMELIORATION"
                    message_evo = f"Passage de {pct_t0:.1f}% à {max_pct:.1f}% ({delta_pct:.1f}%)"
                elif a_intrusion:
                    evolution_statut = "STABLE"
                    message_evo = f"Stable (~{max_pct:.1f}%)"
                else:
                    evolution_statut = "DEGAGE"

            statut_console = f"OUI ({len(intrusions)} intrusion(s))" if a_intrusion else "NON (DÉGAGÉ)"
            info_evo_console = f" | {message_evo}" if message_evo and evolution_statut in ("AGGRAVATION", "NOUVELLE_INTRUSION") else ""
            print(f"[{idx:03d}/{total}] {nom_base:<20} | {pk_formate} | Intrusion : {max_pct:5.1f}%{info_evo_console}")

            donnees_csv.append({
                "frame": nom_base,
                "frame_id": sec_id,
                "timestamp_sec": sec_id,
                "timestamp": timestamp_formatte,
                "distance_parcourue_m": round(distance_parcourue_m, 1),
                "pk": pk_formate,
                "pk_troncon": pk_troncon,
                "pk_km": round(pk_actuel, 3),
                "statut": statut,
                "intrusion_t0_pct": round(pct_t0, 2) if pct_t0 is not None else "",
                "intrusion_max_pct": round(max_pct, 2),
                "delta_pct": delta_pct if delta_pct is not None else "",
                "evolution": evolution_statut,
                "details_evolution": message_evo
            })

    if donnees_csv:
        os.makedirs(os.path.dirname(chemin_csv_sortie), exist_ok=True)
        df_resultats = pd.DataFrame(donnees_csv)
        df_resultats.to_csv(chemin_csv_sortie, index=False, encoding="utf-8")
        print("-" * 75)
        print(f"[SUCCÈS] Rapport CSV généré : {chemin_csv_sortie}")
        
        generer_rapport_html(chemin_csv=chemin_csv_sortie, chemin_html=chemin_html_sortie)

    print(f"Toutes les images annotées sont sauvegardées dans : ./{dossier_sortie}/")

if __name__ == "__main__":
    executer_analyse_complete(
        dossier_dataset=DOSSIER_DATASET,
        dossier_images=DOSSIER_IMAGES,
        dossier_masques=DOSSIER_MASQUES,
        nom_csv_entree=NOM_CSV_ENTREE,
        video_entree=VIDEO_ENTREE,
        nom_csv_sortie=NOM_CSV_SORTIE,
        dossier_sortie=DOSSIER_SORTIE,
        nb_frames=NB_FRAMES_MAX,
        vitesse_kmh=VITESSE_KMH,
        pk_depart_km=PK_DEPART_KM,
        csv_reference_t0=CSV_REFERENCE_T0
    )
