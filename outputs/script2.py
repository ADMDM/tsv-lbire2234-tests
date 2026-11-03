import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES, CAMÉRA ET ODOMÉTRIE
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # Standard UIC
DISTANCE_MAX_Z = 60.0       # Portée maximale d'affichage (mètres)
NB_POINTS_IGNORE = 3        # Évite le bruit au ras du pare-brise

# Vitesse train (pour déroulement multi-frames)
VITESSE_KM_H = 80.0
INTERVALLE_TEMPS_S = 1.0
VITESSE_M_S = VITESSE_KM_H / 3.6
DELTA_S_PAR_FRAME = VITESSE_M_S * INTERVALLE_TEMPS_S  # ~22.22 m

# Profil transversal hexagonal standardisé (u = latéral X, v = vertical Y en mètres)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # Bas droit
    [ 1.5, 2.2],  # Épaulement droit
    [ 0.8, 3.2],  # Toit droit (dégagement caténaire)
    [-0.8, 3.2],  # Toit gauche
    [-1.5, 2.2],  # Épaulement gauche
    [-1.5, 0.0]   # Bas gauche
])

# =============================================================================
# 2. CHARGEMENT ET NORMALISATION DES CSV MULTI-FORMATS
# =============================================================================
def charger_et_normaliser_csv(chemin_csv):
    """
    Détecte automatiquement la structure des colonnes et l'échelle caméra.
    Retourne : (df_clean, focale, cx, cy)
    """
    if not os.path.exists(chemin_csv):
        return None, None, None, None

    df = pd.read_csv(chemin_csv)

    # Mappage automatique des colonnes
    col_u = "x_centre" if "x_centre" in df.columns else (
        "center_x_smoothed_px" if "center_x_smoothed_px" in df.columns else "center_x_px"
    )
    col_v = "y_centre" if "y_centre" in df.columns else "y_px"
    col_w = "largeur_pixels" if "largeur_pixels" in df.columns else (
        "width_smoothed_px" if "width_smoothed_px" in df.columns else "apparent_width_px"
    )
    
    # Colonne temporelle (si absente, frame unique 0)
    col_sec = "second" if "second" in df.columns else (
        "frame_index" if "frame_index" in df.columns else None
    )
    if col_sec is None:
        df["second"] = 0
        col_sec = "second"

    df_clean = pd.DataFrame({
        "second": df[col_sec].astype(int),
        "u_px": df[col_u].astype(float),
        "v_px": df[col_v].astype(float),
        "w_px": df[col_w].astype(float)
    })

    # Détection automatique de la résolution caméra
    if df_clean["u_px"].max() > 700:
        focale = 1920.0
        cx = 1105.0  # Point de fuite calibré pour annuler le faux biais latéral
        cy = 540.0
    else:
        focale = 1000.0
        cx = (df_clean["u_px"].min() + df_clean["u_px"].max()) / 2.0
        cy = 360.0

    return df_clean, focale, cx, cy

# =============================================================================
# 3. EXTRACTION DU GABARIT 3D (REPÈRE DE FRENET)
# =============================================================================
def construire_box_3d(df_norm, sec_id=0, focale=1920.0, cx=960.0, cy=540.0, profil_2d=PROFIL_HEXAGONE):
    """
    Reconstruit les points d'axe et extrude les arêtes du gabarit pour une frame donnée.
    """
    df_f = df_norm[df_norm["second"] == sec_id].sort_values("v_px", ascending=False).query("w_px > 5.0")
    if len(df_f) < (NB_POINTS_IGNORE + 5):
        return None, None

    u = df_f["u_px"].values
    v = df_f["v_px"].values
    w = df_f["w_px"].values

    # Rétro-projection métrique
    Z = (focale * ECARTEMENT_RAILS_M) / w
    X = ((u - cx) * Z) / focale
    Y = np.zeros_like(Z)  # Contrainte plan de roulement (voie au sol)

    masque = (Z <= DISTANCE_MAX_Z) & (Z > 0.5)
    pts_axe = np.column_stack([X[masque], Y[masque], Z[masque]])[NB_POINTS_IGNORE:]
    N = len(pts_axe)
    if N < 2:
        return None, None

    # Base orthonormée locale de Frenet
    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]

    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]

    up = np.array([0.0, 1.0, 0.0])
    nb_som = len(profil_2d)
    aretes = [[] for _ in range(nb_som)]

    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]
        B = np.cross(T, up)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
        V = np.cross(B, T)
        V /= np.linalg.norm(V)

        for k, (u_loc, v_loc) in enumerate(profil_2d):
            aretes[k].append(C + (u_loc * B) + (v_loc * V))

    return pts_axe, [np.array(a) for a in aretes]

# =============================================================================
# 4. FONCTION 1 : AFFICHER UN CSV DANS SON PROPRE GRAPHE (INDÉPENDANT)
# =============================================================================
def afficher_graphe_csv(nom_fichier_csv, max_frames=None, profil_2d=PROFIL_HEXAGONE):
    """
    Crée et affiche une figure Plotly 3D isolée pour un fichier CSV.
    """
    df_norm, f_cam, cx_cam, cy_cam = charger_et_normaliser_csv(nom_fichier_csv)
    if df_norm is None:
        print(f"[ERREUR] Le fichier '{nom_fichier_csv}' est introuvable.")
        return None

    secondes = sorted(df_norm["second"].unique())
    if max_frames is not None:
        secondes = secondes[:max_frames]

    fig = go.Figure()
    palette = px.colors.qualitative.Plotly
    nb_som = len(profil_2d)

    for idx, sec_id in enumerate(secondes):
        pts_axe, aretes = construire_box_3d(df_norm, sec_id=sec_id, focale=f_cam, cx=cx_cam, cy=cy_cam, profil_2d=profil_2d)
        if aretes is None:
            continue

        couleur = palette[idx % len(palette)]
        groupe = f"Frame {sec_id}"
        N = len(pts_axe)

        # Axe central
        fig.add_trace(go.Scatter3d(
            x=pts_axe[:, 0], y=pts_axe[:, 2], z=pts_axe[:, 1],
            mode="lines", line=dict(color=couleur, width=3, dash="dash"),
            name=f"Axe - {groupe}", legendgroup=groupe
        ))

        # Arêtes longitudinales
        for k in range(nb_som):
            fig.add_trace(go.Scatter3d(
                x=aretes[k][:, 0], y=aretes[k][:, 2], z=aretes[k][:, 1],
                mode="lines", line=dict(color=couleur, width=2),
                name=f"Box - {groupe}", legendgroup=groupe, showlegend=(k == 0)
            ))

        # Anneaux transversaux
        for i in range(0, N, max(1, N // 6)):
            cadre = [aretes[k][i] for k in range(nb_som)]
            cadre.append(cadre[0])
            cadre = np.array(cadre)
            fig.add_trace(go.Scatter3d(
                x=cadre[:, 0], y=cadre[:, 2], z=cadre[:, 1],
                mode="lines", line=dict(color=couleur, width=1.2),
                legendgroup=groupe, showlegend=False, hoverinfo="skip"
            ))

    fig.update_layout(
        title=f"Visualisation 3D : {nom_fichier_csv} ({len(secondes)} frame(s))",
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="X : Largeur (m)"),
            yaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Z : Profondeur (m)"),
            zaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Y : Hauteur (m)"),
            aspectmode="data"
        ),
        legend=dict(font=dict(color="white"))
    )
    fig.show()
    return fig

# =============================================================================
# 5. FONCTION 2 : SUIVI CONTINU DU TRAIN AVEC ODOMÉTRIE & RECALAGE
# =============================================================================
def tracer_suivi_continu_odometrique(nom_fichier_csv, max_frames=None, profil_2d=PROFIL_HEXAGONE):
    """
    Raccorde les frames bout à bout dans l'espace Monde le long du parcours réel
    en éliminant la zone de bruit en profondeur.
    """
    df_norm, f_cam, cx_cam, cy_cam = charger_et_normaliser_csv(nom_fichier_csv)
    if df_norm is None:
        print(f"[ERREUR] Le fichier '{nom_fichier_csv}' est introuvable.")
        return None

    secondes = sorted(df_norm["second"].unique())
    if max_frames is not None:
        secondes = secondes[:max_frames]

    fig = go.Figure()
    palette = px.colors.qualitative.Plotly
    nb_som = len(profil_2d)

    p_raccord_courant = np.array([0.0, 0.0, 0.0])
    yaw_cumule = 0.0

    for idx, sec_id in enumerate(secondes):
        pts_axe_loc, aretes_loc = construire_box_3d(df_norm, sec_id=sec_id, focale=f_cam, cx=cx_cam, cy=cy_cam, profil_2d=profil_2d)
        if pts_axe_loc is None:
            continue

        # Origine locale ramenée à (0, 0, 0)
        pts_axe_loc = pts_axe_loc - pts_axe_loc[0]

        # Orientation et positionnement dans le repère monde
        cos_y, sin_y = np.cos(yaw_cumule), np.sin(yaw_cumule)
        R_yaw = np.array([
            [ cos_y, 0.0, sin_y],
            [   0.0, 1.0,   0.0],
            [-sin_y, 0.0, cos_y]
        ])
        pts_monde_complet = (R_yaw @ pts_axe_loc.T).T + p_raccord_courant

        # Distance curviligne cumulée
        seg_dist = np.linalg.norm(np.diff(pts_monde_complet, axis=0), axis=1)
        dist_cumul = np.insert(np.cumsum(seg_dist), 0, 0.0)

        # Calcul du point de passage vers la frame suivante
        s_cible = min(DELTA_S_PAR_FRAME, dist_cumul[-1])
        p_raccord_courant = np.array([
            np.interp(s_cible, dist_cumul, pts_monde_complet[:, 0]),
            0.0,
            np.interp(s_cible, dist_cumul, pts_monde_complet[:, 2])
        ])

        # Calcul de la variation angulaire (lacet)
        idx_p = np.searchsorted(dist_cumul, s_cible)
        idx_inf = max(0, idx_p - 1)
        idx_sup = min(len(pts_monde_complet) - 1, idx_p + 1)
        T_local = pts_axe_loc[idx_sup] - pts_axe_loc[idx_inf]
        delta_yaw = np.arctan2(T_local[0], T_local[2])
        if abs(delta_yaw) < np.radians(0.5):
            delta_yaw = 0.0
        yaw_cumule += delta_yaw

        # Troncature de la queue de trajectoire (priorité aux données proches précises)
        est_derniere = (idx == len(secondes) - 1)
        if not est_derniere:
            masque = dist_cumul <= DELTA_S_PAR_FRAME
            pts_troncon = pts_monde_complet[masque]
            pts_troncon = np.vstack([pts_troncon, p_raccord_courant])
        else:
            pts_troncon = pts_monde_complet

        # Reconstruction du gabarit sur le tronçon monde
        tangentes = np.gradient(pts_troncon, axis=0)
        normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
        normes[normes == 0] = 1e-6
        T_vecs = tangentes / normes

        aretes_monde = [[] for _ in range(nb_som)]
        up = np.array([0.0, 1.0, 0.0])

        for i_pt in range(len(pts_troncon)):
            C = pts_troncon[i_pt]
            T = T_vecs[i_pt]
            B = np.cross(T, up)
            norme_B = np.linalg.norm(B)
            B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
            V = np.cross(B, T)
            V /= np.linalg.norm(V)

            for k, (u_loc, v_loc) in enumerate(profil_2d):
                aretes_monde[k].append(C + (u_loc * B) + (v_loc * V))

        aretes_monde = [np.array(a) for a in aretes_monde]

        # Tracé Plotly
        couleur = palette[idx % len(palette)]
        groupe = f"Frame {sec_id}"
        N_pts = len(pts_troncon)

        fig.add_trace(go.Scatter3d(
            x=pts_troncon[:, 0], y=pts_troncon[:, 2], z=pts_troncon[:, 1],
            mode="lines", line=dict(color=couleur, width=3),
            name=f"Axe - {groupe}", legendgroup=groupe, showlegend=False
        ))

        for k in range(nb_som):
            fig.add_trace(go.Scatter3d(
                x=aretes_monde[k][:, 0], y=aretes_monde[k][:, 2], z=aretes_monde[k][:, 1],
                mode="lines", line=dict(color=couleur, width=2),
                legendgroup=groupe, showlegend=False, hoverinfo="skip"
            ))

        for i_tranche in [0, N_pts - 1]:
            cadre = [aretes_monde[k][i_tranche] for k in range(nb_som)]
            cadre.append(cadre[0])
            cadre = np.array(cadre)
            fig.add_trace(go.Scatter3d(
                x=cadre[:, 0], y=cadre[:, 2], z=cadre[:, 1],
                mode="lines", line=dict(color=couleur, width=1.2),
                legendgroup=groupe, showlegend=False, hoverinfo="skip"
            ))

    fig.update_layout(
        title=f"Trajectoire Déroulée et Rectifiée ({nom_fichier_csv} - {len(secondes)} frames)",
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="X : Dérive latérale (m)"),
            yaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Z : Avancement réel (m)"),
            zaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Y : Hauteur (m)"),
            aspectmode="data"
        )
    )
    fig.show()
    return fig

# =============================================================================
# 6. EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    # --- Cas 1 : Ouvrir chaque CSV dans son propre graphique 3D ---
    afficher_graphe_csv("coordonnees_trajectoire_rails.csv")
    afficher_graphe_csv("coordonnees_trajectoire_rails (1).csv")

    # --- Cas 2 : Suivi continu déroulé (sur 5 frames ou sur l'entièreté avec max_frames=None) ---
    fichier_multi = "axe_brut_et_lisse_par_seconde.csv" if os.path.exists("axe_brut_et_lisse_par_seconde.csv") else "axe_par_seconde.csv"
    if os.path.exists(fichier_multi):
        # Pour dérouler toutes les frames du fichier, laissez max_frames=None
        tracer_suivi_continu_odometrique(fichier_multi, max_frames=5)

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES ET PROFILS
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # UIC
DISTANCE_MAX_Z = 55.0
NB_POINTS_IGNORE = 3

# Profil transversal hexagonal ferroviaire (u = largeur X, v = hauteur Y)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # Bas droit
    [ 1.5, 2.2],  # Épaulement droit
    [ 0.8, 3.2],  # Toit droit
    [-0.8, 3.2],  # Toit gauche
    [-1.5, 2.2],  # Épaulement gauche
    [-1.5, 0.0]   # Bas gauche
])

# =============================================================================
# 2. EXTRACTION 3D LOCALE D'UNE METHODE
# =============================================================================
def extraire_pts_3d_methode(chemin_csv, sec_id=0):
    """
    Charge n'importe quel CSV (Full HD 1080p ou YOLO 720p), détecte dynamiquement
    ses colonnes et reconstruit la trajectoire métrique locale au sol [X, Y=0, Z].
    """
    if not os.path.exists(chemin_csv):
        print(f"[AVERTISSEMENT] Fichier introuvable : {chemin_csv}")
        return None

    df = pd.read_csv(chemin_csv)

    # 1. Détection automatique et robuste des colonnes
    # Abscisse horizontale (u)
    if "center_x_smoothed_px" in df.columns:
        col_u = "center_x_smoothed_px"
    elif "center_x_px" in df.columns:
        col_u = "center_x_px"
    elif "x_centre" in df.columns:
        col_u = "x_centre"
    else:
        raise KeyError(f"Colonne du centre X introuvable dans {chemin_csv}")

    # Ordonnée verticale (v)
    if "y_px" in df.columns:
        col_v = "y_px"
    elif "y_centre" in df.columns:
        col_v = "y_centre"
    elif "y" in df.columns:
        col_v = "y"
    else:
        raise KeyError(f"Colonne verticale Y introuvable dans {chemin_csv}")

    # Largeur apparente (w)
    if "width_smoothed_px" in df.columns:
        col_w = "width_smoothed_px"
    elif "apparent_width_px" in df.columns:
        col_w = "apparent_width_px"
    elif "largeur_pixels" in df.columns:
        col_w = "largeur_pixels"
    else:
        raise KeyError(f"Colonne de largeur introuvable dans {chemin_csv}")

    # Indice temporel (frame / seconde)
    if "second" in df.columns:
        col_sec = "second"
    elif "frame" in df.columns:
        col_sec = "frame"
    elif "frame_index" in df.columns:
        col_sec = "frame_index"
    else:
        col_sec = None

    # 2. Filtrage de la frame choisie
    if col_sec is not None:
        # Si sec_id n'est pas dans les valeurs disponibles, on prend la plus proche ou la première
        valeurs_dispos = df[col_sec].unique()
        if sec_id in valeurs_dispos:
            df_f = df[df[col_sec] == sec_id].copy()
        else:
            df_f = df[df[col_sec] == valeurs_dispos[0]].copy()
    else:
        df_f = df.copy()

    # 3. Tri du bas vers le haut avec la variable détectée 'col_v' (CORRECTION DU KEYERROR)
    df_f = df_f.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_f) < (NB_POINTS_IGNORE + 5):
        return None

    u = df_f[col_u].values
    w = df_f[col_w].values

    # 4. Calibration caméra selon l'échelle de résolution
    if u.max() > 700:
        focale, cx = 1920.0, 1105.0  # Full HD calibré
    else:
        focale, cx = 1000.0, (u.min() + u.max()) / 2.0  # Format YOLO / 720p

    # 5. Rétro-projection métrique
    Z = (focale * ECARTEMENT_RAILS_M) / w
    X = ((u - cx) * Z) / focale
    Y = np.zeros_like(Z)  # Contrainte plan de voie au sol (ballast plat)

    masque = (Z <= DISTANCE_MAX_Z) & (Z > 1.0)
    pts = np.column_stack([X[masque], Y[masque], Z[masque]])
    
    if len(pts) > NB_POINTS_IGNORE + 2:
        pts = pts[NB_POINTS_IGNORE:]
    
    # Tri par profondeur Z croissante pour l'interpolation et la fusion
    pts = pts[np.argsort(pts[:, 2])]
    return pts
# =============================================================================
# 3. FONCTION DE FUSION DES VECTEURS PONDÉRÉE PAR L'ERREUR + LISSAGE
# =============================================================================
def fusionner_trajectoires_par_erreur(pts1, pts2, erreur1, erreur2, fenetre_lissage=5):
    """
    Fusionne deux trajectoires 3D en fonction de leurs taux d'erreur respectifs.
    - erreur1, erreur2 : flottants (ex: 0.10 pour 10%, 0.80 pour 80%)
    - Règle : Rejet automatique si erreur >= 0.70 face à une méthode fiable.
              Sinon, interpolation sur grille commune Z et moyenne pondérée inverse.
    """
    # 1. Cas limites ou fichiers manquants
    if pts1 is None and pts2 is None:
        return None
    if pts1 is None:
        return pts2
    if pts2 is None:
        return pts1

    # 2. Règles de rejet strictes (si l'une diverge complètement)
    SEUIL_REJET = 0.70
    if erreur1 >= SEUIL_REJET and erreur2 < 0.30:
        print(f"[FUSION] Méthode 1 rejetée (erreur {erreur1*100:.0f}% vs {erreur2*100:.0f}%).")
        return pts2
    if erreur2 >= SEUIL_REJET and erreur1 < 0.30:
        print(f"[FUSION] Méthode 2 rejetée (erreur {erreur2*100:.0f}% vs {erreur1*100:.0f}%).")
        return pts1

    # 3. Calcul des poids par l'inverse des erreurs
    eps = 1e-5
    e1 = max(erreur1, eps)
    e2 = max(erreur2, eps)
    w1 = (1.0 / e1) / ((1.0 / e1) + (1.0 / e2))
    w2 = 1.0 - w1
    print(f"[FUSION] Pondération appliquée : Méthode 1 = {w1*100:.1f}% | Méthode 2 = {w2*100:.1f}%")

    # 4. Harmonisation sur une grille de profondeur Z commune
    z_min = max(pts1[:, 2].min(), pts2[:, 2].min())
    z_max = min(pts1[:, 2].max(), pts2[:, 2].max())
    
    if z_min >= z_max:
        # Si aucun recouvrement en Z, on prend la méthode la plus fiable
        return pts1 if erreur1 <= erreur2 else pts2

    z_grille = np.linspace(z_min, z_max, num=60)
    
    # Interpolation de la position latérale X le long de la voie
    x1_interp = np.interp(z_grille, pts1[:, 2], pts1[:, 0])
    x2_interp = np.interp(z_grille, pts2[:, 2], pts2[:, 0])

    # Fusion pondérée
    x_fusion = w1 * x1_interp + w2 * x2_interp
    y_fusion = np.zeros_like(z_grille)

    # 5. Lissage de la trajectoire fusionnée (filtre moyenne glissante)
    if fenetre_lissage > 1 and len(x_fusion) >= fenetre_lissage:
        noyau = np.ones(fenetre_lissage) / fenetre_lissage
        x_fusion = np.convolve(x_fusion, noyau, mode='same')
        # Préservation des bords
        x_fusion[0] = w1 * x1_interp[0] + w2 * x2_interp[0]
        x_fusion[-1] = w1 * x1_interp[-1] + w2 * x2_interp[-1]

    pts_fusion = np.column_stack([x_fusion, y_fusion, z_grille])
    return pts_fusion

# =============================================================================
# 4. EXTRUSION DU GABARIT (FRENET) AUTOUR DU VECTEUR FUSIONNÉ
# =============================================================================
def extruder_box_autour_vecteur(pts_axe, profil_2d=PROFIL_HEXAGONE):
    """Génère les arêtes du gabarit 3D le long de l'axe central vectoriel."""
    N = len(pts_axe)
    if N < 2:
        return None

    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]

    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]

    up = np.array([0.0, 1.0, 0.0])
    nb_som = len(profil_2d)
    aretes = [[] for _ in range(nb_som)]

    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]

        B = np.cross(T, up)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B

        V = np.cross(B, T)
        V /= np.linalg.norm(V)

        for k, (u_loc, v_loc) in enumerate(profil_2d):
            aretes[k].append(C + (u_loc * B) + (v_loc * V))

    return [np.array(a) for a in aretes]

# =============================================================================
# 5. PIPELINE COMPLET ET VISUALISATION
# =============================================================================
def visualiser_fusion_et_box(csv_methode_1, csv_methode_2, err1, err2, sec_id=0):
    # A. Extraction des deux axes
    pts_m1 = extraire_pts_3d_methode(csv_methode_1, sec_id=sec_id)
    pts_m2 = extraire_pts_3d_methode(csv_methode_2, sec_id=sec_id)

    # B. Fusion intelligente par l'erreur + lissage
    pts_axe_fusion = fusionner_trajectoires_par_erreur(pts_m1, pts_m2, err1, err2)
    if pts_axe_fusion is None:
        print("[ERREUR] Impossible de calculer l'axe fusionné.")
        return

    # C. Construction du gabarit autour de l'axe fusionné
    aretes_3d = extruder_box_autour_vecteur(pts_axe_fusion)

    # D. Affichage 3D interactif
    fig = go.Figure()

    # Tracés des méthodes initiales en traits fins discontinus pour comparaison
    if pts_m1 is not None:
        fig.add_trace(go.Scatter3d(
            x=pts_m1[:, 0], y=pts_m1[:, 2], z=pts_m1[:, 1],
            mode="lines", line=dict(color="red", width=2, dash="dot"),
            name=f"Méthode 1 (Err: {err1*100:.0f}%)"
        ))
    if pts_m2 is not None:
        fig.add_trace(go.Scatter3d(
            x=pts_m2[:, 0], y=pts_m2[:, 2], z=pts_m2[:, 1],
            mode="lines", line=dict(color="blue", width=2, dash="dot"),
            name=f"Méthode 2 (Err: {err2*100:.0f}%)"
        ))

    # Axe central fusionné et lissé (jaune épais)
    fig.add_trace(go.Scatter3d(
        x=pts_axe_fusion[:, 0], y=pts_axe_fusion[:, 2], z=pts_axe_fusion[:, 1],
        mode="lines", line=dict(color="yellow", width=5),
        name="Axe Fusionné & Lissé"
    ))

    # Boîte 3D extrudée (cyan)
    for k in range(len(PROFIL_HEXAGONE)):
        fig.add_trace(go.Scatter3d(
            x=aretes_3d[k][:, 0], y=aretes_3d[k][:, 2], z=aretes_3d[k][:, 1],
            mode="lines", line=dict(color="cyan", width=2.5),
            name="Gabarit Hexagonal", showlegend=(k == 0)
        ))

    # Anneaux transversaux réguliers
    N = len(pts_axe_fusion)
    for i in range(0, N, max(1, N // 8)):
        cadre = [aretes_3d[k][i] for k in range(len(PROFIL_HEXAGONE))]
        cadre.append(cadre[0])
        cadre = np.array(cadre)
        fig.add_trace(go.Scatter3d(
            x=cadre[:, 0], y=cadre[:, 2], z=cadre[:, 1],
            mode="lines", line=dict(color="magenta", width=1.5),
            showlegend=False, hoverinfo="skip"
        ))

    fig.update_layout(
        title=f"Gabarit 3D issu de la Fusion (Err M1: {err1*100:.0f}% | Err M2: {err2*100:.0f}%)",
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="X : Largeur (m)"),
            yaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Z : Profondeur (m)"),
            zaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Y : Hauteur (m)"),
            aspectmode="data"
        ),
        legend=dict(font=dict(color="white"))
    )
    fig.show()

# =============================================================================
# 6. EXEMPLES D'EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    f1 = "axe_brut_et_lisse_par_seconde.csv"
    f2 = "trajectoire_video_complete.csv"

    # Scénario A : Deux méthodes fiables (10% chacune) -> Moyenne pondérée équitable 50/50
    print("--- Test Scénario A : Deux méthodes fiables (10% et 10%) ---")
    visualiser_fusion_et_box(f1, f2, err1=0.10, err2=0.10, sec_id=0)

    # Scénario B : Méthode 1 erratique (80%) vs Méthode 2 fiable (10%) -> Rejet de M1, conservation de M2 seule
    print("\n--- Test Scénario B : Rejet automatique (80% vs 10%) ---")
    visualiser_fusion_et_box(f1, f2, err1=0.80, err2=0.10, sec_id=0)








































    import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES, CAMÉRA ET ODOMÉTRIE
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # UIC
DISTANCE_MAX_Z = 55.0
NB_POINTS_IGNORE = 3

VITESSE_KM_H = 80.0
INTERVALLE_TEMPS_S = 1.0
VITESSE_M_S = VITESSE_KM_H / 3.6                # 22.2222 m/s
DELTA_S_PAR_FRAME = VITESSE_M_S * INTERVALLE_TEMPS_S

PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # P1 : Bas droit
    [ 1.5, 2.2],  # P2 : Épaulement droit
    [ 0.8, 3.2],  # P3 : Toit droit
    [-0.8, 3.2],  # P4 : Toit gauche
    [-1.5, 2.2],  # P5 : Épaulement gauche
    [-1.5, 0.0]   # Bas gauche
])

# =============================================================================
# 2. CHARGEMENT ET EXTRACTION LOCALE DU VECTEUR 3D
# =============================================================================
def extraire_pts_3d_sous_dataframe(df_sub):
    """
    Extrait l'axe 3D [X, Y=0, Z] à partir d'un sous-DataFrame représentant une frame.
    """
    if df_sub is None or len(df_sub) == 0:
        return None

    # Détection dynamique des colonnes
    col_u = "center_x_smoothed_px" if "center_x_smoothed_px" in df_sub.columns else (
        "center_x_px" if "center_x_px" in df_sub.columns else "x_centre"
    )
    col_v = "y_px" if "y_px" in df_sub.columns else (
        "y_centre" if "y_centre" in df_sub.columns else "y"
    )
    col_w = "width_smoothed_px" if "width_smoothed_px" in df_sub.columns else (
        "apparent_width_px" if "apparent_width_px" in df_sub.columns else "largeur_pixels"
    )

    df_clean = df_sub.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_clean) < (NB_POINTS_IGNORE + 5):
        return None

    u = df_clean[col_u].values
    w = df_clean[col_w].values

    # Calibration de la caméra selon la résolution
    if u.max() > 700:
        focale, cx = 1920.0, 1105.0  # Full HD 1080p calibré
    else:
        focale, cx = 1000.0, (u.min() + u.max()) / 2.0  # Format YOLO 720p

    # Rétro-projection métrique
    Z = (focale * ECARTEMENT_RAILS_M) / w
    X = ((u - cx) * Z) / focale
    Y = np.zeros_like(Z)  # Contrainte plan de roulement au sol

    masque = (Z <= DISTANCE_MAX_Z) & (Z > 1.0)
    pts = np.column_stack([X[masque], Y[masque], Z[masque]])

    if len(pts) > NB_POINTS_IGNORE + 2:
        pts = pts[NB_POINTS_IGNORE:]

    return pts[np.argsort(pts[:, 2])]  # Tri par Z croissant

# =============================================================================
# 3. FUSION PAR ERREUR SUR GRILLE Z ET LISSAGE
# =============================================================================
def fusionner_trajectoires(pts1, pts2, err1, err2, fenetre_lissage=5):
    """
    Fusionne deux trajectoires par moyenne pondérée inverse de l'erreur
    ou rejet si l'erreur dépasse 70%.
    """
    if pts1 is None and pts2 is None:
        return None
    if pts1 is None:
        return pts2
    if pts2 is None:
        return pts1

    # Règle de rejet si divergence
    if err1 >= 0.70 and err2 < 0.30:
        return pts2
    if err2 >= 0.70 and err1 < 0.30:
        return pts1

    # Poids pondérés inverses
    eps = 1e-5
    e1, e2 = max(err1, eps), max(err2, eps)
    w1 = (1.0 / e1) / ((1.0 / e1) + (1.0 / e2))
    w2 = 1.0 - w1

    # Grille commune en Z
    z_min = max(pts1[:, 2].min(), pts2[:, 2].min())
    z_max = min(pts1[:, 2].max(), pts2[:, 2].max())
    if z_min >= z_max:
        return pts1 if err1 <= err2 else pts2

    z_grille = np.linspace(z_min, z_max, num=60)
    x1_interp = np.interp(z_grille, pts1[:, 2], pts1[:, 0])
    x2_interp = np.interp(z_grille, pts2[:, 2], pts2[:, 0])

    x_fusion = w1 * x1_interp + w2 * x2_interp
    y_fusion = np.zeros_like(z_grille)

    # Lissage par moyenne glissante
    if fenetre_lissage > 1 and len(x_fusion) >= fenetre_lissage:
        noyau = np.ones(fenetre_lissage) / fenetre_lissage
        x_fusion = np.convolve(x_fusion, noyau, mode='same')
        x_fusion[0] = w1 * x1_interp[0] + w2 * x2_interp[0]
        x_fusion[-1] = w1 * x1_interp[-1] + w2 * x2_interp[-1]

    return np.column_stack([x_fusion, y_fusion, z_grille])

# =============================================================================
# 4. EXTRUSION DU GABARIT (FRENET)
# =============================================================================
def extruder_box_3d(pts_axe, profil_2d=PROFIL_HEXAGONE):
    N = len(pts_axe)
    if N < 2:
        return None

    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]

    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]

    up = np.array([0.0, 1.0, 0.0])
    nb_som = len(profil_2d)
    aretes = [[] for _ in range(nb_som)]

    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]
        B = np.cross(T, up)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
        V = np.cross(B, T)
        V /= np.linalg.norm(V)

        for k, (u_loc, v_loc) in enumerate(profil_2d):
            aretes[k].append(C + (u_loc * B) + (v_loc * V))

    return [np.array(a) for a in aretes]

# =============================================================================
# 5. PIPELINE COMPLET : 10 PREMIÈRES FRAMES AVEC RECALAGE MONDE CONTINU
# =============================================================================
def executer_fusion_10_premieres_frames():
    f1 = "axe_brut_et_lisse_par_seconde.csv"
    f2 = "trajectoire_video_complete.csv"

    if not os.path.exists(f1) or not os.path.exists(f2):
        print("[ERREUR] Un des fichiers CSV est manquant.")
        return

    df1 = pd.read_csv(f1)
    df2 = pd.read_csv(f2)

    # 10 premières frames de la méthode 1 (secondes 0 à 9)
    secondes_m1 = sorted(df1["second"].unique())[:10]
    print(f"[INFO] Traitement des frames {secondes_m1} (~50 frames équivalentes dans le CSV 2)...")

    # Exemples de profils d'erreurs (vous pouvez les remplacer par vos métriques calculées)
    # Ex: à la seconde 3, la méthode 1 subit une erreur de 80% (sera rejetée au profit de M2)
    erreurs_m1 = [0.10, 0.10, 0.12, 0.80, 0.10, 0.15, 0.10, 0.10, 0.10, 0.10]
    erreurs_m2 = [0.10, 0.12, 0.10, 0.10, 0.10, 0.10, 0.14, 0.10, 0.12, 0.10]

    fig = go.Figure()
    palette = px.colors.qualitative.Plotly

    p_raccord_courant = np.array([0.0, 0.0, 0.0])
    yaw_cumule = 0.0

    for idx, sec_id in enumerate(secondes_m1):
        err1 = erreurs_m1[idx]
        err2 = erreurs_m2[idx]

        # 1. Extraction frame Méthode 1
        sub_m1 = df1[df1["second"] == sec_id]
        t_sec = sub_m1["seconds"].iloc[0] if "seconds" in sub_m1.columns else (sec_id + 0.5)
        pts_loc_1 = extraire_pts_3d_sous_dataframe(sub_m1)

        # 2. Correspondance temporelle dans la Méthode 2 (frame la plus proche du timestamp)
        sub_m2_match = df2[np.isclose(df2["timestamp_s"], t_sec, atol=0.15)]
        if not sub_m2_match.empty:
            frame_m2_id = sub_m2_match["frame"].iloc[0]
            sub_m2 = df2[df2["frame"] == frame_m2_id]
        else:
            sub_m2 = df2[df2["frame"] == (idx * 5 + 1)]  # Repli sur le ratio 5 Hz
        pts_loc_2 = extraire_pts_3d_sous_dataframe(sub_m2)

        # 3. Fusion pondérée par l'erreur + lissage
        pts_loc_fusion = fusionner_trajectoires(pts_loc_1, pts_loc_2, err1, err2)
        if pts_loc_fusion is None:
            continue

        # Calage de l'origine locale à (0,0,0)
        pts_loc_fusion = pts_loc_fusion - pts_loc_fusion[0]

        # 4. Rotation et translation vers le repère Monde (continuité spatiale)
        cos_y, sin_y = np.cos(yaw_cumule), np.sin(yaw_cumule)
        R_yaw = np.array([
            [ cos_y, 0.0, sin_y],
            [   0.0, 1.0,   0.0],
            [-sin_y, 0.0, cos_y]
        ])
        pts_monde_complet = (R_yaw @ pts_loc_fusion.T).T + p_raccord_courant

        # Distance curviligne cumulée
        seg_dist = np.linalg.norm(np.diff(pts_monde_complet, axis=0), axis=1)
        dist_cumul = np.insert(np.cumsum(seg_dist), 0, 0.0)

        # Calcul du point de passage à 22.22 m (80 km/h)
        s_cible = min(DELTA_S_PAR_FRAME, dist_cumul[-1])
        p_raccord_courant = np.array([
            np.interp(s_cible, dist_cumul, pts_monde_complet[:, 0]),
            0.0,
            np.interp(s_cible, dist_cumul, pts_monde_complet[:, 2])
        ])

        # Mise à jour du cap (lacet) avec filtrage de zone morte
        idx_p = np.searchsorted(dist_cumul, s_cible)
        idx_inf = max(0, idx_p - 1)
        idx_sup = min(len(pts_monde_complet) - 1, idx_p + 1)
        T_local = pts_loc_fusion[idx_sup] - pts_loc_fusion[idx_inf]
        delta_yaw = np.arctan2(T_local[0], T_local[2])
        if abs(delta_yaw) < np.radians(0.5):
            delta_yaw = 0.0
        yaw_cumule += delta_yaw

        # Troncature de la portion incertaine (la dernière frame conserve toute sa portée)
        est_derniere = (idx == len(secondes_m1) - 1)
        if not est_derniere:
            masque = dist_cumul <= DELTA_S_PAR_FRAME
            pts_troncon = pts_monde_complet[masque]
            pts_troncon = np.vstack([pts_troncon, p_raccord_courant])
        else:
            pts_troncon = pts_monde_complet

        # 5. Extrusion de la boîte hexagonale autour du vecteur fusionné
        aretes_3d = extruder_box_3d(pts_troncon)
        couleur = palette[idx % len(palette)]
        nom_groupe = f"Frame {sec_id} (s={sec_id}s)"

        fig.add_trace(go.Scatter3d(
            x=pts_troncon[:, 0], y=pts_troncon[:, 2], z=pts_troncon[:, 1],
            mode="lines", line=dict(color=couleur, width=3),
            name=f"Axe - {nom_groupe}", legendgroup=nom_groupe
        ))

        for k in range(len(PROFIL_HEXAGONE)):
            fig.add_trace(go.Scatter3d(
                x=aretes_3d[k][:, 0], y=aretes_3d[k][:, 2], z=aretes_3d[k][:, 1],
                mode="lines", line=dict(color=couleur, width=1.8),
                legendgroup=nom_groupe, showlegend=False, hoverinfo="skip"
            ))

    fig.update_layout(
        title="Gabarit Continu Déroulé issu de la Fusion des 2 Méthodes (10 premières secondes)",
        paper_bgcolor="black",
        scene=dict(
            xaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="X : Dérive latérale (m)"),
            yaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Z : Avancement réel (m)"),
            zaxis=dict(backgroundcolor="black", color="white", gridcolor="#333333", title="Y : Hauteur (m)"),
            aspectmode="data"
        ),
        legend=dict(font=dict(color="white"))
    )
    fig.show()

if __name__ == "__main__":
    executer_fusion_10_premieres_frames()













import os
import glob
import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES DU GABARIT (UIC STANDARD)
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # Écartement métrique normalisé UIC
NB_POINTS_IGNORE = 3        # Évite le bruit au ras du capteur

# Profil transversal hexagonal standard (u = largeur latérale X, v = hauteur sol Y en mètres)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # P1 : Bas droit (sol / ballast)
    [ 1.5, 2.2],  # P2 : Épaulement droit
    [ 0.8, 3.2],  # P3 : Toit droit (dégagement caténaire)
    [-0.8, 3.2],  # P4 : Toit gauche
    [-1.5, 2.2],  # P5 : Épaulement gauche
    [-1.5, 0.0]   # P6 : Bas gauche (sol / ballast)
])

# =============================================================================
# 2. FONCTION DE TRAITEMENT ET PROJECTION PAR IMAGE
# =============================================================================
def analyser_et_projeter_frame(chemin_img, chemin_csv, chemin_label, dossier_sortie="sorties_analyse"):
    """
    Extrait le tracé des rails, projette le gabarit en 2D, décode les labels YOLO,
    calcule l'intersection à la profondeur locale de l'obstacle et génère l'image finale.
    """
    img = cv2.imread(chemin_img)
    if img is None:
        print(f"[ERREUR] Image introuvable : {chemin_img}")
        return None
    H, W = img.shape[:2]

    # --- A. Chargement et normalisation des rails ---
    if not os.path.exists(chemin_csv):
        print(f"[ERREUR] CSV introuvable : {chemin_csv}")
        return None

    df = pd.read_csv(chemin_csv)
    col_u = "x_centre" if "x_centre" in df.columns else (
        "center_x_smoothed_px" if "center_x_smoothed_px" in df.columns else "center_x_px"
    )
    col_v = "y_centre" if "y_centre" in df.columns else (
        "y_px" if "y_px" in df.columns else "y"
    )
    col_w = "largeur_pixels" if "largeur_pixels" in df.columns else (
        "width_smoothed_px" if "width_smoothed_px" in df.columns else "apparent_width_px"
    )

    df_sorted = df.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) > NB_POINTS_IGNORE:
        df_sorted = df_sorted.iloc[NB_POINTS_IGNORE:]

    # Mise à l'échelle si la résolution source diffère du standard 1280x720
    scale_x = W / 1280.0
    scale_y = H / 720.0
    u_centre = df_sorted[col_u].values * scale_x
    v_centre = df_sorted[col_v].values * scale_y
    w_px = df_sorted[col_w].values * scale_x
    echelle_px_m = w_px / ECARTEMENT_RAILS_M

    # --- B. Construction des tranches 2D du gabarit ---
    sections_2d = []
    polys_tranches = []
    for k in range(len(u_centre)):
        uc, vc, ech = u_centre[k], v_centre[k], echelle_px_m[k]
        pts_tranche = [[uc + (u_loc * ech), vc - (v_loc * ech)] for (u_loc, v_loc) in PROFIL_HEXAGONE]
        poly = Polygon(pts_tranche)
        if poly.is_valid:
            sections_2d.append(np.array(pts_tranche, dtype=np.int32))
            polys_tranches.append(poly)

    # --- C. Rendu visuel du gabarit sur un calque transparent ---
    overlay = img.copy()

    # Anneaux transversaux (couleur magenta)
    for i in range(0, len(sections_2d), max(1, len(sections_2d) // 12)):
        cv2.polylines(overlay, [sections_2d[i]], isClosed=True, color=(255, 0, 255), thickness=1)

    # Arêtes longitudinales au sol et au faîte du toit (jaune)
    for sommet_idx in [0, 2, 3, 5]:
        ligne = np.array([sections_2d[k][sommet_idx] for k in range(len(sections_2d))], dtype=np.int32)
        cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 255, 255), thickness=2)

    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # --- D. Traitement des obstacles YOLO ---
    if not os.path.exists(chemin_label):
        print(f"[AVERTISSEMENT] Label introuvable : {chemin_label}")
        return None

    with open(chemin_label, "r") as f:
        lignes = [l.strip() for l in f.readlines() if l.strip()]

    resultats_objets = []

    for ligne in lignes:
        parts = ligne.split()
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])

        # Dé-normalisation des coordonnées pixels
        xmin = int((xc - bw / 2.0) * W)
        xmax = int((xc + bw / 2.0) * W)
        ymin = int((yc - bh / 2.0) * H)
        ymax = int((yc + bh / 2.0) * H)

        poly_obs = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
        aire_obs = poly_obs.area

        # CORRECTION PERSPECTIVE : Test à la profondeur exacte des pieds (ymax)
        idx_profondeur = np.argmin(np.abs(v_centre - ymax))
        tranche_locale = polys_tranches[idx_profondeur]

        # Test d'intersection strict sur la section à cette distance
        collision = tranche_locale.intersects(poly_obs)

        if collision:
            aire_inter = tranche_locale.intersection(poly_obs).area
            pct_intrusion = (aire_inter / aire_obs) * 100.0
        else:
            aire_inter = 0.0
            pct_intrusion = 0.0

        # Tracé de la boîte d'obstacle
        couleur = (0, 0, 255) if collision else (0, 255, 0)
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), couleur, 3)

        texte_statut = f"COLLISION : {pct_intrusion:.1f}%" if collision else "DEGAGE (0%)"
        cv2.putText(img, texte_statut, (xmin - 20, max(20, ymin - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, couleur, 2)

        resultats_objets.append({
            "classe": cls_id,
            "collision": collision,
            "pourcentage": pct_intrusion,
            "aire_intersection": aire_inter,
            "bbox": [xmin, ymin, xmax, ymax]
        })

    # Sauvegarde de l'image de synthèse annotée
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_base = os.path.splitext(os.path.basename(chemin_img))[0]
    chemin_sortie = os.path.join(dossier_sortie, f"resultat_{nom_base}.jpg")
    cv2.imwrite(chemin_sortie, img)

    return resultats_objets

# =============================================================================
# 3. ANALYSE TEMPORELLE SUR LA SÉQUENCE (person1 à person10)
# =============================================================================
def executer_analyse_temporelle(nb_frames=10):
    print("=" * 72)
    print(" ANALYSE TEMPORELLE D'INTRUSION DANS LE GABARIT FERROVIAIRE")
    print("=" * 72)

    for idx in range(1, nb_frames + 1):
        nom_f = f"person{idx}"

        # Résolution automatique des fichiers
        img_path = f"{nom_f}.jpg" if os.path.exists(f"{nom_f}.jpg") else f"{nom_f}.png"
        csv_path = f"{nom_f}.csv"
        txt_path = f"{nom_f}.txt"

        # Tolérance sur les noms de labels avec extensions ou horodatages complets
        if not os.path.exists(txt_path):
            candidats = glob.glob(f"*{nom_f}*.txt")
            if candidats:
                txt_path = candidats[0]

        if not (os.path.exists(img_path) and os.path.exists(csv_path) and os.path.exists(txt_path)):
            print(f"[Frame {idx:02d}] Fichiers manquants pour {nom_f} (ignorée)")
            continue

        res = analyser_et_projeter_frame(img_path, csv_path, txt_path)
        if res:
            obs = res[0]
            statut_str = "OUI (COLLISION)" if obs["collision"] else "NON (DÉGAGÉ)"
            print(f"[Frame {idx:02d}] {nom_f:<9} | Intersection : {statut_str:<15} | Pourcentage : {obs['pourcentage']:5.1f} %")

    print("-" * 72)
    print("Toutes les images annotées sont prêtes dans le dossier : ./sorties_analyse/")

# =============================================================================
# 4. EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    executer_analyse_temporelle(nb_frames=10)
