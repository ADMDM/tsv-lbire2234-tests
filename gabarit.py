import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES FIXES DU FICHIER, CAMÉRA ET ODOMÉTRIE
# =============================================================================
FICHIER_CSV = "axe_brut_et_lisse_par_seconde.csv"
if not os.path.exists(FICHIER_CSV):
    FICHIER_CSV = "axe_par_seconde.csv"

# --- Odométrie et vitesse ---
VITESSE_KM_H = 80.0
INTERVALLE_TEMPS_S = 1.0
VITESSE_M_S = VITESSE_KM_H / 3.6                # 22.2222 m/s
DELTA_S_PAR_FRAME = VITESSE_M_S * INTERVALLE_TEMPS_S  # 22.22 m le long des rails

# --- Caméra et voie ---
LARGEUR_IMG = 1920.0
HAUTEUR_IMG = 1080.0
FOCALE = 1920.0
CX = LARGEUR_IMG / 2.0  # 960.0
CY = HAUTEUR_IMG / 2.0  # 540.0
ECARTEMENT_RAILS_M = 1.435  # UIC
DISTANCE_MAX_Z = 55.0       # Portée max par frame
NB_POINTS_IGNORE = 3        # Évite le bruit au ras du pare-brise

# Pose caméra : tangage compensateur vers le bas
ANGLE_PITCH_DEG = -14.0
HAUTEUR_CAM_M = 3.38

# Profil hexagonal ferroviaire (u = décalage latéral X, v = hauteur sol Y)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # P1 : Bas droit
    [ 1.5, 2.2],  # P2 : Épaulement droit
    [ 0.8, 3.2],  # P3 : Toit biseauté droit
    [-0.8, 3.2],  # P4 : Toit biseauté gauche
    [-1.5, 2.2],  # P5 : Épaulement gauche
    [-1.5, 0.0]   # P6 : Bas gauche
])

# =============================================================================
# 2. EXTRACTION ET REDRESSEMENT D'UNE FRAME DANS SON REPÈRE LOCAL
# =============================================================================
df_total = pd.read_csv(FICHIER_CSV)

def extraire_trajectoire_locale(df_global, sec_id):
    """Calcule l'axe 3D local de la frame redressé au sol (origine ramenée à 0,0,0)."""
    df_sec = df_global[df_global["second"] == sec_id].copy()
    if len(df_sec) == 0:
        return None
    
    col_u = "center_x_smoothed_px" if "center_x_smoothed_px" in df_sec.columns else "center_x_px"
    col_w = "width_smoothed_px" if "width_smoothed_px" in df_sec.columns else "apparent_width_px"
    
    df_sorted = df_sec.sort_values("y_px", ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) < (NB_POINTS_IGNORE + 5):
        return None
    
    u_px = df_sorted[col_u].values
    v_px = df_sorted["y_px"].values
    w_px = df_sorted[col_w].values
    
    # Rétro-projection métrique caméra
    Z_cam = (FOCALE * ECARTEMENT_RAILS_M) / w_px
    X_cam = ((u_px - CX) * Z_cam) / FOCALE
    Y_cam = -((v_px - CY) * Z_cam) / FOCALE
    
    # Redressement de tangage
    theta = np.radians(ANGLE_PITCH_DEG)
    X_loc = X_cam
    Y_loc = Y_cam * np.cos(theta) + Z_cam * np.sin(theta) + HAUTEUR_CAM_M
    Z_loc = -Y_cam * np.sin(theta) + Z_cam * np.cos(theta)
    
    masque = (Z_loc <= DISTANCE_MAX_Z) & (Z_loc > 0.5)
    pts = np.column_stack([X_loc[masque], Y_loc[masque], Z_loc[masque]])[NB_POINTS_IGNORE:]
    
    if len(pts) < 2:
        return None
    
    # Ramène l'origine du premier point de cette détection à (0, 0, 0) local
    pts_zero = pts - pts[0]
    return pts_zero

# =============================================================================
# 3. EXTRUSION DU GABARIT LE LONG D'UN AXE 3D (FRENET)
# =============================================================================
def extruder_box_3d(pts_axe, profil_2d=PROFIL_HEXAGONE):
    """Extrude les sommets de la boîte hexagonale le long d'un axe 3D."""
    N = len(pts_axe)
    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]
    
    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]
            
    up_monde = np.array([0.0, 1.0, 0.0])
    nb_som = len(profil_2d)
    aretes = [[] for _ in range(nb_som)]
    
    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]
        
        B = np.cross(T, up_monde)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
        
        V = np.cross(B, T)
        V /= np.linalg.norm(V)
        
        for k in range(nb_som):
            u_loc, v_loc = profil_2d[k]
            aretes[k].append(C + (u_loc * B) + (v_loc * V))
            
    return [np.array(a) for a in aretes]

# =============================================================================
# 4. RECALAGE EN CHAÎNE DANS LE REPÈRE MONDE (X, Y, Z + CAP / YAW)
# =============================================================================
frames_a_afficher = [0, 1, 2, 3]
palette = px.colors.qualitative.Plotly
fig = go.Figure()

# Dictionnaire stockant les trajectoires absolues dans le repère Monde
trajectoires_monde = {}

for idx, sec_id in enumerate(frames_a_afficher):
    pts_loc = extraire_trajectoire_locale(df_total, sec_id)
    if pts_loc is None:
        continue
    
    if idx == 0:
        # La Frame 0 définit l'origine et l'axe initial du Monde
        pts_monde = pts_loc
        P_courant = pts_monde[0]
        yaw_courant = 0.0
    else:
        # 1. On interroge la frame précédente pour trouver le point à la distance parcourue
        pts_prec = trajectoires_monde[frames_a_afficher[idx - 1]]
        
        # Distance curviligne cumulée le long de la frame précédente
        seg_dist = np.linalg.norm(np.diff(pts_prec, axis=0), axis=1)
        dist_cumul = np.insert(np.cumsum(seg_dist), 0, 0.0)
        
        # Cible : où se trouve le train au bout de DELTA_S_PAR_FRAME sur la frame d'avant
        s_cible = min(DELTA_S_PAR_FRAME, dist_cumul[-1])
        
        # Position exacte de raccordement (X, Y, Z) interpolée
        p_raccord = np.array([
            np.interp(s_cible, dist_cumul, pts_prec[:, 0]),
            np.interp(s_cible, dist_cumul, pts_prec[:, 1]),
            np.interp(s_cible, dist_cumul, pts_prec[:, 2])
        ])
        
        # Direction tangente (cap horizontal yaw) au point de raccordement
        idx_proche = np.searchsorted(dist_cumul, s_cible)
        idx_inf = max(0, idx_proche - 1)
        idx_sup = min(len(pts_prec) - 1, idx_proche + 1)
        T_raccord = pts_prec[idx_sup] - pts_prec[idx_inf]
        norme_T = np.linalg.norm(T_raccord)
        if norme_T > 1e-6:
            T_raccord /= norme_T
        else:
            T_raccord = np.array([0.0, 0.0, 1.0])
            
        # Angle de virage horizontal (lacet / yaw dans le plan X-Z)
        yaw_angle = np.arctan2(T_raccord[0], T_raccord[2])
        
        # 2. Rotation de la frame courante selon le cap du train au raccordement
        cos_y, sin_y = np.cos(yaw_angle), np.sin(yaw_angle)
        R_yaw = np.array([
            [ cos_y, 0.0, sin_y],
            [   0.0, 1.0,   0.0],
            [-sin_y, 0.0, cos_y]
        ])
        
        # Application : rotation + translation au point précis (X, Y, Z) de jonction
        pts_monde = (R_yaw @ pts_loc.T).T + p_raccord
        
    trajectoires_monde[sec_id] = pts_monde
    
    # Génération des 6 arêtes du gabarit à partir de l'axe raccordé
    aretes_3d = extruder_box_3d(pts_monde)
    
    # -------------------------------------------------------------------------
    # Tracé Plotly
    # -------------------------------------------------------------------------
    couleur = palette[idx % len(palette)]
    N = len(pts_monde)
    nom_groupe = f"Frame {sec_id}"
    
    # Axe central
    fig.add_trace(go.Scatter3d(
        x=pts_monde[:, 0], y=pts_monde[:, 2], z=pts_monde[:, 1],
        mode='lines', line=dict(color=couleur, width=3, dash='dash'),
        name=f"Axe - {nom_groupe}", legendgroup=nom_groupe
    ))
    
    # Arêtes longitudinales de la boîte
    for k in range(len(PROFIL_HEXAGONE)):
        fig.add_trace(go.Scatter3d(
            x=aretes_3d[k][:, 0], y=aretes_3d[k][:, 2], z=aretes_3d[k][:, 1],
            mode='lines', line=dict(color=couleur, width=2),
            name=f"Box - {nom_groupe}", legendgroup=nom_groupe,
            showlegend=(k == 0)
        ))
        
    # Anneaux transversaux réguliers
    for i in range(0, N, max(1, N // 6)):
        cadre = [aretes_3d[k][i] for k in range(len(PROFIL_HEXAGONE))]
        cadre.append(cadre[0])
        cadre = np.array(cadre)
        fig.add_trace(go.Scatter3d(
            x=cadre[:, 0], y=cadre[:, 2], z=cadre[:, 1],
            mode='lines', line=dict(color=couleur, width=1.2),
            legendgroup=nom_groupe, showlegend=False, hoverinfo='skip'
        ))

# =============================================================================
# 5. CONFIGURATION DE LA SCÈNE 3D
# =============================================================================
fig.update_layout(
    title=f"Raccordement Continu Multi-Frames (V = {VITESSE_KM_H} km/h, ΔS = {DELTA_S_PAR_FRAME:.2f} m le long des virages)",
    paper_bgcolor='black',
    scene=dict(
        xaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='X : Largeur / Virage (m)'),
        yaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Z : Distance le long de la voie (m)'),
        zaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Y : Hauteur (m)'),
        aspectmode='data'
    ),
    legend=dict(font=dict(color='white'))
)

fig.show()


























































import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES ET CALIBRATION DE L'AXE CAMÉRA
# =============================================================================
FICHIER_CSV = "axe_brut_et_lisse_par_seconde.csv"
if not os.path.exists(FICHIER_CSV):
    FICHIER_CSV = "axe_par_seconde.csv"

# --- Odométrie et vitesse ---
VITESSE_KM_H = 80.0
INTERVALLE_TEMPS_S = 1.0
VITESSE_M_S = VITESSE_KM_H / 3.6
DELTA_S_PAR_FRAME = VITESSE_M_S * INTERVALLE_TEMPS_S

# --- Paramètres caméra corrigés ---
LARGEUR_IMG = 1920.0
HAUTEUR_IMG = 1080.0
FOCALE = 1920.0

# CORRECTION CLÉ 1 : Le point de fuite réel de vos données est à 1105 px (et non 960)
CX_REEL = 1105.0  # Annule la courbure fantôme permanente
CY_REEL = 540.0

ECARTEMENT_RAILS_M = 1.435
DISTANCE_MAX_Z = 55.0
NB_POINTS_IGNORE = 3

# Correction de tangage (pitch)
ANGLE_PITCH_DEG = -14.0
HAUTEUR_CAM_M = 3.38

# Profil hexagonal ferroviaire (u = largeur X, v = hauteur Y)
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],
    [ 1.5, 2.2],
    [ 0.8, 3.2],
    [-0.8, 3.2],
    [-1.5, 2.2],
    [-1.5, 0.0]
])

# =============================================================================
# 2. CHARGEMENT DU FICHIER ET EXTRACTION LOCALE SANS BIAIS
# =============================================================================
df_total = pd.read_csv(FICHIER_CSV)

def extraire_trajectoire_locale(df_global, sec_id):
    df_sec = df_global[df_global["second"] == sec_id].copy()
    if len(df_sec) == 0:
        return None
    
    col_u = "center_x_smoothed_px" if "center_x_smoothed_px" in df_sec.columns else "center_x_px"
    col_w = "width_smoothed_px" if "width_smoothed_px" in df_sec.columns else "apparent_width_px"
    
    df_sorted = df_sec.sort_values("y_px", ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) < (NB_POINTS_IGNORE + 5):
        return None
    
    u_px = df_sorted[col_u].values
    v_px = df_sorted["y_px"].values
    w_px = df_sorted[col_w].values
    
    # Rétro-projection en utilisant le centre réel calibré
    Z_cam = (FOCALE * ECARTEMENT_RAILS_M) / w_px
    X_cam = ((u_px - CX_REEL) * Z_cam) / FOCALE
    Y_cam = -((v_px - CY_REEL) * Z_cam) / FOCALE
    
    # Redressement de tangage
    theta = np.radians(ANGLE_PITCH_DEG)
    X_loc = X_cam
    Y_loc = Y_cam * np.cos(theta) + Z_cam * np.sin(theta) + HAUTEUR_CAM_M
    Z_loc = -Y_cam * np.sin(theta) + Z_cam * np.cos(theta)
    
    # CORRECTION CLÉ 2 : Contrainte de planéité (la voie reste au niveau du ballast Y = 0)
    Y_loc = np.zeros_like(Y_loc)
    
    masque = (Z_loc <= DISTANCE_MAX_Z) & (Z_loc > 0.5)
    pts = np.column_stack([X_loc[masque], Y_loc[masque], Z_loc[masque]])[NB_POINTS_IGNORE:]
    
    if len(pts) < 2:
        return None
    
    return pts - pts[0]

# =============================================================================
# 3. EXTRUSION DU GABARIT (FRENET)
# =============================================================================
def extruder_box_3d(pts_axe, profil_2d=PROFIL_HEXAGONE):
    N = len(pts_axe)
    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]
    
    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]
            
    up_monde = np.array([0.0, 1.0, 0.0])
    nb_som = len(profil_2d)
    aretes = [[] for _ in range(nb_som)]
    
    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]
        
        B = np.cross(T, up_monde)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
        
        V = np.cross(B, T)
        V /= np.linalg.norm(V)
        
        for k in range(nb_som):
            u_loc, v_loc = profil_2d[k]
            aretes[k].append(C + (u_loc * B) + (v_loc * V))
            
    return [np.array(a) for a in aretes]

# =============================================================================
# 4. RECALAGE MONDE SANS DÉRIVE ANGULAIRE
# =============================================================================
toutes_les_secondes = sorted(df_total["second"].unique())[:5]
print(f"[INFO] Traitement des {len(toutes_les_secondes)} frames avec CX = {CX_REEL} px...")

fig = go.Figure()
palette = px.colors.qualitative.Plotly

p_raccord_courant = np.array([0.0, 0.0, 0.0])
yaw_cumule = 0.0

for idx, sec_id in enumerate(toutes_les_secondes):
    pts_loc = extraire_trajectoire_locale(df_total, sec_id)
    if pts_loc is None:
        continue
    
    # Rotation horizontale selon le cap réel cumulé
    cos_y, sin_y = np.cos(yaw_cumule), np.sin(yaw_cumule)
    R_yaw = np.array([
        [ cos_y, 0.0, sin_y],
        [   0.0, 1.0,   0.0],
        [-sin_y, 0.0, cos_y]
    ])
    pts_monde_complet = (R_yaw @ pts_loc.T).T + p_raccord_courant

    seg_dist = np.linalg.norm(np.diff(pts_monde_complet, axis=0), axis=1)
    dist_cumul = np.insert(np.cumsum(seg_dist), 0, 0.0)
    
    s_cible = min(DELTA_S_PAR_FRAME, dist_cumul[-1])
    p_raccord_courant = np.array([
        np.interp(s_cible, dist_cumul, pts_monde_complet[:, 0]),
        0.0,  # Verrouillage au sol (Y = 0)
        np.interp(s_cible, dist_cumul, pts_monde_complet[:, 2])
    ])
    
    # Calcul de la vraie variation angulaire de cette section
    idx_proche = np.searchsorted(dist_cumul, s_cible)
    idx_inf = max(0, idx_proche - 1)
    idx_sup = min(len(pts_monde_complet) - 1, idx_proche + 1)
    T_local = pts_loc[idx_sup] - pts_loc[idx_inf]
    delta_yaw = np.arctan2(T_local[0], T_local[2])
    
    # Filtrage de zone morte : si le virage mesuré est inférieur à 0.5°, c'est du bruit de ligne droite
    if abs(delta_yaw) < np.radians(0.5):
        delta_yaw = 0.0
        
    yaw_cumule += delta_yaw

    est_derniere_frame = (idx == len(toutes_les_secondes) - 1)
    if not est_derniere_frame:
        masque_troncon = dist_cumul <= DELTA_S_PAR_FRAME
        pts_monde_troncon = pts_monde_complet[masque_troncon]
        pts_monde_troncon = np.vstack([pts_monde_troncon, p_raccord_courant])
    else:
        pts_monde_troncon = pts_monde_complet

    aretes_3d = extruder_box_3d(pts_monde_troncon)
    couleur = palette[idx % len(palette)]
    nom_groupe = f"Frame {sec_id}"
    N = len(pts_monde_troncon)
    
    # Affichage allégé pour la fluidité 3D
    fig.add_trace(go.Scatter3d(
        x=pts_monde_troncon[:, 0], y=pts_monde_troncon[:, 2], z=pts_monde_troncon[:, 1],
        mode='lines', line=dict(color=couleur, width=3),
        name=f"Axe - {nom_groupe}", legendgroup=nom_groupe, showlegend=False
    ))
    
    for k in [0, 1, 4, 5]:  # Arêtes principales
        fig.add_trace(go.Scatter3d(
            x=aretes_3d[k][:, 0], y=aretes_3d[k][:, 2], z=aretes_3d[k][:, 1],
            mode='lines', line=dict(color=couleur, width=1.5),
            legendgroup=nom_groupe, showlegend=False, hoverinfo='skip'
        ))

# =============================================================================
# 5. CONFIGURATION DU GRAPHIQUE FINAL DÉROULÉ
# =============================================================================
fig.update_layout(
    title=f"Trajectoire Déroulée et Rectifiée (CX calibré à {CX_REEL} px, Voie plane Y = 0 m)",
    paper_bgcolor='black',
    scene=dict(
        xaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='X : Dérive latérale (m)'),
        yaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Z : Avancement réel (m)'),
        zaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Y : Hauteur (m)'),
        aspectmode='data'
    )
)

fig.show()




















































































import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES DU GABARIT
# =============================================================================
ECARTEMENT_RAILS_M = 1.435  # Étalon physique UIC standard[cite: 11]
DISTANCE_MAX_Z = 60.0       # Portée maximale d'affichage (mètres)
NB_POINTS_IGNORE = 3        # Élimination des artefacts au ras du capteur

# Profil transversal hexagonal ferroviaire (u = latéral, v = hauteur)[cite: 7]
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # Bas droit
    [ 1.5, 2.2],  # Épaulement droit
    [ 0.8, 3.2],  # Toit droit (dégagement caténaire)[cite: 7]
    [-0.8, 3.2],  # Toit gauche
    [-1.5, 2.2],  # Épaulement gauche
    [-1.5, 0.0]   # Bas gauche
])

# =============================================================================
# 2. CHARGEUR ET NORMALISATEUR AUTOMATIQUE DE DONNÉES
# =============================================================================
def charger_et_normaliser_csv(chemin_csv):
    """
    Normalise n'importe quel fichier de détection (Format historique ou YOLO)
    pour exposer une interface standardisée : [u_px, v_px, w_px, second].
    """
    df = pd.read_csv(chemin_csv)
    
    # Mappage automatique des colonnes
    col_u = "x_centre" if "x_centre" in df.columns else (
        "center_x_smoothed_px" if "center_x_smoothed_px" in df.columns else "center_x_px"
    )
    col_v = "y_centre" if "y_centre" in df.columns else "y_px"
    col_w = "largeur_pixels" if "largeur_pixels" in df.columns else (
        "width_smoothed_px" if "width_smoothed_px" in df.columns else "apparent_width_px"
    )
    
    # Gestion du champ temporel (si absent = frame unique 0)
    col_sec = "second" if "second" in df.columns else ("frame_index" if "frame_index" in df.columns else None)
    if col_sec is None:
        df["second"] = 0
        col_sec = "second"
        
    df_clean = pd.DataFrame({
        "second": df[col_sec].astype(int),
        "u_px": df[col_u].astype(float),
        "v_px": df[col_v].astype(float),
        "w_px": df[col_w].astype(float)
    })
    
    # Détection automatique de l'échelle caméra (Full HD 1920 vs Standard ~720)
    u_max = df_clean["u_px"].max()
    if u_max > 700:
        # Caméra Full HD de cabine
        focale = 1920.0
        cx = 1105.0  # Point de fuite calibré
        cy = 540.0
    else:
        # Image redimensionnée (format YOLO 720/640)
        focale = 1000.0
        cx = (df_clean["u_px"].min() + df_clean["u_px"].max()) / 2.0
        cy = 360.0
        
    return df_clean, focale, cx, cy

# =============================================================================
# 3. EXTRACTION DU GABARIT 3D (FRENET)
# =============================================================================
def construire_box_3d(df_norm, sec_id=0, focale=1920.0, cx=960.0, cy=540.0):
    df_f = df_norm[df_norm["second"] == sec_id].sort_values("v_px", ascending=False).query("w_px > 5.0")
    if len(df_f) < (NB_POINTS_IGNORE + 5):
        return None, None

    u = df_f["u_px"].values
    v = df_f["v_px"].values
    w = df_f["w_px"].values

    # Rétro-projection métrique[cite: 8]
    Z = (focale * ECARTEMENT_RAILS_M) / w
    X = ((u - cx) * Z) / focale
    Y = np.zeros_like(Z)  # Contrainte plan de roulement (voie au sol)[cite: 8]

    masque = (Z <= DISTANCE_MAX_Z) & (Z > 0.5)
    pts_axe = np.column_stack([X[masque], Y[masque], Z[masque]])[NB_POINTS_IGNORE:]
    N = len(pts_axe)
    if N < 2:
        return None, None

    # Repère de Frenet unifié[cite: 7, 10]
    tangentes = np.gradient(pts_axe, axis=0)
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True)
    normes[normes == 0] = 1e-6
    T_vecs = tangentes / normes
    T_vecs[0] = T_vecs[1]

    for i in range(N):
        if T_vecs[i, 2] < 0:
            T_vecs[i] = -T_vecs[i]

    up = np.array([0.0, 1.0, 0.0])
    aretes = [[] for _ in range(len(PROFIL_HEXAGONE))]

    for i in range(N):
        C = pts_axe[i]
        T = T_vecs[i]
        B = np.cross(T, up)
        norme_B = np.linalg.norm(B)
        B = np.array([1.0, 0.0, 0.0]) if norme_B < 1e-6 else B / norme_B
        V = np.cross(B, T)
        V /= np.linalg.norm(V)

        for k, (u_loc, v_loc) in enumerate(PROFIL_HEXAGONE):
            aretes[k].append(C + (u_loc * B) + (v_loc * V))

    return pts_axe, [np.array(a) for a in aretes]

# =============================================================================
# 4. EXÉCUTION UNIFIÉE
# =============================================================================
fichier = "coordonnees_trajectoire_rails (1).csv"
df_normalise, FOCALE, CX, CY = charger_et_normaliser_csv(fichier)
print(f"[OK] Chargé : {fichier} | Frames détectées : {df_normalise['second'].nunique()}")

pts_axe_3d, aretes_3d = construire_box_3d(df_normalise, sec_id=0, focale=FOCALE, cx=CX, cy=CY)

# Visualisation Plotly
fig = go.Figure()
fig.add_trace(go.Scatter3d(
    x=pts_axe_3d[:, 0], y=pts_axe_3d[:, 2], z=pts_axe_3d[:, 1],
    mode='lines', line=dict(color='yellow', width=4), name='Axe central'
))

for k in range(len(PROFIL_HEXAGONE)):
    fig.add_trace(go.Scatter3d(
        x=aretes_3d[k][:, 0], y=aretes_3d[k][:, 2], z=aretes_3d[k][:, 1],
        mode='lines', line=dict(color='cyan', width=2), showlegend=(k == 0), name='Gabarit'
    ))

# Sections transversales
N = len(pts_axe_3d)
for idx in range(0, N, max(1, N // 8)):
    cadre = [aretes_3d[k][idx] for k in range(len(PROFIL_HEXAGONE))]
    cadre.append(cadre[0])
    cadre = np.array(cadre)
    fig.add_trace(go.Scatter3d(
        x=cadre[:, 0], y=cadre[:, 2], z=cadre[:, 1],
        mode='lines', line=dict(color='magenta', width=1.5), showlegend=False
    ))

fig.update_layout(
    title=f"Gabarit 3D Normalisé ({fichier})",
    paper_bgcolor='black',
    scene=dict(
        xaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='X : Largeur (m)'),
        yaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Z : Profondeur (m)'),
        zaxis=dict(backgroundcolor='black', color='white', gridcolor='#333333', title='Y : Hauteur (m)'),
        aspectmode='data'
    )
)
fig.show()



































import os
import plotly.express as px
import plotly.graph_objects as go


def afficher_graphe_csv(
    nom_fichier_csv, max_frames=None, profil_2d=PROFIL_HEXAGONE
):
  """Crée et affiche une NOUVELLE figure Plotly 3D indépendante pour le CSV spécifié.

  - nom_fichier_csv : chemin du fichier CSV (ex: 'coordonnees_trajectoire_rails
  (1).csv')
  - max_frames : nombre max de frames à afficher (ex: 5 pour les 5 premières, ou
  None pour tout)
  """
  if not os.path.exists(nom_fichier_csv):
    print(f"[ERREUR] Le fichier '{nom_fichier_csv}' est introuvable.")
    return None

  # 1. Utilisation de votre fonction existante de normalisation
  df_norm, f_cam, cx_cam, cy_cam = charger_et_normaliser_csv(nom_fichier_csv)

  # 2. Sélection des frames (les N premières ou toutes)
  secondes_dispos = sorted(df_norm["second"].unique())
  if max_frames is not None:
    secondes_a_tracer = secondes_dispos[:max_frames]
  else:
    secondes_a_tracer = secondes_dispos

  # 3. Création d'une figure 3D VIERGE et SÉPARÉE
  fig_locale = go.Figure()
  palette = px.colors.qualitative.Plotly
  nb_som = len(profil_2d)

  for idx, sec_id in enumerate(secondes_a_tracer):
    # Appel de votre fonction existante de calcul de boîte
    pts_axe, aretes = construire_box_3d(
        df_norm, sec_id=sec_id, focale=f_cam, cx=cx_cam, cy=cy_cam
    )
    if aretes is None:
      continue

    couleur = palette[idx % len(palette)]
    groupe = f"Frame {sec_id}"
    N = len(pts_axe)

    # Axe central
    fig_locale.add_trace(
        go.Scatter3d(
            x=pts_axe[:, 0],
            y=pts_axe[:, 2],
            z=pts_axe[:, 1],
            mode="lines",
            line=dict(color=couleur, width=3, dash="dash"),
            name=f"Axe - {groupe}",
            legendgroup=groupe,
        )
    )

    # Arêtes longitudinales de la boîte
    for k in range(nb_som):
      fig_locale.add_trace(
          go.Scatter3d(
              x=aretes[k][:, 0],
              y=aretes[k][:, 2],
              z=aretes[k][:, 1],
              mode="lines",
              line=dict(color=couleur, width=2),
              name=f"Box - {groupe}",
              legendgroup=groupe,
              showlegend=(k == 0),
          )
      )

    # Anneaux transversaux
    for i in range(0, N, max(1, N // 6)):
      cadre = [aretes[k][i] for k in range(nb_som)]
      cadre.append(cadre[0])
      cadre = np.array(cadre)
      fig_locale.add_trace(
          go.Scatter3d(
              x=cadre[:, 0],
              y=cadre[:, 2],
              z=cadre[:, 1],
              mode="lines",
              line=dict(color=couleur, width=1.2),
              legendgroup=groupe,
              showlegend=False,
              hoverinfo="skip",
          )
      )

  # Mise en page sur fond noir
  fig_locale.update_layout(
      title=f"Graphe 3D : {nom_fichier_csv} ({len(secondes_a_tracer)} frame(s))",
      paper_bgcolor="black",
      scene=dict(
          xaxis=dict(
              backgroundcolor="black",
              color="white",
              gridcolor="#333333",
              title="X : Largeur (m)",
          ),
          yaxis=dict(
              backgroundcolor="black",
              color="white",
              gridcolor="#333333",
              title="Z : Profondeur (m)",
          ),
          zaxis=dict(
              backgroundcolor="black",
              color="white",
              gridcolor="#333333",
              title="Y : Hauteur (m)",
          ),
          aspectmode="data",
      ),
      legend=dict(font=dict(color="white")),
  )

  # Affichage direct dans son propre onglet / fenêtre
  fig_locale.show()
  return fig_locale

# Graphe 1 : Votre premier CSV monotrame
afficher_graphe_csv("coordonnees_trajectoire_rails.csv")

# Graphe 2 : Votre deuxième CSV monotrame (YOLO)
afficher_graphe_csv("coordonnees_trajectoire_rails (1).csv")