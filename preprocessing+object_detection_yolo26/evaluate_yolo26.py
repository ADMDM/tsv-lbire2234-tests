"""
Evaluation du modèle pré-entrainé de détection des objets : yolo26m.pt
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, cohen_kappa_score

# --- CONFIGURATION ---
MODEL_PATH = "yolo26m.pt"
CONF_THRESHOLD = 0.8
IOU_THRESHOLD = 0.5  # Seuil de chevauchement pour valider une détection
IMGSZ = 960

# Définition des datasets de test et les noms des classes (dans l'ordre des IDs 0, 1, 2...)
DATASETS = {
    "cars_motorcycle_bus": ['bus', 'car', 'motorcycle'],
    "cow": ['cow'],
    "person": ['person'],
    "sheep": ['sheep'],
    "vehicules": ['car', 'motorcycle', 'bus', 'truck']
}

# Classes à évaluer (en fonction des datasets disponnibles)
EVAL_CLASSES = ['person', 'car', 'motorcycle', 'bus', 'truck', 'cow', 'sheep']
# ---------------------

def compute_iou(box1, box2):
    """Calcule l'IoU entre deux boîtes au format [x_center, y_center, w, h] normalisé."""
    b1_x1, b1_y1 = box1[0] - box1[2] / 2, box1[1] - box1[3] / 2
    b1_x2, b1_y2 = box1[0] + box1[2] / 2, box1[1] + box1[3] / 2
    b2_x1, b2_y1 = box2[0] - box2[2] / 2, box2[1] - box2[3] / 2
    b2_x2, b2_y2 = box2[0] + box2[2] / 2, box2[1] + box2[3] / 2

    inter_x1, inter_y1 = max(b1_x1, b2_x1), max(b1_y1, b2_y1)
    inter_x2, inter_y2 = min(b1_x2, b2_x2), min(b1_y2, b2_y2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    b1_area = box1[2] * box1[3]
    b2_area = box2[2] * box2[3]
    union_area = b1_area + b2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def main():
    base_dir = Path(__file__).resolve().parent
    comp_dir = base_dir / "comparaison"

    model = YOLO(MODEL_PATH)
    name_to_coco_id = {v: k for k, v in model.names.items()}
    eval_coco_ids = [name_to_coco_id[c] for c in EVAL_CLASSES]

    y_true = []
    y_pred = []

    for ds_name, local_names in DATASETS.items():
        img_dir = comp_dir / ds_name / "images"
        lbl_dir = comp_dir / ds_name / "labels"

        if not img_dir.exists():
            print(f"[!] Dossier ignoré (introuvable) : {img_dir}")
            continue

        images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"Évaluation sur '{ds_name}' ({len(images)} images)...")

        for img_path in images:
            frame = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # 1. Vérité terrain (Ground Truth)
            gt_boxes = []
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_name = local_names[int(parts[0])]
                        if cls_name in EVAL_CLASSES:
                            gt_boxes.append((cls_name, [float(x) for x in parts[1:5]]))

            # 2. Prédictions du modèle
            results = model.predict(frame, conf=CONF_THRESHOLD, classes=eval_coco_ids, imgsz=IMGSZ, verbose=False)
            pred_boxes = []
            if results[0].boxes is not None:
                for c, (x, y, w, h) in zip(results[0].boxes.cls.cpu().numpy().astype(int),
                                           results[0].boxes.xywhn.cpu().numpy()):
                    pred_boxes.append((model.names[c], [float(x), float(y), float(w), float(h)]))

            # 3. Association via IoU
            matched_gt = set()
            for p_cls, p_box in pred_boxes:
                best_iou = 0
                best_gt_idx = -1
                for i, (g_cls, g_box) in enumerate(gt_boxes):
                    if i in matched_gt:
                        continue
                    iou = compute_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i

                if best_iou >= IOU_THRESHOLD:
                    matched_gt.add(best_gt_idx)
                    y_true.append(gt_boxes[best_gt_idx][0])
                    y_pred.append(p_cls)
                else:
                    y_true.append("background")
                    y_pred.append(p_cls)

            # 4. Faux négatifs
            for i, (g_cls, _) in enumerate(gt_boxes):
                if i not in matched_gt:
                    y_true.append(g_cls)
                    y_pred.append("background")

    # --- CALCUL DES MÉTRIQUES ---
    labels_order = EVAL_CLASSES + ["background"]
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    kappa = cohen_kappa_score(y_true, y_pred)

    # Erreur producteur (omission) = 1 - (Diagonale / Total de la ligne)
    row_sums = cm.sum(axis=1)
    prod_err = np.where(row_sums > 0, (1 - np.diag(cm) / row_sums) * 100, np.nan)

    # Erreur utilisateur (commission) = 1 - (Diagonale / Total de la colonne)
    col_sums = cm.sum(axis=0)
    user_err = np.where(col_sums > 0, (1 - np.diag(cm) / col_sums) * 100, np.nan)

    # Extension de la matrice pour afficher les erreurs en marge
    n = len(labels_order)
    cm_ext = np.zeros((n + 1, n + 1), dtype=float)
    cm_ext[:n, :n] = cm
    cm_ext[:n, n] = prod_err
    cm_ext[n, :n] = user_err
    cm_ext[n, n] = np.nan  # Coin inférieur droit vide

    # Formatage des annotations (entiers pour les comptes, pourcentages pour les erreurs)
    annot = np.empty((n + 1, n + 1), dtype=object)
    for i in range(n + 1):
        for j in range(n + 1):
            if i == n and j == n:
                annot[i, j] = ""
            elif i == n or j == n:
                val = cm_ext[i, j]
                annot[i, j] = f"{val:.1f}%" if not np.isnan(val) else "-"
            else:
                annot[i, j] = f"{int(cm_ext[i, j])}"

    # Affichage graphique
    plt.figure(figsize=(10, 7.5))
    ax = sns.heatmap(
        cm, annot=annot[:n, :n], fmt="", cmap="Blues", cbar=False,
        xticklabels=labels_order + ["Err. Producteur"],
        yticklabels=labels_order + ["Err. Utilisateur"]
    )

    # Ajout visuel des marges (fond gris clair pour les colonnes/lignes d'erreurs)
    for i in range(n):
        # Colonne Erreur Producteur
        ax.add_patch(plt.Rectangle((n, i), 1, 1, fill=True, facecolor="#f0f0f0", edgecolor="white", lw=1))
        ax.text(n + 0.5, i + 0.5, annot[i, n], ha="center", va="center", color="#b22222", fontweight="bold")
        # Ligne Erreur Utilisateur
        ax.add_patch(plt.Rectangle((i, n), 1, 1, fill=True, facecolor="#f0f0f0", edgecolor="white", lw=1))
        ax.text(i + 0.5, n + 0.5, annot[n, i], ha="center", va="center", color="#b22222", fontweight="bold")

    ax.set_xlim(0, n + 1)
    ax.set_ylim(n + 1, 0)

    # Moyennes des erreurs sur les classes d'intérêt (hors background)
    mean_prod_err = np.nanmean(prod_err[:-1])
    mean_user_err = np.nanmean(user_err[:-1])

    plt.xlabel("Prédiction du modèle", fontweight="bold")
    plt.ylabel("Vérité terrain (Labels)", fontweight="bold")
    plt.title(
        f"Matrice de confusion — Seuil de confiance: {CONF_THRESHOLD} | Kappa: {kappa:.3f}\n"
        f"Err. Producteur moy. : {mean_prod_err:.1f}% | Err. Utilisateur moy. : {mean_user_err:.1f}%",
        fontsize=12, fontweight="bold", pad=15
    )
    plt.tight_layout()
    plt.savefig(base_dir / f"confusion_matrix{CONF_THRESHOLD}.png", dpi=150)
    print(f"\n Seuil de confiance : {CONF_THRESHOLD} | Kappa : {kappa:.3f} | Err. Producteur moy. : {mean_prod_err:.1f}% | Err. Utilisateur moy. : {mean_user_err:.1f}%")
    print(f"Matrice sauvegardée sous 'confusion_matrix{CONF_THRESHOLD}.png'.")
    plt.show()

if __name__ == "__main__":
    main()