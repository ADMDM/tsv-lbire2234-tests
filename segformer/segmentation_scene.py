# -*- coding: utf-8 -*-
"""
MODULE 2 - SEGMENTATION DE LA SCENE : VEGETATION, CONSTRUCTIONS, INFRASTRUCTURE
"""

import csv
import os

import cv2
import numpy as np

MODEL_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"

# Groupes : identifiants de classes ADE20K, numéro de classe (PROVISOIRE), couleur BGR (utilisée seulement pour dessiner),
# aire_min = surface minimale d'une zone, en pixels (sinon AIRE_MIN_PX).
# Infrastructure : la clôture (32) est retirée, SegFormer la confond avec les rails, l'herbe et les déchets.
GROUPES = {
    "vegetation":     {"ids": [4, 17, 72],                       "class_id": 0, "couleur": (0, 200, 0)},     # arbre, plante, palmier
    "constructions":  {"ids": [1, 25, 79, 88, 86, 114, 106, 48], "class_id": 1, "couleur": (0, 140, 255)},   # bâtiment, maison, baraque, kiosque, auvent, tente, abri, gratte-ciel
    "infrastructure": {"ids": [93, 43, 61],                      "class_id": 2, "couleur": (255, 80, 0),     # poteau, panneau, pont
                       "aire_min": 400},                                                                    
}
SEUIL = 0.5          # probabilité minimale du groupe pour retenir un pixel
AIRE_MIN_PX = 150    # zones plus petites ignorées (0,05 % de l'image, comme pour la végétation)


def probas_de_groupes(pc, ids_pc, groupes=GROUPES):
    """pc : probabilités par classe, tableau (n, H, W) ; ids_pc : les n numéros de classes correspondants.
    Renvoie {groupe: carte (H, W)} = somme des probabilités des classes du groupe."""
    pos = {i: k for k, i in enumerate(ids_pc)}
    return {nom: np.clip(pc[[pos[i] for i in g["ids"]]].sum(axis=0), 0, 1) for nom, g in groupes.items()}


def zones_depuis_probas(probas, depth_map=None, seuil=SEUIL, aire_min=AIRE_MIN_PX, groupes=GROUPES, depth_min=None):
    """probas : {nom_du_groupe: carte (H, W) de probabilités entre 0 et 1}.
    Renvoie la liste des zones. Séparée du modèle pour pouvoir être testée sans lui."""
    zones = []
    for nom, p in probas.items():
        H, W = p.shape
        m = (p >= seuil)
        if depth_map is not None and depth_min is not None:
            m = m & (depth_map >= depth_min)                       # on retire les pixels trop lointains AVANT de former les zones
        m = m.astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # une zone = un contour extérieur
        for c in contours:
            if len(c) < 3 or cv2.contourArea(c) < groupes[nom].get("aire_min", aire_min):   # surface minimale du groupe, sinon celle par défaut
                continue
            masque = np.zeros((H, W), np.uint8)
            cv2.drawContours(masque, [c], -1, 1, -1)               # intérieur de la zone
            masque = masque.astype(bool)
            zones.append({
                "group": nom,
                "class_id": groupes[nom]["class_id"],
                "mask": masque,
                "depth": float(depth_map[masque].mean()) if depth_map is not None else None,
            })
    return zones


def _ecrire_png(chemin, image):
    ok, buf = cv2.imencode(".png", image)
    assert ok, "encodage PNG impossible"
    with open(chemin, "wb") as f:                                  # robuste aux chemins avec accents
        f.write(buf.tobytes())


def sauver_zones(zones, dossier, nom, forme, groupes=GROUPES):
    """Écrit sur disque les zones d'UNE image (forme = (hauteur, largeur)) : masks_<groupe>/, zones/ et zones.csv."""
    os.makedirs(os.path.join(dossier, "zones"), exist_ok=True)
    carte = np.zeros(forme, np.uint16)
    par_groupe = {g: np.zeros(forme, np.uint8) for g in groupes}
    for i, z in enumerate(zones, start=1):
        carte[z["mask"]] = i
        par_groupe[z["group"]][z["mask"]] = 255
    _ecrire_png(os.path.join(dossier, "zones", nom + ".png"), carte)
    for g, m in par_groupe.items():                                # un masque binaire par groupe (255 = présent)
        os.makedirs(os.path.join(dossier, "masks_" + g), exist_ok=True)
        _ecrire_png(os.path.join(dossier, "masks_" + g, nom + ".png"), m)
    chemin = os.path.join(dossier, "zones.csv")
    nouveau = not os.path.exists(chemin)
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if nouveau:
            w.writerow(["frame", "zone_id", "group", "class_id", "depth", "pixels"])
        for i, z in enumerate(zones, start=1):
            w.writerow([nom, i, z["group"], z["class_id"], "" if z["depth"] is None else f"{z['depth']:.3f}", int(z["mask"].sum())])


class SceneSegmenter:
    """Wrapper SegFormer-B5 : une passe -> zones des groupes."""

    def __init__(self, device=None, model_name=MODEL_NAME, seuil=SEUIL, groupes=GROUPES, depth_min=None):
        import torch
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()
        self.seuil, self.groupes, self.depth_min = seuil, groupes, depth_min

    def probas_par_classe(self, pil_image, target_size=None, ids=None):
        """Probabilité de chaque classe de la liste ids, à la taille target_size = (hauteur, largeur) : tableau (len(ids), H, W)."""
        H, W = target_size if target_size else (pil_image.height, pil_image.width)
        ids = ids if ids is not None else sorted({i for g in self.groupes.values() for i in g["ids"]})
        with self.torch.no_grad():
            entree = self.processor(images=pil_image, return_tensors="pt").to(self.device)
            p = self.torch.softmax(self.model(**entree).logits, dim=1)[0].cpu().numpy()   # (150, h, w)
        return np.stack([np.clip(cv2.resize(p[i], (W, H), interpolation=cv2.INTER_LINEAR), 0, 1) for i in ids])

    def detect(self, pil_image, target_size=None, depth_map=None):
        """Liste des zones détectées. depth_map : carte (H, W) du module de profondeur."""
        ids = sorted({i for g in self.groupes.values() for i in g["ids"]})
        probas = probas_de_groupes(self.probas_par_classe(pil_image, target_size, ids), ids, self.groupes)
        return zones_depuis_probas(probas, depth_map, self.seuil, groupes=self.groupes, depth_min=self.depth_min)