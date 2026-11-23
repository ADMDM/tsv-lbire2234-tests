"""
Evolution de la vegetation le long de la voie

Ce script compare deux passages du train au meme endroit (par exemple printemps et ete),
detecte la vegetation qui a pousse et dit si elle entre dans le gabarit.
Il produit deux fichiers dans ce dossier : resultats_evolution.xlsx et resultat_evolution.mp4.

Installation (une seule fois) :
    pip install segmentation-models-pytorch ultralytics transformers opencv-python pandas openpyxl requests

Lancement, depuis ce dossier :
    python evolution_vegetation.py

Dans Google Colab : envoyer ce fichier, meilleur_modele.pt et best.pt (modele des rails), puis lancer
    !pip install -q segmentation-models-pytorch ultralytics
    !python evolution_vegetation.py
"""

# 1. Bibliothèques
# Elles sont listées dans l'installation en haut du fichier. On affiche aussi si le calcul
# se fait sur le GPU (cuda) ou sur le processeur (cpu).


import os, re, io, json, random, tarfile, time, zipfile
import numpy as np
import pandas as pd
import cv2
import requests
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from ultralytics import YOLO

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Calcul sur :', device)

# Chemins
DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))       # dossier Evolution du GitHub
TRAVAIL = os.path.join(os.path.expanduser('~'), 'evolution_travail')   # images intermediaires, hors du GitHub
os.makedirs(TRAVAIL, exist_ok=True)
# Modele des rails du groupe : il est dans le GitHub, a cote du dossier Evolution
# (sinon, mettre best.pt dans le même dossier que ce script)
POIDS_RAILS = os.path.join(DOSSIER_SCRIPT, '..', 'YOLO26', 'runs', 'semantic', 'train', 'weights', 'best.pt')
if not os.path.exists(POIDS_RAILS):
    POIDS_RAILS = os.path.join(DOSSIER_SCRIPT, 'best.pt')
FICHIER_EXCEL = os.path.join(DOSSIER_SCRIPT, 'resultats_evolution.xlsx')
FICHIER_VIDEO = os.path.join(DOSSIER_SCRIPT, 'resultat_evolution.mp4')



# 2. Le modèle d'évolution

# Il y a deux possibilités. Si on a déjà le fichier meilleur_modele.pt, on laisse ENTRAINER = False :
# le code demande ce fichier et toutes les étapes d'entraînement de cette partie ne font rien. Si on
# ne l'a pas, on met ENTRAINER = True : le code demande alors la base d'images (Base evolution
# vegetation.zip) et les étapes suivantes entraînent le modèle, ce qui prend environ 30 minutes avec
# un GPU.

ENTRAINER = False                  # True pour entraîner le modèle, False si on a déjà meilleur_modele.pt
DOSSIER_MODELE = DOSSIER_SCRIPT
os.makedirs(DOSSIER_MODELE, exist_ok=True)
POIDS = os.path.join(DOSSIER_MODELE, 'meilleur_modele.pt')

def demander_fichier(chemin, description):
    """Vérifie que le fichier existe, sinon explique lequel manque."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(f'Fichier introuvable : {chemin} ({description})')
    return chemin

if ENTRAINER:
    ZIP_BASE = demander_fichier(os.path.join(DOSSIER_SCRIPT, 'Base evolution vegetation.zip'), 'Base evolution vegetation.zip')
    zipfile.ZipFile(ZIP_BASE).extractall(TRAVAIL)
    BASE = os.path.join(TRAVAIL, 'Base evolution vegetation')
    print('Base d images prête :', len(os.listdir(os.path.join(BASE, 'A'))), 'paires')
else:
    demander_fichier(POIDS, 'meilleur_modele.pt')
    print('Modèle trouvé, on peut passer à la partie 3')

# Le code suivant découpe la base en trois groupes : entraînement, validation et test. Toutes les
# paires qui viennent de la même photo de départ (par exemple tout ce qui commence par frame_0024)
# restent dans le même groupe. Sinon, le modèle aurait déjà vu l'endroit pendant l'entraînement et le
# score de test serait trop optimiste.

# Découpage en entraînement, validation et test
# Cette étape ne fait rien si ENTRAINER = False.
if ENTRAINER:
    GRAINE = 2234
    random.seed(GRAINE); np.random.seed(GRAINE); torch.manual_seed(GRAINE)
    noms = sorted(f[:-4] for f in os.listdir(os.path.join(BASE, 'A')) if f.endswith('.jpg'))
    photo = lambda n: '_'.join(n.split('_')[:2])          # frame_0024_vegetation_1_t1t2 donne frame_0024
    photos = sorted(set(photo(n) for n in noms))
    n = len(photos)
    groupes = {'train': photos[:int(0.7 * n)],
               'val': photos[int(0.7 * n):int(0.85 * n)],
               'test': photos[int(0.85 * n):]}
    paires = {g: [x for x in noms if photo(x) in set(p)] for g, p in groupes.items()}
    for g in paires:
        print(f'{g:5s} : {len(groupes[g])} photos, {len(paires[g])} paires')

# Le code suivant explique au programme comment lire une paire. Les images avant et après sont
# empilées pour former une seule entrée à 6 canaux (3 couleurs pour chaque image). Pendant
# l'entraînement, on ajoute de la variété : retournement gauche droite, échange de l'avant et de
# l'après, changements de lumière, petits décalages, et morceaux de sol ou de bâtiment collés dans
# l'image après avec un masque noir, pour que le modèle apprenne que tout changement n'est pas de la
# végétation.

# Lecture des paires et ajout de variété pendant l'entraînement
# Cette étape ne fait rien si ENTRAINER = False.
if ENTRAINER:
    H_PAD = 544
    MOY = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def lire(dossier, nom, ext):
        return cv2.imread(os.path.join(BASE, dossier, nom + ext), cv2.IMREAD_UNCHANGED)

    def lumiere(im):
        a = np.random.uniform(0.85, 1.15); b = np.random.uniform(-0.05, 0.05)
        return np.clip(im * a + b, 0, 1)

    AUGMENTATION_FORTE = True

    def lumiere_forte(im):
        im = np.clip(im, 0, 1) ** np.random.uniform(0.7, 1.4)                     # gamma
        im = im * np.random.uniform(0.9, 1.1, 3)                                   # teinte
        m = im.mean()
        im = (im - m) * np.random.uniform(0.75, 1.25) + m                          # contraste
        return np.clip(im, 0, 1).astype(np.float32)

    def deplacer(B, L):
        h, w = L.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(-1.5, 1.5), np.random.uniform(0.97, 1.03))
        M[:, 2] += np.random.uniform(-16, 16, 2)
        B = cv2.warpAffine(B, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        L = cv2.warpAffine(L, M, (w, h), flags=cv2.INTER_NEAREST)
        return B, L

    def morceau_pas_vert(noms_source):
        """Un morceau d'une autre image qui n'est pas de la végétation (sol, ciel, bâtiment, rail)."""
        for _ in range(10):
            im = cv2.cvtColor(lire('A', random.choice(noms_source), '.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            h, w = np.random.randint(40, 200), np.random.randint(40, 260)
            y, x = np.random.randint(0, im.shape[0] - h), np.random.randint(0, im.shape[1] - w)
            p = im[y:y + h, x:x + w]
            r, g, b = p[..., 0], p[..., 1], p[..., 2]
            vert = ((2 * g - r - b) / (r + g + b + 1e-3) > 0.06).mean()
            if vert < 0.1:
                return p
        return None

    def coller_objet(B, L, noms_source):
        p = morceau_pas_vert(noms_source)
        if p is None:
            return B
        h, w = p.shape[:2]
        for _ in range(10):
            y, x = np.random.randint(0, B.shape[0] - h), np.random.randint(0, B.shape[1] - w)
            if L[y:y + h, x:x + w].sum() == 0:                                     # pas sur la plante
                alpha = np.zeros((h, w), np.float32)
                cv2.ellipse(alpha, (w // 2, h // 2), (w // 2 - 2, h // 2 - 2), 0, 0, 360, 1, -1)
                alpha = cv2.GaussianBlur(alpha, (0, 0), 3)[..., None]
                B = B.copy()
                B[y:y + h, x:x + w] = alpha * p + (1 - alpha) * B[y:y + h, x:x + w]
                return B
        return B

    class Paires(torch.utils.data.Dataset):
        def __init__(self, noms, augmenter=False):
            self.noms, self.augmenter = noms, augmenter
        def __len__(self):
            return len(self.noms)
        def __getitem__(self, i):
            n = self.noms[i]
            A = cv2.cvtColor(lire('A', n, '.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            B = cv2.cvtColor(lire('B', n, '.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            L = (lire('label', n, '.png') > 127).astype(np.float32)
            if self.augmenter:
                if random.random() < 0.5:
                    A, B, L = A[:, ::-1], B[:, ::-1], L[:, ::-1]
                if random.random() < 0.5:
                    A, B = B, A
                if AUGMENTATION_FORTE:
                    B, L = deplacer(np.ascontiguousarray(B), np.ascontiguousarray(L))
                    for _ in range(np.random.randint(0, 3)):
                        B = coller_objet(B, L, self.noms)
                    A, B = lumiere(A), lumiere_forte(B)
                else:
                    A, B = lumiere(A), lumiere(B)
            x = np.concatenate([(A - MOY) / STD, (B - MOY) / STD], axis=2)
            pad = H_PAD - x.shape[0]
            x = np.pad(x, ((0, pad), (0, 0), (0, 0)), mode='reflect')
            L = np.pad(L, ((0, pad), (0, 0)))
            return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(L[None].copy())

    charger = lambda g, aug, bs, sh: torch.utils.data.DataLoader(
        Paires(paires[g], aug), batch_size=bs, shuffle=sh, num_workers=0)
    train_dl = charger('train', True, 4, True)
    val_dl = charger('val', False, 4, False)
    test_dl = charger('test', False, 4, False)

# Le code suivant crée le modèle : un U-Net avec un encodeur ResNet34 déjà entraîné sur des millions
# de photos (ImageNet). Il reçoit 6 canaux et rend, pour chaque pixel, la probabilité qu'il ait
# changé. L'erreur du modèle est mesurée avec deux termes : l'entropie croisée, pixel par pixel, et le
# Dice, qui regarde la forme de la zone. La fonction evaluer calcule les scores IoU, Dice, précision
# et rappel.

# Création du modèle et des scores
# Cette étape ne fait rien si ENTRAINER = False.
if ENTRAINER:
    modele = smp.Unet('resnet34', encoder_weights='imagenet', in_channels=6, classes=1).to(device)
    dice_loss = smp.losses.DiceLoss('binary')
    bce = nn.BCEWithLogitsLoss()
    perte = lambda p, y: bce(p, y) + dice_loss(p, y)

    @torch.no_grad()
    def evaluer(dl):
        modele.eval()
        tp = fp = fn = 0; total = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            p = modele(x)
            total += perte(p, y).item() * len(x)
            pred = (torch.sigmoid(p) > 0.5).float()
            tp += (pred * y).sum().item(); fp += (pred * (1 - y)).sum().item(); fn += ((1 - pred) * y).sum().item()
        return total / len(dl.dataset), dict(IoU=tp / (tp + fp + fn + 1e-9), Dice=2 * tp / (2 * tp + fp + fn + 1e-9),
                                              precision=tp / (tp + fp + 1e-9), rappel=tp / (tp + fn + 1e-9))

# Le code suivant entraîne le modèle pendant 30 époques (une époque correspond à un passage sur toutes
# les paires d'entraînement). Après chaque époque, on mesure l'IoU sur la validation et on garde les
# poids du meilleur modèle dans meilleur_modele.pt.

# Entraînement
# Cette étape ne fait rien si ENTRAINER = False.
if ENTRAINER:
    EPOQUES = 30
    opt = torch.optim.AdamW(modele.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOQUES)
    scaler = torch.amp.GradScaler(enabled=(device == 'cuda'))
    historique = []
    meilleur = -1

    for ep in range(1, EPOQUES + 1):
        t0 = time.time(); modele.train(); total = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=(device == 'cuda')):
                l = perte(modele(x), y)
            scaler.scale(l).backward(); scaler.step(opt); scaler.update()
            total += l.item() * len(x)
        sched.step()
        perte_train = total / len(train_dl.dataset)
        perte_val, s = evaluer(val_dl)
        historique.append(dict(epoque=ep, perte_train=perte_train, perte_val=perte_val, **s))
        marque = ''
        if s['IoU'] > meilleur:
            meilleur = s['IoU']; torch.save(modele.state_dict(), POIDS); marque = '  <- meilleur'
        print(f"époque {ep:2d} | perte train {perte_train:.3f} | perte val {perte_val:.3f} | "
              f"IoU val {s['IoU']:.3f} | Dice val {s['Dice']:.3f} | {time.time() - t0:.0f} s{marque}")

# Le code suivant teste le meilleur modèle sur les paires qu'il n'a jamais vues. Elle affiche les
# scores, le nombre de fausses alertes sur les paires sans changement, et le score pour chaque étape
# de croissance.

# Scores sur le test
# Cette étape ne fait rien si ENTRAINER = False.
if ENTRAINER:
    modele.load_state_dict(torch.load(POIDS, map_location=device))
    perte_test, s_test = evaluer(test_dl)
    print('Scores sur le test :')
    for k, v in s_test.items():
        print(f'  {k:10s} {v:.3f}')

    @torch.no_grad()
    def predire(nom):
        x, y = Paires([nom])[0]
        p = torch.sigmoid(modele.eval()(x[None].to(device)))[0, 0].cpu().numpy()[:540]
        return p, y[0].numpy()[:540]

    aucun = [n for n in paires['test'] if '_aucun_' in n]
    fausses = sum((predire(n)[0] > 0.5).sum() > 100 for n in aucun)
    print(f'Fausses alertes sur les paires sans changement : {fausses} sur {len(aucun)}')

    # Scores selon l'étape comparée
    for etape in ['t0t1', 't1t2', 't2t3', 't0t3']:
        tp = fp = fn = 0
        for n in [x for x in paires['test'] if x.endswith(etape)]:
            p, y = predire(n); p = p > 0.5; y = y > 0.5
            tp += (p & y).sum(); fp += (p & ~y).sum(); fn += (~p & y).sum()
        print(f'{etape} : IoU {tp / (tp + fp + fn + 1e-9):.3f}')



# 3. Chargement des modèles

# Le code suivant charge les quatre modèles. Le modèle d'évolution (meilleur_modele.pt). Le modèle des
# rails du groupe : le script cherche le fichier best.pt qui se trouve sur le GitHub du groupe, dans
# YOLO26/runs/semantic/train/weights. Et le modèle de végétation de Zahra : son code (dossier
# segformer du GitHub, fichier segmentation_scene.py) est recopié sans modification dans le code. Il
# utilise SegFormer-B5 entraîné sur ADE20K, un modèle public téléchargé automatiquement depuis Hugging
# Face, il n'y a donc rien à fournir. Enfin, le modèle de profondeur utilisé par Salma, Depth Anything
# V2 : il est aussi public et téléchargé automatiquement.

# Modèle d'évolution : même forme qu'à l'entraînement, puis on charge les poids appris
modele = smp.Unet('resnet34', encoder_weights=None, in_channels=6, classes=1).to(device)
modele.load_state_dict(torch.load(POIDS, map_location=device))
modele.eval()

# Modèle des rails (YOLO26, segmentation de la voie)
POIDS_RAILS = demander_fichier(POIDS_RAILS, 'best.pt du modèle des rails')
modele_rails = YOLO(POIDS_RAILS)

# Modèle de végétation : code de Zahra (GitHub, segformer/segmentation_scene.py), recopié sans modification.
# SegFormer-B5 entraîné sur ADE20K, modèle public téléchargé automatiquement.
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

from PIL import Image
segmenteur_scene = SceneSegmenter(device=device)
# Modèle de profondeur de Salma : Depth Anything V2 Small, modèle public téléchargé automatiquement.
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
processeur_profondeur = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
modele_profondeur = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
print('Les quatre modèles sont chargés')



# 4. Les images à comparer

# Il faut garder une seule des trois options suivantes, les autres restent en commentaire. Elles
# donnent toutes le même résultat : deux dossiers, avant et apres, avec des images numérotées
# 00000.jpg, 00001.jpg, et ainsi de suite. Le même numéro doit correspondre, à peu près, au même
# endroit.
#
# Option 1, activée : un morceau du trajet de Nordland en Norvège, téléchargé automatiquement. Ce sont
# des images de la télévision norvégienne NRK, filmées en 2012 à chaque saison, issues du jeu de
# données Hugging Face Somayeh-h/Nordland (licence CC BY-NC-SA 4.0). Il y a environ une image par
# seconde de trajet, en 640 x 360. Le printemps sert d'image avant et l'été d'image après. DEBUT donne
# le numéro de la première image (2000 correspond au passage près de Værnes). Le téléchargement prend
# 20 à 30 minutes, car il faut lire de gros fichiers où les images sont mélangées. Si la connexion est
# coupée, il reprend tout seul.

DEBUT = 2000        # numéro de la première image (2000 = le morceau présenté ; 5000 = autre morceau)
NB_IMAGES = 300     # nombre d'images (environ 1 par seconde de trajet)
SORTIE = os.path.join(TRAVAIL, 'donnees')   # les dossiers avant et apres seront créés ici

URL = 'https://huggingface.co/datasets/Somayeh-h/Nordland/resolve/main/data/{}.tar.gz'
numero = lambda nom: int(re.findall(r'\d+', os.path.basename(nom))[-1])

class FluxAvecReprise(io.RawIOBase):
    """Lit le fichier en ligne. Si la connexion est coupée, reprend au même octet (en-tête Range)."""
    def __init__(self, url):
        self.url, self.pos, self.r = url, 0, None
        self._ouvrir()
    def _ouvrir(self):
        if self.r is not None:
            self.r.close()
        entetes = {'Range': f'bytes={self.pos}-'} if self.pos else {}
        self.r = requests.get(self.url, stream=True, timeout=60, headers=entetes)
        self.r.raise_for_status()
        if self.pos and self.r.status_code != 206:
            raise RuntimeError("Le serveur ne permet pas de reprendre le téléchargement")
    def readable(self):
        return True
    def readinto(self, b):
        for essai in range(20):
            try:
                data = self.r.raw.read(len(b))
                b[:len(data)] = data
                self.pos += len(data)
                return len(data)
            except Exception as e:
                print(f'  connexion coupée ({type(e).__name__}), reprise à {self.pos / 1e9:.1f} Go...')
                time.sleep(3)
                self._ouvrir()
        raise RuntimeError('Trop de coupures de connexion')

MARGE = 2   # en été, on prend aussi 2 images avant et après, pour trouver la meilleure correspondance

def telecharger(saison, marge=0):
    dossier = os.path.join(SORTIE, {'spring': 'avant', 'summer': 'apres'}[saison])   # printemps = avant, été = après
    os.makedirs(dossier, exist_ok=True)
    voulus = set(range(max(0, DEBUT - marge), DEBUT + NB_IMAGES + marge))
    deja = {int(f[:-4]) for f in os.listdir(dossier) if f.endswith('.jpg')}
    manquants = voulus - deja
    if not manquants:
        print(f'{saison} : déjà téléchargé')
        return
    # Les images ne sont pas rangées dans l'ordre dans le fichier : il faut le lire jusqu'à les trouver toutes.
    vus = 0
    with tarfile.open(fileobj=io.BufferedReader(FluxAvecReprise(URL.format(saison)), 1 << 20), mode='r|gz') as tar:
        for m in tar:
            if not m.isfile() or not m.name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            vus += 1
            n = numero(m.name)
            if n in manquants:
                data = tar.extractfile(m).read()
                im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                cv2.imwrite(os.path.join(dossier, f'{n:05d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                manquants.discard(n)
                if not manquants:
                    break
            if vus % 2000 == 0:
                print(f'  {saison} : {vus} images lues, {len(voulus) - len(manquants)} gardées sur {len(voulus)}')
    print(f'{saison} : {len(voulus) - len(manquants)} images gardées sur {len(voulus)}')

t0 = time.time()
telecharger('spring')
telecharger('summer', marge=MARGE)
print(f'Terminé en {time.time() - t0:.0f} s')

# Option 2, désactivée : deux dossiers d'images, un pour chaque passage. Les images sont prises dans
# l'ordre de leur nom. Pour l'utiliser, sélectionner les lignes de l'option puis appuyer sur Ctrl et /
# pour enlever les # au début des lignes, et changer les deux chemins.

# DOSSIER_IMAGES_AVANT = r'C:\chemin\vers\avant'   # à changer : dossier des images du premier passage
# DOSSIER_IMAGES_APRES = r'C:\chemin\vers\apres'   # à changer : dossier des images du deuxième passage
# SORTIE = os.path.join(TRAVAIL, 'donnees')
# MARGE = 2   # on compare chaque image « avant » aux images « après » voisines (± 2) et on garde la plus ressemblante
#
# def copier_images(source, destination):
#     """Copie les images en les renommant 00000.jpg, 00001.jpg... dans l'ordre de leur nom."""
#     os.makedirs(destination, exist_ok=True)
#     noms = sorted(f for f in os.listdir(source) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
#     for k, nom in enumerate(noms):
#         im = cv2.imread(os.path.join(source, nom))
#         cv2.imwrite(os.path.join(destination, f'{k:05d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
#     print(destination, ':', len(noms), 'images')
#
# copier_images(DOSSIER_IMAGES_AVANT, os.path.join(SORTIE, 'avant'))
# copier_images(DOSSIER_IMAGES_APRES, os.path.join(SORTIE, 'apres'))
# DEBUT, NB_IMAGES = 0, len(os.listdir(os.path.join(SORTIE, 'avant')))

# Option 3, désactivée : deux vidéos du même trajet à deux dates. On en garde quelques images par
# seconde. Les deux vidéos doivent commencer au même endroit et le train doit rouler à peu près à la
# même vitesse. Sinon, il faudrait d'abord associer les images grâce à la position GPS, ce qui n'est
# pas encore fait ici.

# VIDEO_AVANT = r'C:\chemin\vers\video_avant.mp4'   # à changer : vidéo du premier passage
# VIDEO_APRES = r'C:\chemin\vers\video_apres.mp4'   # à changer : vidéo du deuxième passage
# IMAGES_PAR_SECONDE_EXTRAITES = 1           # combien d'images garder par seconde de vidéo
# SORTIE = os.path.join(TRAVAIL, 'donnees')
# MARGE = 2
#
# def extraire_images(video, destination, par_seconde):
#     """Lit la vidéo image par image et garde par_seconde images par seconde, nommées 00000.jpg, 00001.jpg..."""
#     os.makedirs(destination, exist_ok=True)
#     cap = cv2.VideoCapture(video)
#     fps = cap.get(cv2.CAP_PROP_FPS) or 25
#     pas = max(1, round(fps / par_seconde))   # par exemple 25 images/s et 1 image gardée par seconde : on en garde 1 sur 25
#     i = k = 0
#     while True:
#         ok, im = cap.read()
#         if not ok:
#             break
#         if i % pas == 0:
#             cv2.imwrite(os.path.join(destination, f'{k:05d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
#             k += 1
#         i += 1
#     cap.release()
#     print(destination, ':', k, 'images')
#
# extraire_images(VIDEO_AVANT, os.path.join(SORTIE, 'avant'), IMAGES_PAR_SECONDE_EXTRAITES)
# extraire_images(VIDEO_APRES, os.path.join(SORTIE, 'apres'), IMAGES_PAR_SECONDE_EXTRAITES)
# DEBUT, NB_IMAGES = 0, len(os.listdir(os.path.join(SORTIE, 'avant')))



# 5. Analyse

# Le code suivant fait l'analyse complète. Pour chaque image avant, elle cherche d'abord l'image après
# la plus ressemblante parmi les cinq voisines, car les deux passages ne sont pas parfaitement
# synchronisés. Elle aligne ensuite les deux images en cherchant des points communs (méthode ORB
# d'OpenCV) et refuse l'alignement s'il déforme trop l'image.
#
# Le modèle d'évolution colorie alors ce qui a changé. On garde seulement les zones qui sont surtout
# de la végétation qui a poussé : le code de segmentation de Zahra (SegFormer, dossier segformer du
# GitHub) repère la végétation dans les deux images, et on garde celle qui est nouvelle dans l'image
# après ou qui est devenue plus verte (indice ExG, deux fois le vert moins le rouge et le bleu).
# Chaque zone est ensuite étendue à toute la plante. Les bâtiments, les personnes ou le pont sont
# ainsi enlevés. Comme chez Zahra, l'herbe basse n'est pas comptée. On peut revenir à l'ancien filtre,
# qui utilise seulement la couleur verte, avec FILTRE_VEGETATION = 'couleur'.
#
# Pour le gabarit, le modèle des rails trouve la voie et le gabarit est calculé avec le code
# gabarit_bis du GitHub du groupe, repris tel quel : formule du sténopé, profil de 3 m de large et 3,2
# m de haut, jusqu'à 30 m devant le train. Seule la focale est adaptée à la taille de nos images.
# Chaque plante reçoit un niveau : rouge si elle entre dans le gabarit, orange si elle est à moins de
# 1 m, vert sinon.
#
# Enfin, une alerte n'est donnée que si la végétation est détectée sur au moins trois images de suite.
# Les images trop sombres (tunnel) et le logo de la chaîne sont ignorés. Le résultat est enregistré
# dans le tableau resultats_evolution.xlsx : une ligne par endroit, avec évolution détectée (oui ou
# non), le pourcentage de l'image où la végétation a poussé, le niveau par rapport au gabarit, et
# trois mesures en mètres : la distance entre la végétation et le bord du gabarit (0 si elle est
# dedans), sa distance devant le train et sa hauteur. Ces mesures ne sont données que pour la
# végétation à moins de 30 m, là où la voie est assez bien vue pour mesurer ; sinon la remarque
# l'indique.
#
# La profondeur de Salma sert à vérifier la distance des plantes. Depth Anything V2 donne une
# profondeur relative, que l'on met en mètres grâce aux rails (méthode de Salma). Quand une plante
# semble dans le gabarit sur l'image mais qu'elle est en réalité plus de 14 m derrière le sol de la
# voie, ou à plus de 30 m, c'est un arbre lointain : elle ne compte pas dans le gabarit. On peut
# enlever cette étape avec UTILISER_PROFONDEUR = False.

MARGE = globals().get('MARGE', 2)   # nombre d'images voisines testées de chaque côté (défini dans l'option choisie)

SEUIL_ALERTE = 0.5      # alerte si plus de 0,5 % de l'image contient de la végétation qui a poussé
TAILLE_MIN = 300        # on ignore les taches de moins de 300 pixels
W, H = 960, 540
MOY = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# On regarde toute l'image (le gabarit sera ajouté plus tard avec la détection de la voie)
ZONE = np.ones((H, W), bool)
ELARGISSEMENT = 40   # en pixels : jusqu'où on peut étendre une détection pour couvrir toute la végétation qui a poussé

def preparer(im):
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return (im.astype(np.float32) / 255 - MOY) / STD

@torch.no_grad()
def modele_seul(A, B):
    x = np.concatenate([preparer(A), preparer(B)], axis=2)
    x = np.pad(x, ((0, 4), (0, 0), (0, 0)), mode='reflect')
    x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(device)
    return torch.sigmoid(modele(x))[0, 0].cpu().numpy()[:H] > 0.5

def recalage_raisonnable(Hm, part_bons_points):
    """Refuse les recalages qui déforment trop l'image (les deux images sont presque prises au même endroit)."""
    Hm = Hm / Hm[2, 2]
    coins = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
    deplacement = np.linalg.norm(cv2.perspectiveTransform(coins, Hm) - coins, axis=2).max()
    echelle = np.sqrt(abs(np.linalg.det(Hm[:2, :2])))
    return part_bons_points > 0.25 and deplacement < 0.15 * W and 0.85 < echelle < 1.18

def difference(A, B):
    ga = cv2.GaussianBlur(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    gb = cv2.GaussianBlur(cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    ga = (ga - ga.mean()) / (ga.std() + 1e-6); gb = (gb - gb.mean()) / (gb.std() + 1e-6)
    return np.abs(ga - gb).mean()

def aligner(A, B):
    """Recale B sur A. Renvoie B recalé et la zone valide (où B recalé existe)."""
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), None)
    kb, db = orb.detectAndCompute(cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), None)
    tout = np.ones((H, W), bool)
    if da is None or db is None:
        return B, tout
    paires = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da), key=lambda m: m.distance)[:600]
    if len(paires) < 30:
        return B, tout
    src = np.float32([kb[m.queryIdx].pt for m in paires])
    dst = np.float32([ka[m.trainIdx].pt for m in paires])
    Hm, ok = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if Hm is None or ok.sum() < 25 or not recalage_raisonnable(Hm, ok.mean()):
        return B, tout
    Bw = cv2.warpPerspective(B, Hm, (W, H), borderMode=cv2.BORDER_REFLECT)
    if difference(A, Bw) >= difference(A, B):
        return B, tout                                         # le recalage n'aide pas : on garde l'image d'origine
    valide = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H)) > 0
    valide = cv2.erode(valide.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return Bw, valide

def indice_vert(im):
    f = cv2.GaussianBlur(im, (7, 7), 0).astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    s = b + g + r + 1
    return (2 * g - r - b) / s, s / 3

FILTRE_VEGETATION = 'segformer'   # 'segformer' (modèle de végétation de Zahra) ou 'couleur' (règle sur le vert seule)

def masque_vegetation(im):
    """Masque de végétation avec le code de Zahra : toutes les zones du groupe vegetation (arbre, plante, palmier),
    à la taille de nos images."""
    zones = segmenteur_scene.detect(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), target_size=(H, W))
    m = np.zeros((H, W), bool)
    for z in zones:
        if z['group'] == 'vegetation':
            m |= z['mask']
    return m

def vegetation_qui_pousse(A, B):
    va, _ = indice_vert(A)
    vb, lum = indice_vert(B)
    if FILTRE_VEGETATION == 'segformer':
        veg_A, veg_B = masque_vegetation(A), masque_vegetation(B)
        # végétation dans l'image après, qui n'était pas là avant ou qui est devenue plus verte (arbre qui a pris ses feuilles)
        return veg_B & (~veg_A | (vb - va > 0.02))
    hsv = cv2.cvtColor(B, cv2.COLOR_BGR2HSV)
    # vert en été : teinte entre le jaune-vert et le vert-bleu, assez saturé (enlève le gris, le ciel, le jaune et le rouge)
    vert_ete = (vb > 0.03) & (hsv[..., 0] >= 28) & (hsv[..., 0] <= 100) & (hsv[..., 1] > 20) & (lum > 25)
    return vert_ete & (vb - va > 0.02)          # et plus vert qu'au printemps

PART_VEGETATION_MIN = 0.3   # une zone qui a changé est gardée si au moins 30 % de ses pixels sont de la végétation qui a poussé

def garder_vegetation(change, pousse):
    """Garde les taches de changement qui sont surtout de la végétation qui a poussé,
    puis les étend à toute la végétation qui a poussé autour, pour colorier la plante en entier."""
    m = cv2.morphologyEx(change.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    garder = np.zeros(n, bool)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < TAILLE_MIN:
            continue
        tache = lab == k
        garder[k] = pousse[tache].mean() >= PART_VEGETATION_MIN
    gardees = garder[lab]
    if not gardees.any():
        return gardees
    # extension : la végétation qui a poussé, reliée aux taches gardées et pas trop loin d'elles
    p = cv2.morphologyEx(pousse.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    proche = cv2.dilate(gardees.astype(np.uint8), np.ones((2 * ELARGISSEMENT + 1,) * 2, np.uint8)) > 0
    n2, lab2 = cv2.connectedComponents(p & proche.astype(np.uint8))
    touchees = np.unique(lab2[gardees & (lab2 > 0)])
    etendu = np.isin(lab2, touchees) & (lab2 > 0)
    final = gardees | etendu
    final = cv2.morphologyEx(final.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    return final

# Testé : égaliser la lumière rend les images d'été pâles et le filtre végétation ne reconnaît plus le vert.
# On le laisse donc désactivé.
EGALISER_LUMIERE = False

# Logo NRK en haut à droite des vidéos : on l'ignore
LOGO = np.zeros((H, W), bool); LOGO[:int(0.12 * H), int(0.84 * W):] = True

def egaliser_lumiere(A, B):
    """Donne à B la même luminosité moyenne et le même contraste que A (canal L de l'espace Lab).
    Les couleurs (a, b) ne sont pas touchées, pour ne pas effacer le vert de la végétation."""
    la = cv2.cvtColor(A, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(B, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lb[..., 0]
    lb[..., 0] = np.clip((L - L.mean()) / (L.std() + 1e-6) * la[..., 0].std() + la[..., 0].mean(), 0, 255)
    return cv2.cvtColor(lb.astype(np.uint8), cv2.COLOR_LAB2BGR)

def meilleure_image_ete(A, i):
    """Les deux vidéos ne sont pas parfaitement synchronisées : on cherche, parmi les images d'été
    i-2 à i+2, celle qui ressemble le plus à l'image de printemps."""
    A = cv2.resize(A, (W, H), interpolation=cv2.INTER_AREA)
    meilleur, score_min = None, None
    for j in range(i - MARGE, i + MARGE + 1):
        chemin = os.path.join(SORTIE, 'apres', f'{j:05d}.jpg')
        if not os.path.exists(chemin):
            continue
        B = cv2.imread(chemin)
        score = difference(A, cv2.resize(B, (W, H), interpolation=cv2.INTER_AREA))
        if score_min is None or score < score_min:
            meilleur, score_min = (j, B), score
    return meilleur

# Gabarit : code repris tel quel du GitHub du groupe (fichier gabarit/gabarit_bis, de Nils)
# Paramètres de la voie
ECARTEMENT_RAILS_M = 1.435  # Largeur standard entre les rails (m)
DISTANCE_MAX_Z = 30.0       # Distance max de détection (m) 
NB_POINTS_IGNORE = 3        # Les 3 premiers points en bas de l'image sont ignorés (avt du train)

# Calibration de la caméra (différents selon la position de la caméra --> à automatiser ou métadonnée supp)
FOCALE = 1920.0             # Focale estimée en pixels (image 1920x1080)
CX_REEL = 1105.0            # calibration du centre optique horizontal (si caméra posée pas alignée avec l'axe de la voie)
CY_REEL = 540.0             # centre optique vertical (idem que horizontal)

# Profil du gabarit UIC 
PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],  # Point bas droit
    [ 1.5, 2.2],  # Point milieu droit 
    [ 0.8, 3.2],  # Point haut droit 
    [-0.8, 3.2],  # Point haut gauche 
    [-1.5, 2.2],  # Point milieu gauche
    [-1.5, 0.0]   # Point bas gauche
])

# =============================================================================
# 2. FONCTION DE CHARGEMENT ET FILTRAGE DES DONNÉES EN ENTRÉE
# =============================================================================

def charger_donnees_image(chemin_csv, seconde_cible):
    """
    Charge le CSV produit par le modèle YOLO/RailSem et extrait les points (lissés) pr une seconde précise.
    """
    if not os.path.exists(chemin_csv):
        print(f"[ERREUR] Fichier introuvable : {chemin_csv}")
        return None

    # Lecture complète du fichier CSV
    df = pd.read_csv(chemin_csv)
    
    # Filtrage pour ne garder que l'image correspondant à la seconde demandée
    df_sec = df[df["second"] == seconde_cible].copy()
    
    if len(df_sec) == 0:
        print(f"[INFO] Aucune donnée pour la seconde {seconde_cible}.")
        return None

    # On trie les points du bas de l'image vers le haut (y_px décroissant car Y=0 en haut))
    # On ignore les détections où la largeur de la voie est (w < 5 pixels)
    df_tri = df_sec.sort_values("y_px", ascending=False).query("width_smoothed_px > 5.0")
    
    if len(df_tri) < (NB_POINTS_IGNORE + 3):
        return None # Sécu si pas assez de points pour tracer une courbe

    return df_tri

# =============================================================================
# PROJECTION 3D ET REPÈRE DE FRENET
# =============================================================================

def calculer_gabarit_3d(df_image):
    """
    Transforme les pixels 2D en coordonnées 3D (X, Y, Z), calcule le repère 
    mobile (T, N, B (Frenet)) et prolonge le gabarit.
    """
    # 1. Extraction des pixels lissés 
    u_px = df_image["center_x_smoothed_px"].values # position horizontale du centre
    v_px = df_image["y_px"].values # position verticale du centre
    w_px = df_image["width_smoothed_px"].values # largeur de la voie en pixels 

    # 2. RÉTRO-PROJECTION 3D (Formule du sténopé)
    # Z (Profondeur en m) = Focale (pixels) * Taille réelle écartement rail (m) / Taille apparente (pixels)
    Z_brut = (FOCALE * ECARTEMENT_RAILS_M) / w_px
    
    # X (Latéral) = Déport de la voie par rapport au centre optique défini + haut (+ = à droite, - = à gauche), proportionnel à Z
    X_brut = ((u_px - CX_REEL) * Z_brut) / FOCALE
    
    # Y (Hauteur) : On force la voie à être parfaitement plate (Y = 0) -> évite les erreurs de comptage de pixel faisant varier la hauteur de la voie
    Y_brut = np.zeros_like(Z_brut) 

    # On masque les points trop lointains ou trop proches de la caméra
    masque = (Z_brut <= DISTANCE_MAX_Z) & (Z_brut > 0.5)
    pts_axe = np.column_stack([X_brut[masque], Y_brut[masque], Z_brut[masque]])[NB_POINTS_IGNORE:]
    N = len(pts_axe)
    
    if N < 2:
        return None, None

    # 3. CALCUL DU REPÈRE DE FRENET LOCAL
    # Vecteur Tangent (T) : Direction vers laquelle la voie pointe
    tangentes = np.gradient(pts_axe, axis=0) # calcul dérivée par différence finie (Pi+1 - Pi-1)/2
    normes = np.linalg.norm(tangentes, axis=1, keepdims=True) # rac(Tx² + Ty² + Tz²)
    T_vecs = tangentes / np.maximum(normes, 1e-6) # vecteurs unitaires
    T_vecs[0] = T_vecs[1] # Sécurisation du premier point car différence finie impossible pour lui 
    
    # Vecteur Vertical empêchant le gabarit de se retourner lors d'une suite de virages de direction différente (point d'ancrage)
    up_world = np.array([0.0, 1.0, 0.0])
    
    # Listes pour stocker les 6 arêtes 3D du gabarit
    aretes = [[] for _ in range(len(PROFIL_HEXAGONE))]

    # 4. Formation du volume
    for i in range(N): # N reste le nombre entier de points (len(pts_axe))
        C = pts_axe[i] # centre de la voie à ce point     
        T = T_vecs[i] # Direction de la voie 
        if T[2] < 0: # Force la tangente à pointer "vers l'avant"
            T = -T
            
        # Vecteur Normal principal (N) : Perpendiculaire à T et au sol (Traverse)
        N_vec = np.cross(T, up_world)
        norme_N = np.linalg.norm(N_vec)
        N_vec = np.array([1.0, 0.0, 0.0]) if norme_N < 1e-6 else N_vec / norme_N
        
        # Vecteur Binormal (B) : Perpendiculaire à N et T (Hauteur)
        B_vec = np.cross(N_vec, T)
        B_vec = B_vec / np.linalg.norm(B_vec)

        # On place chaque sommet du profil hexagonal dans l'espace 3D
        for k, (u_loc, v_loc) in enumerate(PROFIL_HEXAGONE):
            point_3d = C + (u_loc * N_vec) + (v_loc * B_vec)
            aretes[k].append(point_3d)

    return pts_axe, [np.array(a) for a in aretes]
# Adaptation à nos images (seuls changements) : les images sont réduites à 960 x 540,
# donc la focale de gabarit_bis (1920 px pour 1920 px de large) est divisée par 2,
# et le centre optique est pris au centre de l'image.
FOCALE = 1920.0 * W / 1920
CX_REEL = W / 2
CY_REEL = H / 2

import pandas as pd
ECARTEMENT_M = ECARTEMENT_RAILS_M
PROFIL_GABARIT = PROFIL_HEXAGONE
DISTANCE_MAX_M = DISTANCE_MAX_Z
MARGE_ORANGE_M = 1.0           # zone orange : végétation à moins de 1 m du gabarit
LARGEUR_MIN = FOCALE * ECARTEMENT_M / DISTANCE_MAX_M   # largeur de la voie (px) à 30 m

def trouver_voie(A):
    """Bords de la voie ligne par ligne avec le modèle des rails, lissés par un polynôme."""
    r = modele_rails(A, conf=0.6, imgsz=640, verbose=False, device=0 if device == 'cuda' else 'cpu')[0]
    sm = getattr(r, 'semantic_mask', None)
    if sm is None:
        return None
    m = (sm.data.squeeze().cpu().numpy() == 1).astype(np.uint8)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    ys = [y for y in range(0, H, 4) if m[y].sum() >= 3]
    if len(ys) < 25:
        return None
    ys = np.array(ys)
    g = np.array([np.where(m[y])[0].min() for y in ys]); d = np.array([np.where(m[y])[0].max() for y in ys])
    pc = np.polyfit(ys, (g + d) / 2, 2); pw = np.polyfit(ys, d - g, 1)
    y_haut = ys.min()
    yy = np.arange(y_haut, H, 4)
    largeur = np.polyval(pw, yy)
    ok = largeur > 4
    return yy[ok], np.polyval(pc, yy)[ok], largeur[ok]

def demi_largeur(hauteur, marge=0.0):
    """Demi-largeur du gabarit (m) à une hauteur donnée, profil hexagonal de gabarit_bis (+ marge pour la zone orange)."""
    h = np.asarray(hauteur, np.float32)
    dl = np.where(h <= 2.2, 1.5, 1.5 - (h - 2.2) * 0.7)          # 1,5 m jusqu'à 2,2 m, puis 0,8 m à 3,2 m
    dl = np.where((h < 0) | (h > 3.2 + marge), -1, dl + marge)
    return dl

UTILISER_PROFONDEUR = True    # False pour revenir à la version sans profondeur
ECART_MAX_DERRIERE_M = 14.0   # règle de Salma : une zone plus loin que le sol de la voie + 14 m est derrière

@torch.no_grad()
def profondeur_metres(im, voie):
    """Carte de profondeur en mètres, méthode de Salma (build_calibrated_3d_scene).
    Depth Anything V2 donne une profondeur relative. On la met à l'échelle avec les rails :
    à chaque ligne, la largeur de la voie donne la vraie distance (focale x 1,435 m / largeur),
    et on ajuste une droite entre la valeur du modèle et 1 / distance."""
    if voie is None:
        return None
    entree = processeur_profondeur(images=Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(device)
    sortie = modele_profondeur(**entree)
    raw_disp_map = torch.nn.functional.interpolate(sortie.predicted_depth.unsqueeze(1), size=(H, W),
                                                   mode="bicubic", align_corners=False).squeeze().cpu().numpy()
    yy, centre, largeur = voie
    # Les lignes suivantes reprennent le code de Salma (rails gauche, milieu et droite)
    dist_full = (FOCALE * ECARTEMENT_M) / np.maximum(4.0, largeur)
    true_disp_rails_full = 1.0 / dist_full
    yi_f = np.clip(np.round(yy).astype(np.int32), 0, H - 1)
    xLi_f = np.clip(np.round(centre - largeur / 2).astype(np.int32), 0, W - 1)
    xMi_f = np.clip(np.round(centre).astype(np.int32), 0, W - 1)
    xRi_f = np.clip(np.round(centre + largeur / 2).astype(np.int32), 0, W - 1)
    mono_samples = np.median(
        np.vstack([raw_disp_map[yi_f, xLi_f], raw_disp_map[yi_f, xMi_f], raw_disp_map[yi_f, xRi_f]]),
        axis=0
    ).astype(np.float32)
    valid = np.isfinite(mono_samples) & np.isfinite(true_disp_rails_full)
    if np.sum(valid) < 8:
        return None
    m_fit, t_fit = mono_samples[valid], true_disp_rails_full[valid]
    a, b = np.polyfit(m_fit, t_fit, deg=1)
    for _ in range(3):
        res = np.abs((a * m_fit + b) - t_fit)
        keep = res <= max(0.005, 1.5 * np.median(res))
        if np.sum(keep) < 6:
            break
        a, b = np.polyfit(m_fit[keep], t_fit[keep], deg=1)
    a = float(max(a, 1e-6))
    b = float(b)
    cal_disp_map = np.maximum(1.0 / 200.0, a * raw_disp_map + b).astype(np.float32)
    return (1.0 / cal_disp_map).astype(np.float32)

MESURES = {}   # mesures en mètres de la dernière image (pour l'Excel)

def niveaux_vegetation(final, voie, profondeur=None):
    """Pour chaque pixel de végétation : 2 = dans le gabarit, 1 = à moins de 1 m, 0 = plus loin.
    Chaque colonne d'une tache est posée au sol à son point le plus bas : ce point donne la distance
    (largeur de la voie à cette ligne), puis on calcule la position latérale et la hauteur en mètres."""
    niv = np.zeros((H, W), np.uint8)
    MESURES.clear()
    if voie is None or not final.any():
        return niv
    yy, centre, largeur = voie
    n, lab = cv2.connectedComponents(final.astype(np.uint8))
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs]
    base = np.zeros((n, W), np.int32)
    np.maximum.at(base, (ids, xs), ys)                            # ligne la plus basse par tache et par colonne
    yb = base[ids, xs]
    yb_lim = np.clip(yb, yy.min(), yy.max())
    c = np.interp(yb_lim, yy, centre); e = np.interp(yb_lim, yy, largeur) / ECARTEMENT_M
    X = np.abs(xs - c) / e
    Z = (yb - ys) / e
    largeur_base = np.interp(yb_lim, yy, largeur)
    connu = (yb >= yy.min()) & (largeur_base >= LARGEUR_MIN)      # plus loin que 30 m ou que la voie détectée : non jugé
    rouge = connu & (X <= demi_largeur(Z))
    orange = connu & ~rouge & (X <= demi_largeur(Z, MARGE_ORANGE_M))
    if profondeur is not None:
        # Profondeur de Salma : pour chaque tache, distance réelle de ses pixels proches du gabarit
        # (30e percentile, comme Salma), comparée à la distance du sol de la voie sous la tache.
        # Si la tache est beaucoup plus loin, c'est un arbre derrière : on ne la compte pas dans le gabarit.
        proche = rouge | orange
        retirees = []
        for k in np.unique(ids[proche]):
            sel = proche & (ids == k)
            d_tache = float(np.percentile(profondeur[ys[sel], xs[sel]], 30))
            y_bas = min(int(ys[ids == k].max()), int(yy.max()))
            d_sol = FOCALE * ECARTEMENT_M / float(np.interp(y_bas, yy, largeur))
            if d_tache > DISTANCE_MAX_M or d_tache > d_sol + ECART_MAX_DERRIERE_M:
                retirees.append(k)
                rouge[ids == k] = False
                orange[ids == k] = False
    # Mesures pour l'Excel. Écart au gabarit de chaque pixel jugé : la plus petite marge m telle que
    # le pixel soit dans le gabarit élargi de m (même règle que la zone orange, qui correspond à m = 1 m).
    juge = connu & (Z >= 0)
    if profondeur is not None:
        for k in retirees:
            juge &= ids != k
    MESURES.clear()
    if juge.sum() >= TAILLE_MIN:
        dl0 = np.where(Z <= 2.2, 1.5, 1.5 - (Z - 2.2) * 0.7)
        ecart = np.maximum(0, np.maximum(X - dl0, Z - 3.2))[juge]
        ordre = np.argsort(ecart)[:TAILLE_MIN]                 # les TAILLE_MIN pixels les plus proches du gabarit
        MESURES['ecart_m'] = float(ecart[ordre[-1]])
        MESURES['distance_m'] = float(np.median((FOCALE * ECARTEMENT_M / largeur_base)[juge][ordre]))
        MESURES['hauteur_m'] = float(Z[juge].max())
    niv[ys[orange], xs[orange]] = 1
    niv[ys[rouge], xs[rouge]] = 2
    return niv

def dessiner_gabarit(im, voie):
    """Dessine le gabarit 3D calculé par calculer_gabarit_3d (gabarit_bis), reprojeté dans l'image."""
    if voie is None:
        return
    yy, centre, largeur = voie
    df = pd.DataFrame(dict(center_x_smoothed_px=centre, y_px=yy, width_smoothed_px=largeur))
    df = df.sort_values("y_px", ascending=False).query("width_smoothed_px > 5.0")   # comme charger_donnees_image
    if len(df) < NB_POINTS_IGNORE + 3:
        return
    axe, aretes = calculer_gabarit_3d(df)
    if axe is None:
        return
    # Retour en pixels (sténopé inverse) : u = CX + F.X/Z ; v = ligne du sol à la distance Z - F.Y/Z
    Z_sol = FOCALE * ECARTEMENT_RAILS_M / df.width_smoothed_px.values
    ordre = np.argsort(Z_sol)
    def en_pixels(P):
        X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
        u = CX_REEL + FOCALE * X / Z
        v = np.interp(Z, Z_sol[ordre], df.y_px.values[ordre]) - FOCALE * Y / Z
        return np.stack([u, v], 1).round().astype(np.int32)
    for k, arete in enumerate(aretes):                    # arêtes le long de la voie
        cv2.polylines(im, [en_pixels(arete)], False, (0, 0, 255), 2 if k in (0, len(aretes) - 1) else 1)
    n = len(axe)
    for idx in range(0, n, max(1, n // 4)):              # quelques anneaux (profil hexagonal)
        cadre = np.array([a[idx] for a in aretes])
        cv2.polylines(im, [en_pixels(cadre)], True, (0, 0, 255), 1)

def analyser(A, B):
    A = cv2.resize(A, (W, H), interpolation=cv2.INTER_AREA)
    B = cv2.resize(B, (W, H), interpolation=cv2.INTER_AREA)
    if A.mean() < 30 or B.mean() < 30:
        return None                                           # image trop sombre (tunnel, nuit)
    brut = modele_seul(A, B)
    Bw, valide = aligner(A, B)
    if EGALISER_LUMIERE:
        Bw = egaliser_lumiere(A, Bw)
    valide = valide & ~LOGO
    change = modele_seul(A, Bw) & valide
    final = garder_vegetation(change, vegetation_qui_pousse(A, Bw))
    voie = trouver_voie(A)
    profondeur = profondeur_metres(Bw, voie) if UTILISER_PROFONDEUR else None
    niveaux = niveaux_vegetation(final, voie, profondeur)
    return dict(A=A, B=Bw, brut=brut, final=final, voie=voie, niveaux=niveaux, mesures=dict(MESURES))

noms = sorted(f for f in os.listdir(os.path.join(SORTIE, 'avant')) if f.endswith('.jpg'))
resultats = []
for nom in noms:
    n = nom[:-4]
    A = cv2.imread(os.path.join(SORTIE, 'avant', nom))
    trouve = meilleure_image_ete(A, int(n))
    if trouve is None:
        continue
    j, B = trouve
    r = analyser(A, B)
    if r is None:
        resultats.append(dict(image=n, image_ete=f'{j:05d}', pourcentage_brut=None, pourcentage_zone=None,
                              alerte_image=False, remarque='trop sombre'))
        continue
    pct_zone = 100 * r['final'][ZONE].mean()
    niveau, pct_rouge, pct_orange = 'voie non trouvée', None, None
    if r['voie'] is not None:
        nv = r['niveaux']
        pct_rouge = round(100 * (nv == 2).mean(), 2); pct_orange = round(100 * (nv == 1).mean(), 2)
        niveau = 'rouge' if (nv == 2).sum() >= TAILLE_MIN else 'orange' if (nv == 1).sum() >= TAILLE_MIN else 'vert'
        cv2.imwrite(os.path.join(SORTIE, 'niveaux_' + n + '.png'), nv)
        np.save(os.path.join(SORTIE, 'voie_' + n + '.npy'), np.stack(r['voie']))
    resultats.append(dict(image=n, image_ete=f'{j:05d}', pourcentage_brut=round(100 * r['brut'].mean(), 2),
                          pourcentage_zone=round(pct_zone, 2), alerte_image=pct_zone > SEUIL_ALERTE,
                          pourcentage_dans_gabarit=pct_rouge, pourcentage_proche_gabarit=pct_orange, niveau=niveau, remarque='',
                          ecart_m=r['mesures'].get('ecart_m'), distance_m=r['mesures'].get('distance_m'),
                          hauteur_m=r['mesures'].get('hauteur_m')))
    cv2.imwrite(os.path.join(SORTIE, 'brut_' + n + '.png'), r['brut'].astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(SORTIE, 'final_' + n + '.png'), r['final'].astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(SORTIE, 'ete_aligne_' + n + '.jpg'), r['B'])

import pandas as pd
tableau = pd.DataFrame(resultats)

# Règle des images consécutives : une vraie plante reste visible plusieurs secondes,
# une erreur apparaît souvent sur une seule image. On donne l'alerte seulement si
# la végétation est détectée sur au moins IMAGES_SUITE images à la suite.
IMAGES_SUITE = 3
suite = (tableau.alerte_image != tableau.alerte_image.shift()).cumsum()
longueur = tableau.groupby(suite).alerte_image.transform('size')
tableau['alerte'] = tableau.alerte_image & (longueur >= IMAGES_SUITE)
for r, a in zip(resultats, tableau.alerte):
    r['alerte'] = bool(a)


# Tableau Excel simple : une ligne par endroit
noms_niveaux = {'rouge': 'Rouge : dans le gabarit', 'orange': 'Orange : à moins de 1 m du gabarit',
                'vert': 'Vert : hors gabarit'}
excel = pd.DataFrame({
    'Image': tableau.image,
    'Évolution détectée': np.where(tableau.alerte, 'Oui', 'Non'),
    "Végétation qui a poussé (% de l'image)": tableau.pourcentage_zone,
    'Niveau': [noms_niveaux.get(nv, '') if al else '' for nv, al in zip(tableau.get('niveau', ''), tableau.alerte)],
    'Distance au gabarit (m)': [round(v, 1) if al and pd.notna(v) else None for v, al in zip(tableau.get('ecart_m', pd.Series(np.nan, index=tableau.index)), tableau.alerte)],
    'Distance devant le train (m)': [round(v, 1) if al and pd.notna(v) else None for v, al in zip(tableau.get('distance_m', pd.Series(np.nan, index=tableau.index)), tableau.alerte)],
    'Hauteur de la végétation (m)': [round(v, 1) if al and pd.notna(v) else None for v, al in zip(tableau.get('hauteur_m', pd.Series(np.nan, index=tableau.index)), tableau.alerte)],
    'Remarque': [('végétation à plus de 30 m, distance non mesurée' if al and pd.isna(v) and not rq else rq)
                 for rq, al, v in zip(tableau.remarque.fillna(''), tableau.alerte, tableau.get('ecart_m', pd.Series(np.nan, index=tableau.index)))],
})
excel.to_excel(FICHIER_EXCEL, index=False)
ok = tableau[tableau.remarque == '']
print(f"{len(tableau)} endroits, dont {len(ok)} analysés ({len(tableau) - len(ok)} trop sombres)")
print(f"Images décalées pour mieux correspondre : {(ok.image != ok.image_ete).sum()}")
print(f"Alertes avec le modèle seul (plus de 1 % de l'image) : {(ok.pourcentage_brut > 1).sum()}")
print(f"Alertes après les filtres, image par image : {ok.alerte_image.sum()}")
print(f"Alertes après la règle des {IMAGES_SUITE} images consécutives : {ok.alerte.sum()}")
print('Niveaux par rapport au gabarit (images avec alerte) :', ok[ok.alerte].niveau.value_counts().to_dict())



# 6. Vidéo du résultat

# Le code suivant fabrique la vidéo. À gauche l'image avant, à droite l'image après avec le gabarit en
# rouge et la végétation qui a poussé : en rouge dans le gabarit, en orange à moins de 1 m, en jaune
# plus loin. Un bandeau indique le niveau quand une alerte est donnée. IMAGES_PAR_SECONDE règle la
# vitesse : pour Nordland, 1 correspond à la vitesse réelle du trajet.

IMAGES_PAR_SECONDE = 2   # vitesse de la vidéo : 2 images par seconde
VIDEO = FICHIER_VIDEO
ecrivain = cv2.VideoWriter(VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), IMAGES_PAR_SECONDE, (2 * W, H))
for r in resultats:
    n = r['image']
    A = cv2.resize(cv2.imread(os.path.join(SORTIE, 'avant', n + '.jpg')), (W, H))
    if r['remarque']:
        B = cv2.resize(cv2.imread(os.path.join(SORTIE, 'apres', n + '.jpg')), (W, H))
        texte = 'apres - image trop sombre'
    else:
        B = cv2.imread(os.path.join(SORTIE, 'ete_aligne_' + n + '.jpg'))
        M = cv2.imread(os.path.join(SORTIE, 'final_' + n + '.png'), 0) > 0
        chemin_n = os.path.join(SORTIE, 'niveaux_' + n + '.png')
        NV = cv2.imread(chemin_n, 0) if os.path.exists(chemin_n) else np.zeros((H, W), np.uint8)
        # végétation : rouge dans le gabarit, orange à moins de 1 m, jaune plus loin
        for zone, couleur in ((M & (NV == 0), (0, 220, 255)), (M & (NV == 1), (0, 140, 255)), (M & (NV == 2), (0, 0, 255))):
            B[zone] = (0.45 * B[zone] + 0.55 * np.array(couleur)).astype(np.uint8)
        cnts, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(B, cnts, -1, (255, 255, 255), 2)
        chemin_v = os.path.join(SORTIE, 'voie_' + n + '.npy')
        if os.path.exists(chemin_v):
            voie = tuple(np.load(chemin_v))
            dessiner_gabarit(A, voie); dessiner_gabarit(B, voie)
        texte = f"apres - vegetation qui a pousse : {r['pourcentage_zone']:.1f} % de l'image"
    cv2.putText(A, f'avant - image {n}', (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(B, texte, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if r['alerte']:
        niv = r.get('niveau')
        message, fond = {'rouge': ('ALERTE : vegetation dans le gabarit', (0, 0, 200)),
                         'orange': ('ATTENTION : vegetation a moins de 1 m du gabarit', (0, 120, 230))}.get(
                          niv, ('Vegetation qui a pousse (hors gabarit)', (0, 150, 0)))
        cv2.rectangle(B, (0, H - 60), (W, H), fond, -1)
        cv2.putText(B, message, (15, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    ecrivain.write(np.hstack([A, B]))
ecrivain.release()
print('Vidéo enregistrée :', VIDEO)
