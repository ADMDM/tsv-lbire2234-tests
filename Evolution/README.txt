Evolution de la vegetation

Ce dossier detecte la vegetation qui a pousse le long de la voie entre deux passages du train au meme endroit (par exemple printemps et ete), et dit si elle entre dans le gabarit.

Fichiers
Evolution vegetation.ipynb : le notebook complet, a ouvrir dans Google Colab.
meilleur_modele.pt : le modele d'evolution entraine (U-Net).
resultats_evolution.xlsx : le tableau des resultats, une ligne par image.
resultat_evolution.mp4 : la video du resultat.

Utilisation
Ouvrir le notebook dans Colab et lancer toutes les cellules. Colab demande deux fichiers : meilleur_modele.pt (ce dossier) et best.pt, le modele des rails du groupe (YOLO26/runs/semantic/train/weights). Par defaut le notebook teste sur les images Nordland (NRK, Norvege, printemps et ete, Hugging Face Somayeh-h/Nordland, licence CC BY-NC-SA 4.0). On peut aussi donner deux dossiers d'images ou deux videos, les options sont dans la partie 4. Le reentrainement du modele est optionnel (ENTRAINER = True dans la partie 2).

Methode
Le U-Net compare les deux images et colorie ce qui a change. On garde seulement les zones de vegetation devenue plus verte (filtre de couleur ExG), une alerte doit durer au moins 3 images de suite, et le gabarit est calcule avec le code de Nils (gabarit/gabarit_bis). Niveaux : rouge dans le gabarit, orange a moins de 1 m, vert plus loin.

Resultats sur Nordland (300 images)
273 images analysees (27 trop sombres), 77 alertes : 13 rouge, 9 orange, 55 vert.
