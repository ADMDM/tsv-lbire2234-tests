Evolution de la vegetation

Ce dossier detecte la vegetation qui a pousse le long de la voie entre deux passages du train au meme endroit (par exemple printemps et ete), et dit si elle entre dans le gabarit.

Fichiers
Evolution vegetation.ipynb : le notebook complet, a ouvrir dans Google Colab.
meilleur_modele.pt : le modele d'evolution entraine (U-Net).
resultats_evolution.xlsx : le tableau des resultats, une ligne par image, avec pour chaque alerte la distance au gabarit, la distance devant le train et la hauteur de la vegetation (en metres, jusqu a 30 m).
resultat_evolution.mp4 : la video du resultat.
evolution_vegetation.py : le meme code en script Python (meme resultat que le notebook).

Utilisation
Ouvrir le notebook dans Colab avec un GPU et lancer toutes les cellules. Colab demande deux fichiers : meilleur_modele.pt (ce dossier) et best.pt, le modele des rails du groupe (YOLO26/runs/semantic/train/weights). Les modeles de vegetation et de profondeur sont publics et se telechargent tout seuls. Par defaut le notebook teste sur les images Nordland (NRK, Norvege, printemps et ete, Hugging Face Somayeh-h/Nordland, licence CC BY-NC-SA 4.0). On peut aussi donner deux dossiers d'images ou deux videos, les options sont dans la partie 4. Le reentrainement du modele est optionnel (ENTRAINER = True dans la partie 2).

Methode
Le U-Net compare les deux images et colorie ce qui a change. On garde seulement la vegetation nouvelle ou devenue plus verte, reperee avec le code de segmentation de Zahra (dossier segformer, SegFormer-B5 ADE20K). Une alerte doit durer au moins 3 images de suite. Le gabarit est calcule avec le code de Nils (gabarit/gabarit_bis). La profondeur de Salma (Depth Anything V2, mise en metres avec les rails) sert a enlever du gabarit les arbres qui sont en realite loin derriere la voie. Niveaux : rouge dans le gabarit, orange a moins de 1 m, vert plus loin.
On peut revenir aux versions precedentes avec FILTRE_VEGETATION = 'couleur' et UTILISER_PROFONDEUR = False.

Resultats sur Nordland (300 images)
273 images analysees (27 trop sombres), 99 alertes : 12 rouge, 8 orange, 79 vert.
Version precedente (filtre couleur, sans profondeur) : 77 alertes, 13 rouge, 9 orange, 55 vert.

Lien avec main.py
main.py (dossier main) lance ce notebook pour l'etape evolution. Il faut garder le notebook dans ce dossier, avec meilleur_modele.pt, et ne pas changer les lignes qu'il utilise comme reperes (voir CELLULES_EVOLUTION dans main.py).
