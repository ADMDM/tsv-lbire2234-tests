# Data_science_project_LBIRE2234

L'objectif est de ...

Le répertoire est sous-divisé en XX fichiers qui contiennent chacuns les différentes parties utiles du code.

# images_preprocessing
Ce fichier permet de ...
Il dépent des fichiers et données suivant : ...
Il contient les fonctions ...

# rails_detection
Ce fichier permet de ...
Il dépent des fichiers et données suivant : ...
Il contient les fonctions ...

# main
Remet ensemble les différentes parties de code

## Détection du couloir et de l’axe médian — DeepLabV3+

Le dossier [rails_deeplab/](rails_deeplab/README.md) contient le pipeline de segmentation de la voie parcourue, les tests, les configurations, les résultats agrégés et les exports destinés à l’équipe gabarit. Il complète les autres parties du projet sans modifier leurs programmes.

- [Installer et exécuter le programme](rails_deeplab/docs/DEMARRER.md) — commencer par `cd rails_deeplab`.
- [Comprendre la méthode et ego-path](rails_deeplab/docs/METHODE.md).
- [Lire les résultats et leurs limites](rails_deeplab/docs/RESULTATS.md).
- [Comprendre les CSV pour le gabarit](rails_deeplab/docs/INTERFACE_GABARIT.md).
- [Intégration dans ce dépôt et fichiers à récupérer séparément](rails_deeplab/docs/INTEGRATION_GROUPE.md).

Les vidéos, annotations réelles, données GPS et poids entraînés sont conservés dans l’espace de partage autorisé du groupe, hors Git. Les chiffres documentés correspondent au bilan du 18 octobre 2026 ; cette intégration du code ne constitue pas un nouvel entraînement.

## Objets dans le couloir — gabarit 2D

Le dossier [gabarit_2d/](gabarit_2d/README.md) fournit la segmentation des objets qui recoupent le couloir observé, les exports CSV/TXT et leurs vérificateurs. **La livraison retenue conserve la détection de référence et place à vérifier deux hypothèses « train » ambiguës.** Les rails et l’axe médian sont conservés à l’identique.

- [Lire les CSV et les contours TXT](gabarit_2d/docs/INTERFACE_GABARIT.md).
- [Installer et reproduire](gabarit_2d/docs/REPRODUIRE.md).
- [Comprendre les scripts](gabarit_2d/docs/CODE.md) et [le protocole de validation](gabarit_2d/docs/VALIDATION.md).
- [Résultats vérifiés et 25 réglages expérimentaux non retenus](gabarit_2d/docs/RESULTATS_VALIDATION.md).

Les vues rapprochées et les deux variantes de filtrage n’ont pas satisfait les critères de validation ; aucun gain sur les petits objets n’est annoncé. La vidéo corrigée contient 5 308 frames et le paquet conserve les hypothèses mises à vérifier. Un recouvrement dans l’image ne suffit pas à confirmer un danger physique. Les vidéos, données réelles et poids restent dans le partage autorisé du groupe, hors Git.
