# Objets dans le couloir ferroviaire — gabarit 2D

Ce module ajoute des **masques d'objets** aux rails et à l'axe médian déjà calculés. Il conserve les coordonnées de l'image d'origine et les temps de chaque frame. L'objectif est de fournir à l'équipe gabarit des contours utilisables, avec une trace claire de leur provenance.

La version V2 ajoute des vues rapprochées qui se recouvrent pour chercher les petits déchets. Elle place aussi certaines hypothèses « train » très peu crédibles dans un fichier **à vérifier**, au lieu de les dessiner comme des objets acceptés. Les rails sont repris à l'identique : cette modification n'entraîne pas un nouveau modèle de rails.

**Ce module mesure un recouvrement dans l'image.** Il ne prouve ni la présence d'un obstacle physique sur la voie, ni sa hauteur, ni sa dangerosité. Un objet absent des prédictions peut être manqué. Un score du réseau n'est pas un pourcentage de précision mesurée.

## Commencer

- Pour récupérer les livrables : lire [l'interface d'échange](docs/INTERFACE_GABARIT.md).
- Pour exécuter le code : lire [l'installation et les commandes](docs/REPRODUIRE.md).
- Pour comprendre les scripts : lire [le plan du code](docs/CODE.md).
- Pour comprendre le protocole de comparaison : lire [la validation](docs/VALIDATION.md).

Les vidéos, annotations réelles, fichiers GPS, données d'apprentissage et poids sont à récupérer séparément dans le partage autorisé du groupe. Ils ne sont pas inclus dans ce dossier Git. Les tests fabriquent uniquement des images et des masques synthétiques temporaires.

## Ce qu'il faut donner à l'équipe gabarit

Le dossier de livraison vérifié, préparé séparément, contient une vidéo et les données qui correspondent exactement aux mêmes frames :

| Fichier | Usage |
|---|---|
| `VIDEO_GABARIT_2D.mp4` | Voir les rails, l'axe et les contours retenus |
| `FRAMES.csv` | Retrouver chaque image, son temps, ses dimensions et ses compteurs |
| `RAILS.csv` | Limites du couloir et axe médian, conservés du calcul précédent |
| `OBJETS.csv` | Une ligne par objet retenu et par frame |
| `POINTS_OBJETS.csv` | Points des contours complets et de leur intersection avec le couloir |
| `TXT/frame_XXXXXX.txt` | Détail JSON d'une frame, y compris absence d'objet et hypothèses à vérifier |
| `A_VERIFIER.csv` | Hypothèses « train » mises à part, à ne pas traiter comme une voie libre |

Les clés de correspondance sont `video_id`, `frame_index` et `time_video_s`. Les distances et erreurs réelles inconnues restent vides ; elles ne valent pas zéro. La vitesse n'est pas inventée à partir des images : il faut une donnée externe correctement synchronisée.

## Reproductibilité

Les scripts refusent de réutiliser un dossier de sortie existant. Les entrées, poids et résultats sont contrôlés par SHA-256. Le vérificateur reconstruit indépendamment les masques depuis les contours et vérifie leur correspondance avec les CSV et la vidéo.

La version publiée supprime la dépendance à un ancien dossier local de rendu : `rail_io.py` contient les fonctions nécessaires. Elle utilise le dossier temporaire du système et permet de fournir la vidéo source par `--source`. Ces adaptations de portabilité ne sont pas présentées comme une nouvelle expérience de performance. Les calculs expérimentaux restent associés à leurs propres manifestes et empreintes.

Installation de référence : Python 3.12, Mac Apple Silicon, versions indiquées dans `requirements.txt`. Les tests CPU se lancent avec :

```bash
python -m unittest discover -s . -p 'test_*.py'
```

Ces tests vérifient les calculs et le contrat des fichiers ; ils ne mesurent pas la qualité de détection sur une vidéo réelle.
