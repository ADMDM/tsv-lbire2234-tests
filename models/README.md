# Poids pour les essais

Télécharger les trois fichiers de la [release privée tests-csv-v1](https://github.com/ADMDM/tsv-lbire2234-tests/releases/tag/tests-csv-v1) dans ce dossier.
Ils sont ignorés par Git et leurs empreintes sont dans `SHA256.json`.

| Fichier | Utilisation |
|---|---|
| `rails_ego_tsv.pt` | DeepLabV3+ ResNet50, modèle TSV ego-path du 16 octobre, classes background/couloir |
| `yolo26s-seg.pt` | Segmentation publique d'instances pour les objets |
| `dechets.pt` | Modèle déchets TACO de la contribution existante ; optionnel à l'exécution |

Les anciens poids déjà suivis dans `YOLO26/` et `Evolution/` restent à leur place.
Les vidéos et annotations ferroviaires complètes ne sont pas ajoutées : utiliser
les données du groupe ou le petit test synthétique fourni.
