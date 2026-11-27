import csv
import json
import os
import threading
import webbrowser
from flask import Flask, jsonify, render_template, request



# EXPORT DU FICHIER: lire le README
# videos_stockees -> disque dur
# videos_enregistrees -> liste de dictionnaire des infoirmations (inclus le chemin vers la vidéo)




app = Flask(__name__)

# Nom du dossier sur ton disque dur où les vidéos seront sauvegardées
DOSSIER_STOCKAGE = "videos_stockees"
os.makedirs(DOSSIER_STOCKAGE, exist_ok=True) # ne recréer pas le dossier s'il existe déjà

# Liste globale en mémoire servant de base de données temporaire pour les informations des vidéos
videos_enregistrees = []



# LECTURE DU CSV DES STANDARDS FERROVIAIRES EN AFRIQUE
def charger_standards_ferroviaires():
    # Lit standard_ferroviaire_Afrique.csv et return un dico 
    chemin_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "standard_ferroviaire_Afrique.csv")
    standards_par_iso3 = {}

    if not os.path.exists(chemin_csv):
        print(f"Attention : le fichier {chemin_csv} est introuvable.")
        return standards_par_iso3

    with open(chemin_csv, mode="r", encoding="utf-8-sig") as f:
        premiere_ligne = f.readline()
        separateur = ";" if ";" in premiere_ligne else ","
        f.seek(0)

        lecteur = csv.reader(f, delimiter=separateur)
        next(lecteur, None)  # Passe la ligne d'en-tête

        for ligne in lecteur:
            # Vérifie que la ligne contient au moins les 4 premières colonnes
            if len(ligne) >= 4:
                code_iso3 = ligne[1].strip().upper() # Colonne 2: code_iso3 du pays (ex: DZA, MAR...)
                nb_str = ligne[3].strip() # Colonne 4: nb_ecartements possible pour le pays (0, 1, 2 ou 3)
                nb_ecartements = int(nb_str) if nb_str.isdigit() else 0

                liste_standards = []
                # Parcourt autant de paires (écartement, type_voie) 
                # -> on le sait car indiqué dans la colonne 4
                for i in range(nb_ecartements):
                    idx_mm = 4 + (i * 2) # Colonnes 5, 7, 9 -> l'écatrement
                    idx_type = 5 + (i * 2) # Colonnes 6, 8, 10 -> le nom

                    if len(ligne) > idx_type:
                        ecartement_mm = ligne[idx_mm].strip()
                        type_voie = ligne[idx_type].strip()
                        if ecartement_mm and type_voie:
                            liste_standards.append(f"{type_voie} ({ecartement_mm} mm)")

                standards_par_iso3[code_iso3] = liste_standards

    return standards_par_iso3


STANDARDS_AFRIQUE = charger_standards_ferroviaires()


# SERVEUR PYTHON (->FLASK) : Réception, sauvegarde et lancement de l'analyse


@app.route("/LBIRE2234")
def page_accueil():
    return render_template("index.html", standards_json=json.dumps(STANDARDS_AFRIQUE))


# Enregistre la vidéo sur le disque et ajoute son dictionnaire à videos_enregistrees
@app.route("/stocker", methods=["POST"])
def stocker():
    video = request.files.get("video")
    nom_choisi = request.form.get("nom").strip()
    pays_selectionne = request.form.get("pays")
    standard_rail = request.form.get("standard_rail")
    resolution = request.form.get("resolution")
    mode_detection = request.form.get("detection_mode")
    mots_detection = json.loads(request.form.get("detection_mots", "[]"))

    # Paramètres du gabarit (largeur et hauteur)
    mode_gabarit = request.form.get("gabarit_mode")
    facteur_largeur = float(request.form.get("gabarit_largeur", 1.0))
    facteur_hauteur = float(request.form.get("gabarit_hauteur", 1.0))
    fichier_gabarit_csv = request.files.get("gabarit_csv")

    # Paramètres frame sampling, compression (60% -> 0.6) et confiance (95% -> 0.95)
    frame_sampling = request.form.get("frame_sampling")
    compression_decimale = round(float(request.form.get("compression_pct", 60)) / 100, 4)
    confiance_decimale = round(float(request.form.get("confiance_pct", 95)) / 100, 4)

    if video and video.filename:
        extension = os.path.splitext(video.filename)[1]
        nouveau_nom_fichier = f"{nom_choisi}{extension}"
        chemin_complet = os.path.join(DOSSIER_STOCKAGE, nouveau_nom_fichier)
        video.save(chemin_complet)

        # Gestion des informations du gabarit selon l'option choisie
        info_gabarit = {"mode": mode_gabarit}
        if mode_gabarit == "Custom dimensions":
            info_gabarit["multiplicateur_largeur"] = facteur_largeur
            info_gabarit["multiplicateur_hauteur"] = facteur_hauteur
        elif mode_gabarit == "Custom profile" and fichier_gabarit_csv and fichier_gabarit_csv.filename:
            nom_csv = f"{nom_choisi}_gabarit.csv"
            chemin_csv_gabarit = os.path.join(DOSSIER_STOCKAGE, nom_csv)
            fichier_gabarit_csv.save(chemin_csv_gabarit)
            info_gabarit["chemin_csv"] = chemin_csv_gabarit

        # Enregistrement complet des métadonnées dans l'historique Python
        infos_video = {
            "nom": nouveau_nom_fichier,
            "pays": pays_selectionne,
            "standard_ferroviaire": standard_rail,
            "resolution_analyse": resolution,
            "chemin": chemin_complet,
            "detection": mode_detection,
            "mots_cles": (mots_detection if mode_detection == "Custom" else []),
            "gabarit": info_gabarit,
            "frame_sampling": frame_sampling,
            "compression": compression_decimale,
            "degre_confiance": confiance_decimale,
        }
        videos_enregistrees.append(infos_video)

        print(f"Vidéo ajoutée à la liste ({len(videos_enregistrees)}) : {infos_video}")

    noms_en_attente = [v["nom"] for v in videos_enregistrees]
    return jsonify({
        "statut": f"Video '{nouveau_nom_fichier}' added to list!",
        "videos_en_attente": noms_en_attente
    })


# Lance le pipeline d'analyse sur toutes les vidéos de videos_enregistrees
@app.route("/analyser", methods=["POST"])
def analyser():
    if not videos_enregistrees:
        return jsonify({"erreur": "No video in the list. Please add at least one video first."})

    print(f"\n=== LANCEMENT DE L'ANALYSE SUR {len(videos_enregistrees)} VIDÉO(S) ===")
    for idx, video_info in enumerate(videos_enregistrees, start=1):
        print(f"[{idx}/{len(videos_enregistrees)}] Traitement de : {video_info['nom']}")
        print(f"    Paramètres : {video_info}")

        #CODE D'ANALYSE VIDÉO ICI

    return jsonify({"statut": f"Analysis started for {len(videos_enregistrees)} video(s)!"})

if __name__ == "__main__":
    threading.Timer(0.5, lambda: webbrowser.open("http://127.0.0.1:5000/LBIRE2234")).start()
    app.run(port=5000)