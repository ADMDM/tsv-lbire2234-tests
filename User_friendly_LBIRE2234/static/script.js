const SVG_ICONE_FICHIER = `
    <svg class="file-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
        <polyline points="14 2 14 8 20 8"></polyline>
        <polygon points="10 12 15 15 10 18 10 12" fill="currentColor"></polygon>
    </svg>
`;

// Icône fichier avec badge ".csv" pour le gabarit personnalisé
const SVG_ICONE_CSV = `
    <svg class="csv-icon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
        <path d="M28 4H12a4 4 0 0 0-4 4v32a4 4 0 0 0 4 4h24a4 4 0 0 0 4-4V16z"></path>
        <polyline points="28 4 28 16 40 16"></polyline>
        <rect x="10" y="24" width="28" height="13" rx="3" fill="currentColor" stroke="none"></rect>
        <text x="24" y="33.5" text-anchor="middle" fill="#ffffff" stroke="none" font-family="Segoe UI, sans-serif" font-size="9.5" font-weight="bold">.csv</text>
    </svg>
`;

const dropZone = document.getElementById('drag_and_drop');
dropZone.innerHTML = SVG_ICONE_FICHIER;


// gestion de la partie détection
let motsPersonnalises = [];
const customBox = document.getElementById('detection_personnalisee_box');
const inputMot = document.getElementById('input-mot');
const listeMotsDiv = document.getElementById('liste-mots');

function basculerDetection() {
    const mode = document.querySelector('input[name="mode-detection"]:checked').value;
    customBox.style.display = (mode === 'Custom') ? 'flex' : 'none';
}

inputMot.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        e.preventDefault();
        ajouterMot();
    }
});

function ajouterMot() {
    const mot = inputMot.value.trim();
    if (mot && !motsPersonnalises.includes(mot)) {
        motsPersonnalises.push(mot);
        afficherListeMots();
    }
    inputMot.value = "";
    inputMot.focus();
}

function supprimerMot(index) {
    motsPersonnalises.splice(index, 1);
    afficherListeMots();
}

function afficherListeMots() {
    listeMotsDiv.innerHTML = "";
    motsPersonnalises.forEach((mot, index) => {
        const tag = document.createElement('div');
        tag.className = 'mot-tag';
        tag.innerHTML = `<span>${mot}</span><span class="supprimer-mot" onclick="supprimerMot(${index})">×</span>`;
        listeMotsDiv.appendChild(tag);
    });
}

// Gestion gabarit
const gabaritDimensionsBox = document.getElementById('gabarit_dimensions_box');
const gabaritCsvBox = document.getElementById('gabarit_csv_box');
const gabaritDropZone = document.getElementById('gabarit_drop_zone');
const gabaritFileInput = document.getElementById('gabarit-file-input');
let fichierGabaritCsv = null;

// Initialise la zone de dépôt CSV avec l'icône fichier .csv
gabaritDropZone.innerHTML = SVG_ICONE_CSV;

function basculerGabarit() {
    const mode = document.querySelector('input[name="mode-gabarit"]:checked').value;
    gabaritDimensionsBox.style.display = (mode === 'Custom dimensions') ? 'flex' : 'none';
    gabaritCsvBox.style.display = (mode === 'Custom profile') ? 'flex' : 'none';
}

gabaritDropZone.onclick = () => gabaritFileInput.click();
gabaritFileInput.onchange = (e) => chargerCsvGabarit(e.target.files[0]);

gabaritDropZone.ondragover = (e) => { e.preventDefault(); gabaritDropZone.classList.add('dragover'); };
gabaritDropZone.ondragleave = () => gabaritDropZone.classList.remove('dragover');
gabaritDropZone.ondrop = (e) => {
    e.preventDefault();
    gabaritDropZone.classList.remove('dragover');
    chargerCsvGabarit(e.dataTransfer.files[0]);
};

function chargerCsvGabarit(file) {
    if (!file) return;
    fichierGabaritCsv = file;
    gabaritDropZone.innerHTML = `<strong>${file.name}</strong>`;
}

// génération zone pays et standars ferroviaire

const donneesPays = {
    "Africa": [
        { nom: "Algeria", code: "dz", iso3: "DZA" }, { nom: "Angola", code: "ao", iso3: "AGO" },
        { nom: "Benin", code: "bj", iso3: "BEN" }, { nom: "Botswana", code: "bw", iso3: "BWA" },
        { nom: "Burkina Faso", code: "bf", iso3: "BFA" }, { nom: "Burundi", code: "bi", iso3: "BDI" },
        { nom: "Cameroon", code: "cm", iso3: "CMR" }, { nom: "Cape Verde", code: "cv", iso3: "CPV" },
        { nom: "Central African Republic", code: "cf", iso3: "CAF" }, { nom: "Chad", code: "td", iso3: "TCD" },
        { nom: "Comoros", code: "km", iso3: "COM" }, { nom: "Congo (Brazzaville)", code: "cg", iso3: "COG" },
        { nom: "Congo (DRC)", code: "cd", iso3: "COD" }, { nom: "Djibouti", code: "dj", iso3: "DJI" },
        { nom: "Egypt", code: "eg", iso3: "EGY" }, { nom: "Equatorial Guinea", code: "gq", iso3: "GNQ" },
        { nom: "Eritrea", code: "er", iso3: "ERI" }, { nom: "Eswatini", code: "sz", iso3: "SWZ" },
        { nom: "Ethiopia", code: "et", iso3: "ETH" }, { nom: "Gabon", code: "ga", iso3: "GAB" },
        { nom: "Gambia", code: "gm", iso3: "GMB" }, { nom: "Ghana", code: "gh", iso3: "GHA" },
        { nom: "Guinea", code: "gn", iso3: "GIN" }, { nom: "Guinea-Bissau", code: "gw", iso3: "GNB" },
        { nom: "Ivory Coast", code: "ci", iso3: "CIV" }, { nom: "Kenya", code: "ke", iso3: "KEN" },
        { nom: "Lesotho", code: "ls", iso3: "LSO" }, { nom: "Liberia", code: "lr", iso3: "LBR" },
        { nom: "Libya", code: "ly", iso3: "LBY" }, { nom: "Madagascar", code: "mg", iso3: "MDG" },
        { nom: "Malawi", code: "mw", iso3: "MWI" }, { nom: "Mali", code: "ml", iso3: "MLI" },
        { nom: "Mauritania", code: "mr", iso3: "MRT" }, { nom: "Mauritius", code: "mu", iso3: "MUS" },
        { nom: "Morocco", code: "ma", iso3: "MAR" }, { nom: "Mozambique", code: "mz", iso3: "MOZ" },
        { nom: "Namibia", code: "na", iso3: "NAM" }, { nom: "Niger", code: "ne", iso3: "NER" },
        { nom: "Nigeria", code: "ng", iso3: "NGA" }, { nom: "Rwanda", code: "rw", iso3: "RWA" },
        { nom: "Sao Tome and Principe", code: "st", iso3: "STP" }, { nom: "Senegal", code: "sn", iso3: "SEN" },
        { nom: "Seychelles", code: "sc", iso3: "SYC" }, { nom: "Sierra Leone", code: "sl", iso3: "SLE" },
        { nom: "Somalia", code: "so", iso3: "SOM" }, { nom: "South Africa", code: "za", iso3: "ZAF" },
        { nom: "South Sudan", code: "ss", iso3: "SSD" }, { nom: "Sudan", code: "sd", iso3: "SDN" },
        { nom: "Tanzania", code: "tz", iso3: "TZA" }, { nom: "Togo", code: "tg", iso3: "TGO" },
        { nom: "Tunisia", code: "tn", iso3: "TUN" }, { nom: "Uganda", code: "ug", iso3: "UGA" },
        { nom: "Zambia", code: "zm", iso3: "ZMB" }, { nom: "Zimbabwe", code: "zw", iso3: "ZWE" }
    ]
};

let paysActuel = "Algeria";
let iso3Actuel = "DZA";
const selectTrigger = document.getElementById('select-trigger');
const selectList = document.getElementById('select-list');
const selectedDisplay = document.getElementById('selected-display');
const selectStandard = document.getElementById('select-standard');
const customRailBox = document.getElementById('custom-rail-box');
const inputCustomRail = document.getElementById('input-custom-rail');

function basculerCustomRail() {
    customRailBox.style.display = (selectStandard.value === 'Custom') ? 'flex' : 'none';
}

function mettreAJourStandards(codeIso3) {
    selectStandard.innerHTML = "";
    const listeStandards = standardsParIso3[codeIso3] || [];

    listeStandards.forEach(std => {
        const opt = document.createElement('option');
        opt.value = std;
        opt.innerText = std;
        selectStandard.appendChild(opt);
    });

    // Ajoute toujours l'option "Custom" à la fin (ou en seul choix si 0 standard)
    const optCustom = document.createElement('option');
    optCustom.value = "Custom";
    optCustom.innerText = "Custom (specify in mm)...";
    selectStandard.appendChild(optCustom);

    basculerCustomRail();
}

mettreAJourStandards(iso3Actuel);

for (const [continent, paysListe] of Object.entries(donneesPays)) {
    const groupLabel = document.createElement('div');
    groupLabel.className = 'select-group-label';
    groupLabel.innerText = continent;
    selectList.appendChild(groupLabel);

    paysListe.forEach(pays => {
        const option = document.createElement('div');
        option.className = 'select-option';
        option.innerHTML = `<img src="https://flagcdn.com/w40/${pays.code}.png" class="flag-icon"><span>${pays.nom}</span>`;
        
        option.onclick = () => {
            paysActuel = pays.nom;
            iso3Actuel = pays.iso3;
            selectedDisplay.innerHTML = `<img src="https://flagcdn.com/w40/${pays.code}.png" class="flag-icon"><span>${pays.nom}</span>`;
            selectList.style.display = 'none';
            mettreAJourStandards(pays.iso3);
        };
        selectList.appendChild(option);
    });
}

selectTrigger.onclick = (e) => {
    e.stopPropagation();
    selectList.style.display = selectList.style.display === 'block' ? 'none' : 'block';
};
document.addEventListener('click', () => selectList.style.display = 'none');

// drag and drop + liste de stockage

const fileInput = document.getElementById('file-input');
const inputNom = document.getElementById('video-nom');
const info = document.getElementById('info');
const btnAnalyse = document.getElementById('btn_lancer_analyse');
const queueBox = document.getElementById('queue-box');
const queueList = document.getElementById('queue-list');
let fichierPret = null;

dropZone.onclick = () => fileInput.click();
fileInput.onchange = (e) => selectionnerVideo(e.target.files[0]);

dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add('dragover'); };
dropZone.ondragleave = () => dropZone.classList.remove('dragover');
dropZone.ondrop = (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    selectionnerVideo(e.dataTransfer.files[0]);
};

// Sélectionne directement la vidéo sur la page d'accueil et pré-remplit son nom
function selectionnerVideo(file) {
    if (!file) return;
    fichierPret = file;
    info.innerText = "";
    const nomSansExt = file.name.replace(/\.[^/.]+$/, "");
    inputNom.value = nomSansExt;
    dropZone.innerHTML = `<span class="nom-fichier-affiche">${file.name}</span>`;
}

// Met à jour le compteur du bouton "Start analysis" et la liste récapitulative
function actualiserAffichageFileAttente(videosNoms) {
    btnAnalyse.innerText = `Start analysis (${videosNoms.length})`;
    if (videosNoms.length > 0) {
        queueBox.style.display = 'block';
        queueList.innerHTML = videosNoms.map(nom => `<li>${nom}</li>`).join('');
    } else {
        queueBox.style.display = 'none';
        queueList.innerHTML = '';
    }
}

// bouton pour soumettre la vidéo (=ajouter au dictionnaire videos_enregistrees)
function envoyerVideo() {
    if (!fichierPret) {
        info.style.color = "#cc0000";
        info.innerText = "Please select a video first.";
        return;
    }

    const nomChoisiFinal = inputNom.value.trim() || fichierPret.name.replace(/\.[^/.]+$/, "");
    const modeDetection = document.querySelector('input[name="mode-detection"]:checked').value;
    const modeGabarit = document.querySelector('input[name="mode-gabarit"]:checked').value;
    const facteurLargeur = document.getElementById('input-facteur-largeur').value;
    const facteurHauteur = document.getElementById('input-facteur-hauteur').value;
    const frameDiviseur = document.getElementById('input-frame-diviseur').value.trim();
    const compressionPct = document.getElementById('input-compression').value;
    const confiancePct = document.getElementById('input-confiance').value;
    const resolutionVideo = document.getElementById('select-resolution').value;

    if (!frameDiviseur || parseInt(frameDiviseur) < 1) {
        info.style.color = "#cc0000";
        info.innerText = "Please enter a valid divisor for the kept frame rate (e.g., 5 for 1/5).";
        return;
    }
    const frameSampling = `1/${parseInt(frameDiviseur)}`;

    let standardRail = selectStandard.value;
    if (standardRail === 'Custom') {
        const largeurMm = inputCustomRail.value.trim();
        if (!largeurMm) {
            info.style.color = "#cc0000";
            info.innerText = "Please enter a custom track gauge in mm.";
            return;
        }
        standardRail = `${largeurMm} mm (Custom)`;
    }

    if (modeGabarit === 'Custom profile' && !fichierGabaritCsv) {
        info.style.color = "#cc0000";
        info.innerText = "Please upload a half-profile CSV file for the custom loading gauge.";
        return;
    }

    const formData = new FormData();
    formData.append('video', fichierPret);
    formData.append('nom', nomChoisiFinal);
    formData.append('pays', paysActuel);
    formData.append('standard_rail', standardRail);
    formData.append('resolution', resolutionVideo);
    formData.append('detection_mode', modeDetection);
    formData.append('detection_mots', JSON.stringify(motsPersonnalises));
    formData.append('gabarit_mode', modeGabarit);
    formData.append('gabarit_largeur', facteurLargeur);
    formData.append('gabarit_hauteur', facteurHauteur);
    formData.append('frame_sampling', frameSampling);
    formData.append('compression_pct', compressionPct);
    formData.append('confiance_pct', confiancePct);

    if (modeGabarit === 'Custom profile' && fichierGabaritCsv) {
        formData.append('gabarit_csv', fichierGabaritCsv);
    }

    info.style.color = "#0066cc";
    info.innerText = "Saving video and parameters...";

    fetch('/stocker', { method: 'POST', body: formData })
        .then(res => res.json())
        .then(data => {
            info.style.color = "#0066cc";
            info.innerText = data.statut;
            actualiserAffichageFileAttente(data.videos_en_attente);
            
            // Réinitialise la sélection de vidéo pour pouvoir en ajouter une autre
            fichierPret = null;
            fileInput.value = "";
            inputNom.value = "";
            dropZone.innerHTML = SVG_ICONE_FICHIER;
        });
}

// bouton pour lancer l'analyse sur toutes les vidéos de videos_enregistrees
function lancerAnalyse() {
    info.style.color = "#198754";
    info.innerText = "Starting analysis on queued videos...";

    fetch('/analyser', { method: 'POST' })
        .then(res => res.json())
        .then(data => {
            if (data.erreur) {
                info.style.color = "#cc0000";
                info.innerText = data.erreur;
            } else {
                info.style.color = "#198754";
                info.innerText = data.statut;
            }
        });
}