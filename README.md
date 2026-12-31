# SmartQueue AI

SmartQueue AI analyse des files d’attente à partir d’enregistrements MP4 ou AVI. Le prototype fonctionne sur CPU et présente ses résultats dans Streamlit.

YOLO11n détecte les personnes. ByteTrack relie les détections entre les images. Le point inférieur central de chaque boîte indique la position utilisée pour le comptage dans le polygone d’attente. Les transitions entre zones alimentent le journal des événements et les temps d’attente. BoT-SORT est disponible en ligne de commande pour les comparaisons.

## Installation sur Windows

Environnement vérifié sur Windows avec Python 3.14.3 et PyTorch CPU. Les commandes suivantes s’exécutent dans PowerShell.

```powershell
git clone https://github.com/tahamesselmani50/SmartQueue.git
cd SmartQueue
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvre [SmartQueue AI en local](http://127.0.0.1:8501/). Le modèle YOLO11n utilise le fichier `yolo11n.pt` à la racine du projet. Prévois une connexion au premier chargement du modèle si les poids sont absents.

## Analyser une vidéo

1. Dans **Importer et analyser**, ajoute un MP4 ou un AVI ou sélectionne une vidéo déjà présente dans `dataset/`.
2. Dans **Configurer les zones**, sélectionne une image de référence et dessine les polygones au niveau du sol. La zone **Attente** suffit pour compter les personnes. Les zones **Entrée**, **Service** et **Sortie** permettent d’interpréter les trajectoires. Marque une zone comme provisoire lorsque le passage correspondant est incertain. La proposition automatique de la zone d’attente peut servir de point de départ.
3. Enregistre la configuration, puis clique sur **Analyser la vidéo**. Consulte le tableau de bord, la vidéo annotée, la carte de chaleur, les temps par piste et les exports dans **Statistiques**.

L’attente totale est renseignée lorsque l’arrivée dans la file et le début du service sont reliés au même parcours. Une durée partielle peut être affichée lorsque la vidéo commence pendant l’attente ou que le suivi est interrompu. Un abandon est confirmé quand une piste passe de l’attente à une sortie configurée avant le service.

### Analyse en ligne de commande

Exemple avec la vidéo d’aéroport incluse dans le dépôt. Consulte l’[inventaire des données](dataset/README.md) pour les autres vidéos.

```powershell
.\.venv\Scripts\python.exe -m src.video_processor `
    --source 'dataset/development/queue-management-demo.mp4' `
    --output 'outputs/videos/aeroport.mp4' `
    --tracker bytetrack `
    --zones 'config/aeroport-zones.json' `
    --alerts-config 'config/alertes.json' `
    --analytics-dir 'outputs/statistics/aeroport' `
    --events-csv 'outputs/statistics/aeroport/evenements.csv'
```

Pour comparer les trackers, relance l’analyse avec `--tracker botsort` et des chemins de sortie distincts. Conserve la même vidéo et la même configuration de zones. Pour préparer ou vérifier des annotations manuelles, utilise `python -m evaluation.evaluer_comptage --help` avec le Python de l’environnement virtuel.

## Résultats et limites

| Scène évaluée | ByteTrack | BoT-SORT | Images annotées exploitables |
| --- | ---: | ---: | ---: |
| Aéroport | 15,68 images/s · MAE 0,50 | 21,28 images/s · MAE 0,00 | 2 |
| Cafétéria de référence | 26,46 images/s · MAE 0,50 | 14,74 images/s · MAE 0,50 | 4 |

Ces mesures proviennent d’un [essai comparatif sur CPU](evaluation/comparaison_trackers.csv) réalisé avant les derniers ajustements. La MAE exprime l’erreur absolue moyenne en personnes par image. La vitesse inclut le traitement et la génération des sorties. Les deux petits échantillons limitent la portée de la comparaison.

- **Vidéo inédite du binôme** — 1 860 images. Après calibration de la zone des tables, les [cinq images de contrôle exploitables](evaluation/video-inedite/resultat-comptage-apres-filtre.txt) correspondent au comptage manuel. Un abandon a été observé à 39,65 s. Le client en veste grise a attendu 35,8 s, de son entrée dans la file à 17,97 s jusqu’au début du service à 53,82 s, après vérification visuelle du raccord entre deux pistes.
- **Aéroport** — le [relevé revu sur la vidéo](evaluation/aeroport/comptage-revu.csv) porte sur le clip de référence de 32,6 s. Il affiche une fourchette lorsque le franchissement de la zone est masqué. Streamlit propose le mode **Revu sur la vidéo** quand le fichier source, le contour d’attente et l’export local `outputs/videos/aeroport-comptage-revu.mp4` sont disponibles. Le mode **Automatique** présente les résultats du tracker.
- **Prédiction** — le module `src.prediction` est utilisable en ligne de commande. Il exige des services terminés observables et des informations sur les guichets. La congestion et les recommandations de l’interface reposent sur les seuils configurés dans `config/alertes.json`.

## Structure

| Chemin | Rôle |
| --- | --- |
| `app.py` et `.streamlit/` | Tableau de bord, configuration graphique et présentation |
| `src/` | Traitement vidéo, détection, suivi, zones, événements et statistiques |
| `config/` | Seuils d’alerte et configurations de zones |
| `evaluation/` | Scripts de validation, annotations de comptage et résultats chiffrés |
| [`dataset/README.md`](dataset/README.md) | Inventaire et provenance des vidéos |
| [`docs/cadrage-etude.md`](docs/cadrage-etude.md) | Cadrage initial, comparaison des méthodes et références |

Les vidéos de l’aéroport et de la cafétéria filmée par le binôme sont incluses dans `dataset/` et apparaissent dans Streamlit après clonage. Les originaux audio, les autres vidéos, les images extraites, les poids du modèle, l’environnement virtuel et les sorties générées sont conservés en local.
