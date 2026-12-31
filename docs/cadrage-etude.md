# SmartQueue AI

## Étape 1 — Cadrage du projet

### Problématique

Comment exploiter une vidéo pour compter les personnes dans une file et mesurer leur attente, en distinguant les événements confirmés des observations incomplètes, avec une exécution sur CPU ?

### Périmètre et priorités

- **Parcours essentiel** — importer un fichier MP4 ou AVI, afficher la progression, détecter les personnes, suivre leurs trajectoires et exporter une vidéo annotée. L’analyse utilise exclusivement des fichiers vidéo.
- **Fonctionnalités métier** — configurer graphiquement les zones d’entrée, d’attente, de service et de sortie, les enregistrer en JSON, puis afficher et exporter les indicateurs dans Streamlit et en CSV. Les indicateurs couvrent l’effectif actuel, les entrées, les sorties, les clients servis, les abandons confirmés, l’attente individuelle, moyenne et maximale, la durée moyenne de service, le débit et le taux d’abandon.
- **Fonctionnalités avancées** — estimer l’attente d’un nouveau client à partir de la longueur de la file, du débit mesuré et des guichets actifs. Signaler les données insuffisantes, détecter trois niveaux de congestion, recommander un guichet supplémentaire après un dépassement durable des seuils et afficher une carte de chaleur ainsi que des graphiques historiques.

Le point inférieur central de la boîte de détection sert de repère pour les zones. Une machine à états interprète les trajectoires avec les états `OUTSIDE`, `WAITING`, `IN_SERVICE`, `COMPLETED`, `ABANDONED` et `UNKNOWN`. Une sortie avant le service compte comme un abandon seulement si la trajectoire le confirme. Une piste perdue peut rester incertaine.

Les durées sont calculées sur la chronologie vidéo. Si le début de l’attente précède la première image ou si sa fin survient après la dernière image, la durée totale est incomplète et exclue des agrégats de durées complètes.

### Vidéos et protocole

| Vidéo | Usage |
| --- | --- |
| `queue-management-demo.mp4` | Développer et régler le système sur la scène de l’aéroport. |
| `Retail.mp4` | Tester la généralisation dans un supermarché. |
| `Transportation.mp4` | Tester la généralisation dans une station de métro. |
| `Manufacturing.mp4` | Vérifier le comportement face à des personnes visibles hors file. |
| Vidéo inédite filmée par le binôme | Évaluer le système après le gel des règles et des paramètres. |

Les polygones sont adaptés à la géométrie de chaque scène. Les sources, les caractéristiques, les conditions de collecte connues et les droits de réutilisation seront documentés lors de la préparation des données.

### Répartition proposée et premier jalon

- **Membre A** — lecture vidéo, détection, suivi, export annoté et comparaison des trackers.
- **Membre B** — zones, machine à états, indicateurs et interface Streamlit.
- **En commun** — intégration, annotations, vidéo inédite, rapport et soutenance.

Le premier jalon consiste à analyser la vidéo de l’aéroport sur CPU, puis à retrouver dans l’export un événement observable dans la vidéo annotée. L’échéance du projet est le 1er janvier 2027.

## Étape 2 — Étude comparative

| Méthode | Principe | Choix pour le projet |
| --- | --- | --- |
| Soustraction de fond | Extrait le premier plan en comparant l’image à un modèle du fond. | Référence bibliographique. Une personne immobile peut être intégrée au fond. |
| Faster R-CNN | Propose des régions, puis les classe et affine leurs boîtes. | Alternative à deux étapes étudiée dans la bibliographie. |
| YOLO11n | Détecte les objets en une étape. On exploite la classe personne du modèle préentraîné. | Détecteur de départ sur CPU. La précision et la vitesse seront mesurées sur les scènes du projet. |
| ByteTrack | Associe d’abord les boîtes de forte confiance, puis certaines boîtes de faible confiance aux pistes existantes. | Tracker du prototype. Les boîtes restantes peuvent aider à maintenir une piste en cas d’occultation partielle. |
| BoT-SORT | Peut combiner informations de mouvement, compensation des déplacements de la caméra et indices d’apparence selon la configuration. | Tracker comparé expérimentalement. Les réglages, dont la réidentification, seront consignés. |

YOLO11n repère les personnes sur chaque image. Le tracker relie les détections au fil des images et leur attribue des identifiants temporaires. La logique métier interprète leurs passages dans les zones. Par exemple, une entrée en attente à la 4e seconde et un début de service à la 14e seconde donnent 10 secondes d’attente observée.

### Évaluation prévue

Comparer ByteTrack et BoT-SORT sur le même CPU avec les mêmes images, poids YOLO11n, taille d’entrée, classe et seuils de détection. Garder les mêmes zones et règles métier. Chronométrer les essais sur un périmètre identique et documenter les réglages propres à chaque tracker.

| Évaluation | Annotations ou mesures nécessaires |
| --- | --- |
| Précision, rappel, F1-score et mAP@50 | Boîtes de référence sur les images évaluées. |
| IDF1 et changements d’identifiant | Boîtes et identités cohérentes sur des séquences annotées. |
| MAE de comptage | Nombre réel de personnes en attente aux instants de référence. |
| MAE du temps d’attente | Début de l’attente et début du service observables pour les mêmes parcours. |
| FPS et temps de traitement | Chronométrage sur CPU et nombre d’images traitées. |

Les clips courts peuvent contenir peu de parcours complets. Le rapport indiquera combien de cas ont servi à chaque mesure et signalera les métriques impossibles à calculer faute d’annotations ou d’événements observables.

### Références

- [OpenCV — Soustraction de fond](https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html)
- [Ren et al. — Faster R-CNN](https://arxiv.org/abs/1506.01497)
- [Ultralytics — YOLO11](https://docs.ultralytics.com/models/yolo11)
- [Zhang et al. — ByteTrack](https://arxiv.org/abs/2110.06864)
- [Aharon et al. — BoT-SORT](https://arxiv.org/abs/2206.14651)
- [Ultralytics — Configuration des trackers](https://docs.ultralytics.com/modes/track)
