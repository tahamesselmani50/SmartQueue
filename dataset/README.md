# Inventaire des vidéos SmartQueue AI

Le premier tableau récapitule le lot de quatre vidéos utilisé au démarrage. Le script ci-dessous contrôle ce lot précis depuis la racine du projet. Il signale les fichiers absents.

```powershell
.\.venv\Scripts\python.exe .\evaluation\verify_dataset.py
```

| Fichier | Usage | Scène selon le cahier des charges | Images décodées | Résolution | FPS | Durée indicative |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `development/queue-management-demo.mp4` | Développement | Aéroport | 815 | 1280 × 674 | 25,00 | 32,60 s |
| `generalization/Retail.mp4` | Généralisation | Caisses de supermarché | 166 | 1280 × 720 | 15,00 | 11,07 s |
| `generalization/Transportation.mp4` | Généralisation | Station de métro | 767 | 1920 × 1080 | 29,97 | 25,59 s |
| `negative/Manufacturing.mp4` | Scénario négatif | Personnes hors file | 292 | 1920 × 1080 | 25,00 | 11,68 s |

Les durées indicatives correspondent au nombre d'images divisé par la cadence annoncée par OpenCV.

## Vidéos utilisées pour les essais de comptage

| Fichier local | Usage | Images | Résolution | Durée indicative |
| --- | --- | ---: | ---: | ---: |
| `development/queue-management-demo.mp4` | Vidéo de référence de l’aéroport | 815 | 1280 × 674 | 32,6 s |
| `generalization/file-cafeteria-seq26.mp4` | Comparaison de comptage sur une scène distincte | 734 | 720 × 480 | 29,36 s |
| `generalization/file-cafeteria-inedite.mp4` | Validation sur une vidéo filmée par le binôme | 1 860 | 1024 × 576 | 62 s |

La première cafétéria a été assemblée à partir d’images à une cadence de 25 images/s. Cette cadence sert à la lecture et aux essais de comptage. Le temps d’attente réel n’a pas été validé sur cette séquence. La vidéo inédite est une prise continue filmée dans une cafétéria, avec la porte, le couloir d’attente et le comptoir visibles.

Les médias et les images extraites sont conservés localement. Après clonage, place une copie autorisée de chaque vidéo que tu souhaites utiliser au chemin indiqué pour retrouver sa configuration de zones. Tu peux aussi importer une autre vidéo et tracer ses zones dans Streamlit.

## Provenance et conditions de collecte

- **Aéroport** — [vidéo de démonstration publiée par Ultralytics](https://github.com/ultralytics/notebooks/releases/expanded_assets/v0.0.0). Le SHA-256 du fichier local correspond à celui publié avec la ressource.
- **Retail, Transportation et Manufacturing** — [vidéos du projet d'Obinna Iheanachor](https://github.com/ObinnaIheanachor/Smart-Queue-Monitoring-System/tree/master/original_videos). Les descriptions du [document des scénarios](https://github.com/ObinnaIheanachor/Smart-Queue-Monitoring-System/blob/master/Scenarios.md) donnent un contexte pédagogique. La date, le lieu précis et les conditions de tournage des clips restent à confirmer.
- **Droits** — le projet d'Obinna Iheanachor affiche une [licence MIT](https://github.com/ObinnaIheanachor/Smart-Queue-Monitoring-System#license). La provenance originale et les droits propres à chaque clip restent à vérifier avant une diffusion publique. Les fichiers vidéo sont conservés localement et exclus du dépôt Git.
- **Essai sur scène inédite** — les comptages manuels et le résultat chiffré sont dans [`evaluation/video-inedite/`](../evaluation/video-inedite/). Le filtre de la zone des tables et le raccord de piste sont propres à cette scène.
