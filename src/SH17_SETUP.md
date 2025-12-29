# Configuration du modèle SH17

Ce guide explique comment configurer et utiliser le modèle SH17 pour la détection des EPI (Équipements de Protection Individuelle).

## 🎯 Objectif

Le modèle SH17 peut détecter:
- Les personnes
- 5 types d'EPI: helmet, safety-vest, gloves, shoes, glasses
- Les EPI manquants pour chaque personne

## 📥 Étape 1: Télécharger un modèle pré-entraîné (Recommandé)

La méthode la plus rapide est de télécharger un modèle déjà entraîné:

```bash
# Depuis le répertoire racine du projet
python src/download_sh17_model.py yolo9e
```

### Modèles disponibles:

| Modèle | Taille | Précision (mAP50) | Recommandation |
|--------|--------|-------------------|----------------|
| **yolo9e** | 58 MB | **81.0%** | ⭐ **MEILLEURE PRÉCISION** |
| yolo8s | 11 MB | 81.5% | Bon compromis |
| yolo8m | 26 MB | 77.1% | Plus précis que yolo8n |
| **yolo8n** | 3 MB | 67.5% | ⭐ **RAPIDE ET LÉGER** |
| yolo10n | 2 MB | 66.8% | Dernière version, rapide |

Le modèle sera téléchargé dans `src/models/sh17.pt`

## 🔄 Étape 2: Utiliser le modèle

Une fois téléchargé, le modèle sera automatiquement détecté:

```python
from detect import init_models, detect

# Initialiser les modèles (cherche automatiquement sh17.pt)
init_models()

# Utiliser la détection
import cv2
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    frame = detect(frame)  # Détecte les EPI et les personnes
    cv2.imshow('Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

## 📊 Classes détectées par SH17

Le modèle SH17 détecte 17 classes au total, mais nous utilisons seulement:

1. **person** - Personnes
2. **helmet** - Casques
3. **safety-vest** - Gilets de sécurité
4. **gloves** - Gants
5. **shoes** - Chaussures
6. **glasses** - Lunettes

## 🎓 Entraînement personnalisé (Optionnel)

Si vous voulez entraîner votre propre modèle avec le dataset SH17:

1. **Préparer les données:**
   - Le dataset SH17 doit être dans un dossier accessible
   - Structure YOLO requise: images/ et labels/

2. **Configurer sh17.yaml:**
   ```yaml
   path: /chemin/vers/SH17dataset/data
   train: images/train
   val: images/val
   ```

3. **Entraîner:**
   ```python
   from ultralytics import YOLO
   
   # Charger un modèle de base
   model = YOLO("yolov8n.pt")
   
   # Entraîner
   model.train(
       data="path/to/sh17.yaml",
       epochs=50,
       imgsz=640,
       batch=16
   )
   
   # Sauvegarder
   model.save("src/models/sh17.pt")
   ```

## 🐛 Dépannage

### Erreur: "Aucun modèle trouvé"

Solution:
```bash
python src/download_sh17_model.py yolo9e
```

### Le modèle ne détecte pas les personnes

Vérifiez que vous utilisez bien un modèle SH17 (pas best.pt):
- Le modèle SH17 doit détecter la classe "person"
- Vérifiez avec: `print(yolo_model.names)` - doit contenir "person"

### Détection faible

- Essayez un modèle plus gros (yolo9e au lieu de yolo8n)
- Ajustez `PPE_CONFIDENCE_THRESHOLD` dans detect.py (actuellement 0.5)

## 📚 Ressources

- **Dataset SH17:** https://github.com/ahmadmughees/SH17dataset
- **Modèles pré-entraînés:** https://github.com/ahmadmughees/SH17dataset/releases
- **Documentation Ultralytics:** https://docs.ultralytics.com



