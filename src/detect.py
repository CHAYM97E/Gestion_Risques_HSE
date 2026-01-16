import cv2
import numpy as np
import torch
import os
from facenet_pytorch import InceptionResnetV1, MTCNN
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
from face_db import load_face_database
from log import add_log, read_logs

# === Variables globales, vides au début ===
yolo_model = None
face_model = None
mtcnn = None
face_db = None
# Liste officielle des équipements de sécurité (PPE) - Classes SH17
# SH17 dataset classes: helmet, safety-vest, gloves, shoes, glasses
PPE_LABELS = ["helmet", "safety-vest", "gloves", "shoes", "glasses"]

# NEW: Confidence threshold for PPE detections (adjust as needed, e.g., 0.3 for more sensitivity)
PPE_CONFIDENCE_THRESHOLD = 0.5

# Face recognition distance threshold (adjust based on your needs, typically 0.6-1.2)
# Lower = more strict, Higher = more lenient
FACE_RECOGNITION_THRESHOLD = 1.0

# === Fonction d'initialisation ===
def init_models(model_path=None):
    """
    Initialise les modèles YOLO (SH17) et de reconnaissance faciale.
    
    Args:
        model_path: Chemin vers le modèle YOLO SH17 (.pt file)
                   Si None, cherche automatiquement sh17.pt ou best.pt dans models/
                   
    Pour obtenir un modèle SH17 pré-entraîné:
    1. Exécuter: python src/download_sh17_model.py yolo9e
    2. Ou télécharger manuellement depuis: https://github.com/ahmadmughees/SH17dataset/releases
    3. Recommandé: yolo9e (meilleure précision ~81.0% mAP50) ou yolo8n (rapide)
    
    Exemple: init_models("models/sh17.pt")
    """
    global yolo_model, face_model, mtcnn, face_db
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "models")
    
    # Auto-detect model file if not provided
    if model_path is None:
        sh17_path = os.path.join(models_dir, "sh17.pt")
        best_path = os.path.join(models_dir, "best.pt")
        
        if os.path.exists(sh17_path):
            model_path = sh17_path
            print(f"✅ Chargement du modèle SH17: {model_path}")
        elif os.path.exists(best_path):
            model_path = best_path
            print(f"⚠️  Modèle SH17 non trouvé. Utilisation de best.pt: {model_path}")
            print("   ⚠️  ATTENTION: best.pt n'est probablement pas un modèle SH17!")
            print("   Pour une meilleure détection, téléchargez un modèle SH17:")
            print("   → python src/download_sh17_model.py yolo9e")
        else:
            print(f"\n❌ Aucun modèle trouvé dans {models_dir}")
            print("\n📥 Pour télécharger un modèle SH17 pré-entraîné:")
            print("   1. Exécutez: python src/download_sh17_model.py yolo9e")
            print("   2. Ou téléchargez manuellement depuis:")
            print("      https://github.com/ahmadmughees/SH17dataset/releases")
            print("\n   Modèles recommandés:")
            print("   - yolo9e: Meilleure précision (~81.0% mAP50)")
            print("   - yolo8n: Rapide et léger (~67.5% mAP50)")
            raise FileNotFoundError(
                f"Aucun modèle trouvé dans {models_dir}.\n"
                "Exécutez: python src/download_sh17_model.py yolo9e"
            )
    else:
        # If relative path provided, make it relative to script directory
        if not os.path.isabs(model_path):
            model_path = os.path.join(models_dir, os.path.basename(model_path))
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle non trouvé: {model_path}")
    
    # Load SH17 trained YOLO model
    yolo_model = YOLO(model_path)
    
    face_model = InceptionResnetV1(pretrained='vggface2').eval()
    mtcnn = MTCNN(keep_all=True)
    face_db = load_face_database(
        face_model,
        mtcnn,
        known_faces_path=r"C:\Users\ADMIN\OneDrive - Université Mohammed VI Polytechnique\Desktop\Projet_Info\Detection_real_time\data\known_faces"

    )

# NEW: Optional function to fine-tune the YOLO model on PPE data (if detections are still poor)
# This addresses potential undertraining on PPE classes. Requires a dataset of images with PPE annotations.
def fine_tune_yolo(data_yaml_path, epochs=10):
    global yolo_model
    if yolo_model is None:
        raise ValueError("Load the model first with init_models().")
    
    # Assuming data_yaml_path points to a YAML file with train/val paths and class names (e.g., PPE_LABELS)
    # Example YAML structure:
    # train: /path/to/train/images
    # val: /path/to/val/images
    # nc: 5  # Number of classes
    # names: ['helmet', 'vest', 'gloves', 'boots', 'goggles']
    yolo_model.train(data=data_yaml_path, epochs=epochs, imgsz=640)
    yolo_model.save("models/best_fine_tuned.pt")  # Save the updated model
    print("Fine-tuning complete. Reload the model if needed.")

def calculate_iou(box1, box2):
    """Calcule l'IoU (Intersection over Union) entre deux bounding boxes"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculer l'intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def is_ppe_near_person(ppe_box, person_box, threshold=0.1):
    """
    Vérifie si un EPI est proche d'une personne.
    Utilise l'IoU ou la distance entre les centres.
    """
    # Calculer les centres
    ppe_center_x = (ppe_box[0] + ppe_box[2]) / 2
    ppe_center_y = (ppe_box[1] + ppe_box[3]) / 2
    person_center_x = (person_box[0] + person_box[2]) / 2
    person_center_y = (person_box[1] + person_box[3]) / 2
    
    # Calculer la distance entre les centres
    dist_x = abs(ppe_center_x - person_center_x)
    dist_y = abs(ppe_center_y - person_center_y)
    
    # Si l'EPI est à l'intérieur de la bounding box de la personne, c'est proche
    if (ppe_box[0] >= person_box[0] and ppe_box[2] <= person_box[2] and
        ppe_box[1] >= person_box[1] and ppe_box[3] <= person_box[3]):
        return True
    
    # Si l'EPI chevauche avec la personne (IoU > threshold)
    iou = calculate_iou(ppe_box, person_box)
    if iou > threshold:
        return True
    
    # Si l'EPI est proche de la personne (distance raisonnable)
    person_width = person_box[2] - person_box[0]
    person_height = person_box[3] - person_box[1]
    max_dist = max(person_width, person_height) * 0.5  # 50% de la taille de la personne
    
    if dist_x < max_dist and dist_y < max_dist * 1.5:  # Plus de tolérance verticale
        return True
    
    return False

def detect(frame):
    global yolo_model, face_model, mtcnn, face_db
    if yolo_model is None:
        raise ValueError("Les modèles ne sont pas chargés. Appelle init_models() d'abord.")
    if face_model is None or mtcnn is None:
        raise ValueError("Les modèles de reconnaissance faciale ne sont pas chargés. Appelle init_models() d'abord.")

    results = yolo_model(frame)[0]

    # Séparer les personnes et les EPI
    persons = []
    ppe_detections = []

    for det in results.boxes.data:
        x1, y1, x2, y2, score, class_id = det[:6]
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        label = yolo_model.names[int(class_id)].lower()
        confidence = float(score)

        if confidence < PPE_CONFIDENCE_THRESHOLD:
            continue

        # Détecter les personnes
        if label == "person":
            persons.append({
                'box': (x1, y1, x2, y2),
                'confidence': confidence
            })
            # Dessiner la bounding box de la personne en jaune
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        
        # Détecter les EPI
        elif label in PPE_LABELS:
            ppe_detections.append({
                'box': (x1, y1, x2, y2),
                'label': label,
                'confidence': confidence
            })
            # Dessiner la bounding box de l'EPI en vert
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f'{label} {confidence:.2f}',
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
            # Logger l'EPI détecté
            add_log(equipement=label)

    # Face detection part - Utiliser aussi comme détection de personnes si YOLO ne détecte pas "person"
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_boxes, face_probs = mtcnn.detect(frame_rgb)

    # Si aucune personne n'est détectée par YOLO mais qu'on détecte des visages, utiliser les visages comme personnes
    if not persons and face_boxes is not None and len(face_boxes) > 0:
        for face_box in face_boxes:
            fx1, fy1, fx2, fy2 = map(int, face_box)
            # Étendre la bounding box du visage pour approximer une personne (visage = haut du corps)
            person_height = (fy2 - fy1) * 4  # Approximer la hauteur d'une personne
            px1 = max(0, fx1 - (fx2 - fx1))
            py1 = max(0, fy1)
            px2 = min(frame.shape[1], fx2 + (fx2 - fx1))
            py2 = min(frame.shape[0], fy1 + int(person_height))
            persons.append({
                'box': (px1, py1, px2, py2),
                'confidence': 1.0,
                'from_face': True
            })
            # Dessiner la zone estimée de la personne en cyan
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 0), 2)
    
    # Pour chaque personne détectée (YOLO ou visage), vérifier les EPI manquants
    for person_idx, person in enumerate(persons):
        person_box = person['box']
        detected_ppe = set()
        
        # Trouver les EPI proches de cette personne
        for ppe in ppe_detections:
            if is_ppe_near_person(ppe['box'], person_box):
                detected_ppe.add(ppe['label'])
        
        # Vérifier les EPI manquants
        missing_ppe = set(PPE_LABELS) - detected_ppe
        
        x1, y1, x2, y2 = person_box
        y_offset = y2 + 30  # Position du texte en dessous de la personne
        
        # Logger les EPI manquants (une seule fois par personne détectée)
        if missing_ppe:
            # Créer un message avec tous les EPI manquants
            missing_list = ", ".join(sorted(missing_ppe))
            add_log(equipement=f"MISSING:{missing_list}")
            
            # Dessiner un fond rouge semi-transparent pour le texte (plus visible)
            text_y = y_offset
            if len(missing_ppe) == len(PPE_LABELS):
                # Aucun EPI détecté - ALERTE MAJEURE
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, text_y - 30), (x2, text_y + 50), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
                
                cv2.putText(
                    frame,
                    'ALERTE: AUCUN EPI DETECTE!',
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,  # Plus gros
                    (255, 255, 255),  # Blanc pour contraste
                    3  # Plus épais
                )
            else:
                # Certains EPI manquent
                missing_items = sorted(list(missing_ppe))
                text_height = 30 + (len(missing_items) * 25)
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, text_y - 25), (x2, text_y + text_height), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
                
                cv2.putText(
                    frame,
                    f'EPI MANQUANTS: {len(missing_ppe)}',
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),  # Blanc
                    2
                )
                # Afficher la liste des EPI manquants
                for i, missing_item in enumerate(missing_items):
                    cv2.putText(
                        frame,
                        f'  - {missing_item.upper()}',
                        (x1, text_y + 30 + (i * 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),  # Blanc
                        2
                    )
        
        # Si tous les EPI sont présents, afficher un message de confirmation
        elif detected_ppe and len(detected_ppe) >= len(PPE_LABELS):
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y_offset - 20), (x2, y_offset + 30), (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(
                frame,
                'TOUS LES EPI OK',
                (x1, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),  # Noir pour contraste sur fond vert
                2
            )
    
    # Si aucune personne n'est détectée du tout, afficher un message général
    if not persons:
        # Vérifier si des EPI sont détectés sans personne
        if ppe_detections:
            for ppe in ppe_detections:
                add_log(equipement=ppe['label'])
        # Afficher un message dans le coin pour indiquer qu'aucune personne n'est détectée
        cv2.putText(
            frame,
            'Aucune personne detectee',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),  # Orange
            2
        )

    # Reconnaissance faciale (identifier les personnes connues)
    # Utiliser les mêmes face_boxes détectées ci-dessus
    if face_boxes is not None and len(face_boxes) > 0:
        for i, box in enumerate(face_boxes):
            x1, y1, x2, y2 = map(int, box)
            
            # Skip if probability is too low (if face_probs is available)
            if face_probs is not None and i < len(face_probs) and face_probs[i] < 0.9:
                continue
            
            # Ensure coordinates are valid
            if x2 <= x1 or y2 <= y1:
                continue
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Extract face region from RGB frame (already converted)
            face_crop = frame_rgb[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            face_image = Image.fromarray(face_crop)

            transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            face_tensor = transform(face_image).unsqueeze(0)
            
            # Get face embedding
            with torch.no_grad():
                face_embedding = face_model(face_tensor)

            identity = "Inconnu"
            min_distance = float("inf")

            # Compare with known faces
            if face_db:
                face_emb_np = face_embedding.detach().cpu().numpy().flatten()
                for name, embedding in face_db.items():
                    # Handle both tensor and numpy cases
                    if isinstance(embedding, torch.Tensor):
                        emb_np = embedding.detach().cpu().numpy().flatten()
                    else:
                        emb_np = embedding.flatten() if hasattr(embedding, 'flatten') else embedding
                    
                    dist = np.linalg.norm(face_emb_np - emb_np)
                    if dist < min_distance:
                        min_distance = dist
                        identity = name

            # Only use identity if distance is below threshold
            if min_distance >= FACE_RECOGNITION_THRESHOLD:
                identity = "Inconnu"

            # Draw identity label (adjust position to avoid overlap with face box)
            label_y = max(y1 - 10, 20)
            cv2.putText(frame, identity, (x1, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Log only known persons
            if identity != "Inconnu":
                add_log(personne=identity)

    return frame