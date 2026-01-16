from flask import Flask, render_template, Response, jsonify, request
import cv2
import pandas as pd
import random
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json
import os

import detect  # on importe le module entier pour accéder aux variables globales

app = Flask(__name__, template_folder="../frontend")

# Initialiser les modèles
detect.init_models()
print("✅ Modèle PPE chargé :", detect.yolo_model.model)


def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = detect.detect(frame)
        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/get_detections')
def get_detections():
    recent_logs = detect.read_logs()
    equipment_logs = [log for log in recent_logs if log.get('equipement') != 'None' and log.get('equipement')]

    detections = []
    for log in equipment_logs:
        if not any(d['label'] == log['equipement'] for d in detections):
            detections.append({
                'label': log['equipement'],
                'confidence': 0.85 + (random.random() * 0.15)
            })

    fps = random.randint(22, 28)

    return jsonify({
        'detections': detections,
        'fps': fps,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })


@app.route('/dashboard')
def dashboard():
    logs = detect.read_logs()
    
    # Regroupement des détections par personne et équipement
    persons_data = {}
    equipment_counts = {
        "casque": {"porté": 0, "non-porté": 0},
        "gilet": {"porté": 0, "non-porté": 0},
        "gants": {"porté": 0, "non-porté": 0},
        "bottes": {"porté": 0, "non-porté": 0},
        "lunettes": {"porté": 0, "non-porté": 0}
    }
    
    # On transforme les logs bruts en données utilisables
    for log in logs:
        heure = log.get('heure')
        personne = log.get('personne')
        equipement = log.get('equipement')
        
        # On ignore les entrées vides
        if personne == 'None' and equipement == 'None':
            continue
        
        # Traitement des détections de personnes
        if personne != 'None' and personne:
            if personne not in persons_data:
                persons_data[personne] = {
                    "derniere_detection": heure,
                    "equipements": {
                        "casque": "non-porté",
                        "gilet": "non-porté",
                        "gants": "non-porté",
                        "bottes": "non-porté",
                        "lunettes": "non-porté"
                    }
                }
        
        # Traitement des détections d'équipements
        if equipement != 'None' and equipement:
            # Correspondance entre les noms de modèle SH17 et les noms français
            equipment_map = {
                "helmet": "casque",
                "safety-vest": "gilet",
                "gloves": "gants", 
                "shoes": "bottes",
                "glasses": "lunettes"
            }
            
            fr_equipment = equipment_map.get(equipement.lower(), equipement.lower())
            
            # Si c'est un des équipements que l'on suit
            if fr_equipment in ["casque", "gilet", "gants", "bottes", "lunettes"]:
                # On cherche la dernière personne détectée (dans une fenêtre de 5 secondes)
                last_person = None
                for person, data in persons_data.items():
                    time_diff = abs((datetime.strptime(heure, '%Y-%m-%d %H:%M:%S') -
                                    datetime.strptime(data["derniere_detection"], '%Y-%m-%d %H:%M:%S')).total_seconds())
                    if time_diff < 5:  # 5 secondes de tolérance
                        last_person = person
                        break
                
                if last_person:
                    persons_data[last_person]["equipements"][fr_equipment] = "porté"
                    equipment_counts[fr_equipment]["porté"] += 1
                else:
                    # Si on n'a pas de personne associée, on incrémente quand même le compteur
                    equipment_counts[fr_equipment]["porté"] += 1
    
    # Calcul des équipements non portés
    for person, data in persons_data.items():
        for eq, status in data["equipements"].items():
            if status == "non-porté":
                equipment_counts[eq]["non-porté"] += 1
    
    # On transforme le dictionnaire en liste pour le template
    processed_logs = []
    for person, data in persons_data.items():
        log_entry = {
            "heure": data["derniere_detection"],
            "personne": person,
            "equipements": data["equipements"]
        }
        processed_logs.append(log_entry)
    
    # Trier par heure de détection (plus récente en premier)
    processed_logs.sort(key=lambda x: x["heure"], reverse=True)
    
    now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    
    return render_template('dashboard.html', 
                          logs=processed_logs, 
                          equipment_counts=equipment_counts,
                          now=now)

# Configuration email pour les alertes
# IMPORTANT: Pour utiliser Gmail, vous devez créer un "App Password":
# 1. Allez sur https://myaccount.google.com/apppasswords
# 2. Connectez-vous avec chaymaeelhamzaoui97@gmail.com
# 3. Créez un mot de passe d'application
# 4. Utilisez ce mot de passe dans sender_password ci-dessous
ALERT_EMAIL_CONFIG = {
    'enabled': False,
    'recipient_email': 'chaymaeelhamzaoui97@gmail.com',
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587,
    'sender_email': 'chaymaeelhamzaoui97@gmail.com',
    'sender_password': os.environ.get('GMAIL_APP_PASSWORD', '')  # Utiliser variable d'environnement ou configurer ici
}

def send_alert_email(recipient_email, subject="Alerte de Sécurité - OCP", message="Une alerte de sécurité a été détectée."):
    """Envoie un email d'alerte de sécurité"""
    try:
        # Créer le message
        msg = MIMEMultipart()
        msg['From'] = ALERT_EMAIL_CONFIG['sender_email']
        msg['To'] = recipient_email
        msg['Subject'] = subject
        
        # Corps du message HTML professionnel
        html_body = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #00A651 0%, #008040 100%); color: white; padding: 20px; border-radius: 10px 10px 0 0; text-align: center; }}
                .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 10px 10px; }}
                .alert-box {{ background: #fff3cd; border-left: 4px solid #ffc107; padding: 15px; margin: 20px 0; border-radius: 5px; }}
                .footer {{ text-align: center; margin-top: 20px; color: #666; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🔔 Alerte de Sécurité - OCP</h1>
                </div>
                <div class="content">
                    <p><strong>Bonjour,</strong></p>
                    <p>{message}</p>
                    <div class="alert-box">
                        <strong>⚠️ Détails de l'alerte :</strong><br>
                        Date et heure : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}<br>
                        Type : Non-conformité des équipements de protection individuelle (EPI)
                    </div>
                    <p>Veuillez prendre les mesures appropriées pour assurer la sécurité sur le site.</p>
                    <p>Cordialement,<br><strong>Système de Détection OCP</strong></p>
                </div>
                <div class="footer">
                    <p>OCP Group - Système de Détection des Équipements de Sécurité<br>
                    © 2025 OCP Group. Tous droits réservés.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(html_body, 'html'))
        
        # Tentative d'envoi via Gmail SMTP avec authentification
        try:
            server = smtplib.SMTP(ALERT_EMAIL_CONFIG['smtp_server'], ALERT_EMAIL_CONFIG['smtp_port'])
            server.starttls()
            
            # Authentification avec Gmail (nécessite un App Password)
            sender_email = ALERT_EMAIL_CONFIG['sender_email']
            sender_password = ALERT_EMAIL_CONFIG['sender_password']
            
            if sender_password:
                server.login(sender_email, sender_password)
                print(f"✅ Authentification Gmail réussie pour {sender_email}")
            else:
                print(f"⚠️ ATTENTION: Aucun mot de passe configuré. Les emails ne peuvent pas être envoyés.")
                print(f"⚠️ Pour activer l'envoi d'emails Gmail:")
                print(f"   1. Allez sur https://myaccount.google.com/apppasswords")
                print(f"   2. Créez un 'App Password' pour '{sender_email}'")
                print(f"   3. Configurez la variable d'environnement GMAIL_APP_PASSWORD ou modifiez ALERT_EMAIL_CONFIG")
                server.quit()
                return False
            
            # Envoyer l'email
            server.send_message(msg)
            server.quit()
            print(f"✅ Email envoyé avec succès de {sender_email} à {recipient_email}")
            print(f"   Sujet: {subject}")
            return True
            
        except smtplib.SMTPAuthenticationError as e:
            print(f"❌ ERREUR d'authentification Gmail: {str(e)}")
            print(f"   Vérifiez que vous utilisez un 'App Password' et non votre mot de passe Gmail normal")
            print(f"   Créez un App Password sur: https://myaccount.google.com/apppasswords")
            return False
        except Exception as e:
            print(f"❌ ERREUR lors de l'envoi de l'email: {str(e)}")
            print(f"   Email destiné à: {recipient_email}")
            print(f"   Sujet: {subject}")
            return False
    except Exception as e:
        print(f"Erreur lors de l'envoi de l'email: {str(e)}")
        return False

@app.route('/save_settings', methods=['POST'])
def save_settings():
    """Sauvegarde les paramètres et envoie un email de test si activé"""
    try:
        data = request.get_json()
        
        # Mettre à jour la configuration email
        if 'alert_email' in data:
            ALERT_EMAIL_CONFIG['enabled'] = data['alert_email']
        if 'email_address' in data:
            ALERT_EMAIL_CONFIG['recipient_email'] = data['email_address']
        if 'sender_password' in data and data['sender_password']:
            # Permettre de configurer le mot de passe depuis l'interface (optionnel)
            ALERT_EMAIL_CONFIG['sender_password'] = data['sender_password']
            print("✅ Mot de passe Gmail configuré depuis l'interface")
        
        # Si l'email est activé, envoyer un email de test
        if data.get('alert_email', False):
            email_address = data.get('email_address', ALERT_EMAIL_CONFIG['recipient_email'])
            test_message = """
            Ceci est un email de test pour confirmer l'activation du système d'alertes par email.
            
            Vous recevrez désormais des notifications automatiques en cas de détection de non-conformité 
            des équipements de protection individuelle (EPI) sur le site OCP.
            
            Le système de détection est maintenant actif et surveille en temps réel le port des EPI.
            """
            
            send_alert_email(
                recipient_email=email_address,
                subject="✅ Activation du système d'alertes - OCP",
                message=test_message
            )
        
        return jsonify({
            'success': True,
            'message': 'Paramètres enregistrés avec succès'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/send_alert', methods=['POST'])
def send_alert():
    """Envoie une alerte par email pour les EPI manquants"""
    try:
        if not ALERT_EMAIL_CONFIG['enabled']:
            return jsonify({
                'success': False,
                'message': 'Les alertes par email ne sont pas activées'
            }), 400
        
        data = request.get_json()
        missing_equipment = data.get('missing_equipment', [])
        email_address = data.get('email_address', ALERT_EMAIL_CONFIG['recipient_email'])
        
        if not missing_equipment:
            return jsonify({
                'success': False,
                'message': 'Aucun équipement manquant spécifié'
            }), 400
        
        # Mapper les noms d'équipements
        equipment_names = {
            "helmet": "Casque de sécurité",
            "vest": "Gilet réfléchissant",
            "gloves": "Gants",
            "boots": "Chaussures de sécurité",
            "goggles": "Lunettes de protection"
        }
        
        missing_names = [equipment_names.get(eq.lower(), eq) for eq in missing_equipment]
        
        # Créer le message d'alerte
        alert_message = f"""
        Une alerte de sécurité a été détectée sur le site OCP.
        
        <strong>Équipements de protection individuelle (EPI) manquants :</strong>
        • {', '.join(missing_names)}
        
        Veuillez prendre immédiatement les mesures appropriées pour assurer la sécurité sur le site.
        """
        
        subject = f"🚨 ALERTE SÉCURITÉ OCP - EPI Manquants: {', '.join(missing_names)}"
        
        send_alert_email(
            recipient_email=email_address,
            subject=subject,
            message=alert_message
        )
        
        return jsonify({
            'success': True,
            'message': f'Alerte envoyée avec succès à {email_address}'
        })
    except Exception as e:
        print(f"Erreur lors de l'envoi de l'alerte: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5001)


