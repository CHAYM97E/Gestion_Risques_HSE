"""
Script pour télécharger un modèle SH17 pré-entraîné depuis GitHub.
Les modèles sont disponibles sur: https://github.com/ahmadmughees/SH17dataset/releases
"""

import os
import urllib.request
from pathlib import Path

# URL des modèles SH17 pré-entraînés
MODEL_URLS = {
    "yolo8n": "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8n.pt",
    "yolo8s": "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8s.pt",
    "yolo8m": "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8m.pt",
    "yolo9e": "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo9e.pt",
    "yolo10n": "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo10n.pt",
}

def download_model(model_name="yolo8n", destination_dir="models", rename_to="sh17.pt"):
    """
    Télécharge un modèle SH17 pré-entraîné.
    
    Args:
        model_name: Nom du modèle à télécharger (yolo8n, yolo8s, yolo8m, yolo9e, yolo10n)
        destination_dir: Dossier de destination (par défaut: models/)
        rename_to: Nom du fichier de destination (par défaut: sh17.pt)
    """
    if model_name not in MODEL_URLS:
        print(f"❌ Modèle '{model_name}' non disponible.")
        print(f"Modèles disponibles: {', '.join(MODEL_URLS.keys())}")
        return False
    
    # Obtenir le répertoire du script
    script_dir = Path(__file__).parent
    models_dir = script_dir / destination_dir
    models_dir.mkdir(exist_ok=True)
    
    output_path = models_dir / rename_to
    url = MODEL_URLS[model_name]
    
    # Vérifier si le fichier existe déjà
    if output_path.exists():
        print(f"⚠️  Le fichier {output_path} existe déjà.")
        response = input("Voulez-vous le télécharger à nouveau? (o/n): ")
        if response.lower() != 'o':
            print("Téléchargement annulé.")
            return True
    
    print(f"📥 Téléchargement de {model_name} depuis GitHub...")
    print(f"   URL: {url}")
    print(f"   Destination: {output_path}")
    
    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, (downloaded * 100) / total_size)
            print(f"\r   Progression: {percent:.1f}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, output_path, show_progress)
        print(f"\n✅ Modèle téléchargé avec succès: {output_path}")
        print(f"   Taille: {output_path.stat().st_size / (1024*1024):.1f} MB")
        return True
        
    except Exception as e:
        print(f"\n❌ Erreur lors du téléchargement: {e}")
        if output_path.exists():
            output_path.unlink()  # Supprimer le fichier partiellement téléchargé
        return False


if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("Téléchargement de modèle SH17 pré-entraîné")
    print("=" * 60)
    print("\nModèles disponibles:")
    print("  - yolo8n:  Rapide, bonne précision (67.5% mAP50)")
    print("  - yolo8s:  Équilibré (81.5% mAP50)")
    print("  - yolo8m:  Plus précis (77.1% mAP50)")
    print("  - yolo9e:  Meilleure précision (81.0% mAP50) ⭐ RECOMMANDÉ")
    print("  - yolo10n: Dernière version, rapide (66.8% mAP50)")
    print()
    
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    else:
        model_name = input("Quel modèle voulez-vous télécharger? [yolo8n]: ").strip() or "yolo8n"
    
    success = download_model(model_name, destination_dir="models", rename_to="sh17.pt")
    
    if success:
        print("\n✅ Terminé! Vous pouvez maintenant utiliser le modèle avec detect.init_models()")
    else:
        print("\n❌ Échec du téléchargement. Veuillez réessayer ou télécharger manuellement depuis:")
        print("   https://github.com/ahmadmughees/SH17dataset/releases")

