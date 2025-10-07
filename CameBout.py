"""
Script simple de détection de bouteilles - Tâche 1
Projet: Contrôle qualité basé sur la vision par ordinateur
Ce script configure la caméra et effectue une capture et détection basique de contours
qui pourrait être utile pour identifier des bouteilles.
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime

def initialize_camera(camera_id=0, resolution=(640, 480)):
    """
    Initialise la caméra avec la résolution spécifiée
    
    Args:
        camera_id (int): ID de la caméra (0 par défaut)
        resolution (tuple): Résolution souhaitée (largeur, hauteur)
        
    Returns:
        cap: Objet de capture vidéo ou None en cas d'échec
    """
    try:
        # Initialiser la caméra
        cap = cv2.VideoCapture(camera_id)
        
        # Vérifier si la caméra est ouverte
        if not cap.isOpened():
            print("Erreur: Impossible d'ouvrir la caméra")
            return None
        
        # Configurer la résolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        
        # Afficher les informations
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"Caméra initialisée - Résolution: {actual_width}x{actual_height}")
        
        return cap
    
    except Exception as e:
        print(f"Erreur lors de l'initialisation de la caméra: {str(e)}")
        return None

def save_image(image, folder="images"):
    """
    Sauvegarde une image dans un dossier
    
    Args:
        image: Image à sauvegarder
        folder (str): Dossier de destination
        
    Returns:
        str: Chemin de l'image sauvegardée ou None en cas d'échec
    """
    try:
        # Créer le dossier s'il n'existe pas
        if not os.path.exists(folder):
            os.makedirs(folder)
        
        # Générer un nom avec horodatage
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"{folder}/image_{timestamp}.jpg"
        
        # Sauvegarder l'image
        cv2.imwrite(filepath, image)
        print(f"Image sauvegardée: {filepath}")
        
        return filepath
    
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image: {str(e)}")
        return None

def detect_bottle_contours(image):
    """
    Détecte les contours qui pourraient correspondre à des bouteilles
    
    Args:
        image: Image d'entrée
        
    Returns:
        image: Image avec les contours dessinés
        contours: Liste des contours détectés
    """
    # Créer une copie de l'image
    output = image.copy()
    
    # Convertir en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Appliquer un flou gaussien
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Détection des bords avec Canny
    edges = cv2.Canny(blurred, 50, 150)
    
    # Trouver les contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filtrer les contours par taille
    filtered_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # Ajuster ces valeurs selon la taille des bouteilles dans votre image
        if area > 1000:  # Filtre les petits contours
            filtered_contours.append(contour)
    
    # Dessiner les contours sur l'image
    cv2.drawContours(output, filtered_contours, -1, (0, 255, 0), 2)
    
    return output, filtered_contours

def main():
    print("=== SYSTÈME DE DÉTECTION DE BOUTEILLES ===")
    print("Configuration et test de la caméra - Tâche 1")
    
    # Initialiser la caméra
    cap = initialize_camera()
    if cap is None:
        return
    
    print("\nOptions:")
    print("1. Visualiser le flux vidéo en temps réel")
    print("2. Capturer une image et détecter les contours")
    print("3. Quitter")
    
    choice = input("Entrez votre choix (1-3): ")
    
    if choice == '1':
        print("Visualisation du flux vidéo. Appuyez sur 'q' pour quitter, 's' pour sauvegarder.")
        
        while True:
            # Capturer une frame
            ret, frame = cap.read()
            if not ret:
                print("Erreur: Impossible de lire une frame")
                break
            
            # Afficher la frame
            cv2.imshow("Flux vidéo", frame)
            
            # Détecter les contours
            contour_image, contours = detect_bottle_contours(frame)
            cv2.imshow("Détection de contours", contour_image)
            
            # Afficher le nombre de contours détectés
            cv2.putText(contour_image, f"Contours: {len(contours)}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Attendre une touche
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_image(frame)
                save_image(contour_image, "contours")
        
    elif choice == '2':
        print("Capture d'une image et détection des contours...")
        
        # Capturer quelques frames pour stabiliser la caméra
        for _ in range(10):
            cap.read()
        
        # Capturer une frame
        ret, frame = cap.read()
        if not ret:
            print("Erreur: Impossible de lire une frame")
            return
        
        # Sauvegarder l'image originale
        save_image(frame)
        
        # Détecter et dessiner les contours
        contour_image, contours = detect_bottle_contours(frame)
        
        # Sauvegarder l'image avec les contours
        save_image(contour_image, "contours")
        
        print(f"Nombre de contours détectés: {len(contours)}")
        
        # Afficher les images
        cv2.imshow("Image originale", frame)
        cv2.imshow("Contours détectés", contour_image)
        cv2.waitKey(0)
        
    elif choice == '3':
        print("Programme terminé.")
    
    else:
        print("Option non valide.")
    
    # Libérer les ressources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Erreur: {str(e)}")
        import traceback
        traceback.print_exc()