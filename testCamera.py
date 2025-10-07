"""
Script simple pour tester la caméra - Tâche 1
Projet: Contrôle qualité basé sur la vision par ordinateur
"""

import cv2
import time
import os

def test_camera(camera_id=0, resolution=(640, 480), test_duration=10):
    """
    Fonction simple pour tester la caméra
    
    Args:
        camera_id (int): ID de la caméra (0 pour la webcam par défaut)
        resolution (tuple): Résolution souhaitée (largeur, hauteur)
        test_duration (int): Durée du test en secondes
    """
    try:
        print(f"Initialisation de la caméra {camera_id}...")
        
        # Initialiser la caméra
        cap = cv2.VideoCapture(camera_id)
        
        # Vérifier si la caméra est ouverte
        if not cap.isOpened():
            print("Erreur: Impossible d'ouvrir la caméra")
            return False
        
        # Configurer la résolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        
        # Afficher les propriétés réelles
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"Résolution configurée: {resolution[0]}x{resolution[1]}")
        print(f"Résolution réelle: {actual_width}x{actual_height}")
        
        # Compteur de frames pour le calcul des FPS
        frame_count = 0
        start_time = time.time()
        
        print(f"Test de la caméra pendant {test_duration} secondes...")
        print("Appuyez sur 'q' pour quitter, 's' pour sauvegarder une image")
        
        while True:
            # Vérifier si le temps de test est écoulé
            current_time = time.time()
            if current_time - start_time > test_duration:
                break
                
            # Capturer une frame
            ret, frame = cap.read()
            
            # Vérifier si la capture a réussi
            if not ret:
                print("Erreur: Échec de la capture de frame")
                break
                
            # Incrémenter le compteur de frames
            frame_count += 1
            
            # Calculer et afficher les FPS
            elapsed_time = current_time - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Afficher la frame
            cv2.imshow('Test Camera', frame)
            
            # Attendre l'appui sur une touche
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Test interrompu par l'utilisateur")
                break
            elif key == ord('s'):
                # Créer un dossier pour les images si nécessaire
                if not os.path.exists('images'):
                    os.makedirs('images')
                
                # Enregistrer l'image
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                image_path = f"images/capture_{timestamp}.jpg"
                cv2.imwrite(image_path, frame)
                print(f"Image sauvegardée: {image_path}")
        
        # Calculer les FPS moyens
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print(f"Test terminé. Frames capturées: {frame_count}, Temps: {total_time:.2f}s, FPS moyens: {avg_fps:.2f}")
        
        # Libérer les ressources
        cap.release()
        cv2.destroyAllWindows()
        
        return True
        
    except Exception as e:
        print(f"Erreur lors du test de la caméra: {str(e)}")
        return False

if __name__ == "__main__":
    # Tester la caméra avec les paramètres par défaut
    test_camera()