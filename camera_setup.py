"""
Configuration du matériel et gestion de la caméra - Tâche 1
Projet: Contrôle qualité basé sur la vision par ordinateur pour la détection des défauts de bouteilles
Ce script permet de:
1. Configurer et tester la caméra
2. S'assurer que le flux vidéo fonctionne correctement
3. Tester la caméra avec différentes résolutions et paramètres
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime

class CameraManager:
    def __init__(self, camera_id=0, resolution=(640, 480), fps=30):
        """
        Initialise le gestionnaire de caméra.
        
        Args:
            camera_id (int): ID de la caméra (0 pour la webcam par défaut)
            resolution (tuple): Résolution souhaitée (largeur, hauteur)
            fps (int): Images par seconde souhaitées
        """
        self.camera_id = camera_id
        self.resolution = resolution
        self.fps = fps
        self.camera = None
        self.is_raspberry_pi = self._check_if_raspberry_pi()
        
    def _check_if_raspberry_pi(self):
        """Vérifie si le code s'exécute sur un Raspberry Pi"""
        try:
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read()
                return 'Raspberry Pi' in model
        except:
            return False
    
    def initialize_camera(self):
        """Configure et initialise la caméra"""
        try:
            # Initialisation de la caméra
            self.camera = cv2.VideoCapture(self.camera_id)
            
            # Configuration de la résolution
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            
            # Configuration des FPS
            self.camera.set(cv2.CAP_PROP_FPS, self.fps)
            
            if not self.camera.isOpened():
                raise Exception("Erreur lors de l'ouverture de la caméra")
                
            # Vérification des paramètres réels
            actual_width = self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self.camera.get(cv2.CAP_PROP_FPS)
            
            print(f"Caméra initialisée avec succès:")
            print(f"- Résolution demandée: {self.resolution[0]}x{self.resolution[1]}")
            print(f"- Résolution actuelle: {actual_width}x{actual_height}")
            print(f"- FPS demandés: {self.fps}")
            print(f"- FPS actuels: {actual_fps}")
            
            return True
            
        except Exception as e:
            print(f"Erreur lors de l'initialisation de la caméra: {str(e)}")
            return False
    
    def capture_single_frame(self):
        """Capture une seule image de la caméra"""
        if self.camera is None or not self.camera.isOpened():
            print("La caméra n'est pas initialisée")
            return None
        
        ret, frame = self.camera.read()
        if not ret:
            print("Erreur lors de la capture d'image")
            return None
        
        return frame
    
    def save_image(self, frame, folder="captured_images"):
        """Sauvegarde l'image capturée dans un dossier"""
        try:
            # Créer le dossier s'il n'existe pas
            if not os.path.exists(folder):
                os.makedirs(folder)
                
            # Générer un nom de fichier avec la date et l'heure
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{folder}/image_{timestamp}.jpg"
            
            # Sauvegarder l'image
            cv2.imwrite(filename, frame)
            print(f"Image sauvegardée: {filename}")
            return filename
            
        except Exception as e:
            print(f"Erreur lors de la sauvegarde de l'image: {str(e)}")
            return None
    
    def test_camera_stream(self, display_time=30, save_sample=True):
        """
        Teste le flux vidéo de la caméra pendant une durée spécifiée
        
        Args:
            display_time (int): Durée d'affichage en secondes (0 pour infini)
            save_sample (bool): Sauvegarder un échantillon d'image
        """
        if not self.initialize_camera():
            return
        
        print(f"Test du flux vidéo pendant {display_time} secondes...")
        print("Appuyez sur 'q' pour quitter, 's' pour sauvegarder une image")
        
        start_time = time.time()
        frame_count = 0
        
        while True:
            # Vérifier le temps écoulé
            if display_time > 0 and (time.time() - start_time) > display_time:
                break
                
            # Capturer une image
            ret, frame = self.camera.read()
            if not ret:
                print("Erreur lors de la capture d'image")
                break
                
            # Afficher l'image
            cv2.imshow("Test de caméra", frame)
            
            # Calculer et afficher les FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time >= 1:
                fps = frame_count / elapsed_time
                cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Gérer les touches
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_image(frame)
        
        # Sauvegarder un échantillon avant de terminer
        if save_sample:
            self.save_image(frame)
            
        # Afficher les statistiques
        if frame_count > 0:
            avg_fps = frame_count / (time.time() - start_time)
            print(f"Test terminé. FPS moyens: {avg_fps:.2f}")
            
        # Libérer les ressources
        self.release()
    
    def test_camera_parameters(self):
        """Teste différents paramètres de la caméra"""
        if not self.initialize_camera():
            return
            
        print("Test des paramètres de la caméra...")
        
        # Liste des résolutions à tester
        resolutions = [
            (320, 240),
            (640, 480),
            (800, 600),
            (1280, 720),
            (1920, 1080)
        ]
        
        results = []
        
        for width, height in resolutions:
            print(f"Test de la résolution {width}x{height}...")
            
            # Configurer la résolution
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # Récupérer la résolution réelle
            actual_width = self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
            
            # Capturer quelques images pour stabiliser
            for _ in range(5):
                self.camera.read()
                
            # Mesurer les FPS
            frame_count = 0
            start_time = time.time()
            duration = 3  # secondes
            
            while time.time() - start_time < duration:
                ret, frame = self.camera.read()
                if not ret:
                    break
                frame_count += 1
                
                # Afficher l'image
                cv2.imshow("Test de résolution", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Calculer les FPS
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Enregistrer les résultats
            results.append({
                "resolution_requested": (width, height),
                "resolution_actual": (actual_width, actual_height),
                "fps": fps
            })
            
            print(f"Résolution: {actual_width}x{actual_height}, FPS: {fps:.2f}")
            
        cv2.destroyAllWindows()
        
        # Afficher un résumé
        print("\nRésumé des tests de résolution:")
        print("------------------------------")
        for result in results:
            print(f"Résolution demandée: {result['resolution_requested'][0]}x{result['resolution_requested'][1]}")
            print(f"Résolution réelle: {result['resolution_actual'][0]}x{result['resolution_actual'][1]}")
            print(f"FPS: {result['fps']:.2f}")
            print("------------------------------")
            
        # Libérer les ressources
        self.release()
        
        # Retourner la meilleure résolution (celle avec le meilleur FPS)
        best_result = max(results, key=lambda x: x['fps'])
        print(f"Meilleure résolution: {best_result['resolution_actual'][0]}x{best_result['resolution_actual'][1]} avec {best_result['fps']:.2f} FPS")
        
        return best_result
    
    def release(self):
        """Libère les ressources de la caméra"""
        if self.camera is not None:
            self.camera.release()
            cv2.destroyAllWindows()
            print("Caméra libérée")

def create_camera_test_report(camera_manager, output_file="camera_test_report.txt"):
    """
    Crée un rapport détaillé des tests de la caméra
    
    Args:
        camera_manager: Instance de CameraManager
        output_file: Nom du fichier de sortie
    """
    try:
        # Initialiser la caméra
        if not camera_manager.initialize_camera():
            print("Impossible de générer le rapport: échec de l'initialisation de la caméra")
            return
        
        # Récupérer les informations de la caméra
        camera_props = {
            "ID de la caméra": camera_manager.camera_id,
            "Résolution configurée": camera_manager.resolution,
            "FPS configurés": camera_manager.fps,
            "Résolution réelle": (
                camera_manager.camera.get(cv2.CAP_PROP_FRAME_WIDTH),
                camera_manager.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
            ),
            "FPS réels": camera_manager.camera.get(cv2.CAP_PROP_FPS),
            "Backend OpenCV": camera_manager.camera.getBackendName()
        }
        
        # Vérifier le support de certaines fonctionnalités
        camera_props["Support autofocus"] = "Oui" if camera_manager.camera.get(cv2.CAP_PROP_AUTOFOCUS) >= 0 else "Non"
        camera_props["Support exposition auto"] = "Oui" if camera_manager.camera.get(cv2.CAP_PROP_AUTO_EXPOSURE) >= 0 else "Non"
        
        # Tester la vitesse d'acquisition
        frame_count = 30
        start_time = time.time()
        frames = []
        
        for _ in range(frame_count):
            ret, frame = camera_manager.camera.read()
            if ret:
                frames.append(frame)
        
        acquisition_time = time.time() - start_time
        avg_fps = frame_count / acquisition_time if acquisition_time > 0 else 0
        camera_props["Vitesse d'acquisition mesurée (FPS)"] = avg_fps
        
        # Tester la qualité d'image
        if frames:
            # Prendre la dernière image
            test_frame = frames[-1]
            
            # Calculer la netteté (utilisation de la variance du Laplacien)
            gray = cv2.cvtColor(test_frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            camera_props["Netteté (variance du Laplacian)"] = laplacian_var
            
            # Enregistrer une image test
            test_image_path = "camera_test_image.jpg"
            cv2.imwrite(test_image_path, test_frame)
            camera_props["Image test sauvegardée"] = test_image_path
        
        # Écrire le rapport
        with open(output_file, 'w') as f:
            f.write("=== RAPPORT DE TEST DE CAMÉRA ===\n")
            f.write(f"Date et heure: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Système: {'Raspberry Pi' if camera_manager.is_raspberry_pi else 'PC/Autre'}\n")
            f.write(f"Version OpenCV: {cv2.__version__}\n\n")
            
            f.write("--- PROPRIÉTÉS DE LA CAMÉRA ---\n")
            for prop, value in camera_props.items():
                f.write(f"{prop}: {value}\n")
            
            f.write("\n--- RECOMMANDATIONS ---\n")
            
            # Recommandations basées sur les tests
            if avg_fps < 15:
                f.write("⚠️ La vitesse d'acquisition est faible. Envisagez de réduire la résolution ou de vérifier la connexion de la caméra.\n")
                
            if "Netteté (variance du Laplacian)" in camera_props:
                if camera_props["Netteté (variance du Laplacian)"] < 100:
                    f.write("⚠️ La netteté de l'image est faible. Vérifiez l'éclairage et la mise au point de la caméra.\n")
            
            if camera_manager.resolution[0] > 1280 and avg_fps < 20:
                f.write(f"ℹ️ Pour une meilleure performance en temps réel, envisagez d'utiliser une résolution plus basse (ex: 640x480).\n")
                
            f.write("\nRapport généré avec succès.\n")
            
        print(f"Rapport de test de caméra généré: {output_file}")
        
        # Libérer les ressources
        camera_manager.release()
        
        return camera_props
        
    except Exception as e:
        print(f"Erreur lors de la création du rapport: {str(e)}")
        return None


def main():
    """Fonction principale pour tester les fonctionnalités"""
    print("=== SYSTÈME DE DÉTECTION DE DÉFAUTS DE BOUTEILLES ===")
    print("Configuration et test de la caméra - Tâche 1")
    print("--------------------------------------------------")
    
    # Demander à l'utilisateur de choisir une option
    print("\nOptions disponibles:")
    print("1. Tester le flux vidéo de la caméra")
    print("2. Tester différentes résolutions")
    print("3. Capturer une image")
    print("4. Générer un rapport de test de caméra")
    print("5. Quitter")
    
    choice = input("\nEntrez votre choix (1-5): ")
    
    # Créer une instance du gestionnaire de caméra
    camera_manager = CameraManager()
    
    if choice == '1':
        # Tester le flux vidéo
        camera_manager.test_camera_stream(display_time=30)
    elif choice == '2':
        # Tester différentes résolutions
        camera_manager.test_camera_parameters()
    elif choice == '3':
        # Capturer une image
        if camera_manager.initialize_camera():
            frame = camera_manager.capture_single_frame()
            if frame is not None:
                camera_manager.save_image(frame)
            camera_manager.release()
    elif choice == '4':
        # Générer un rapport de test
        create_camera_test_report(camera_manager)
    elif choice == '5':
        print("Programme terminé.")
    else:
        print("Option non valide.")


if __name__ == "__main__":
    main() 