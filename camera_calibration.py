"""
Calibration de la caméra - Module complémentaire pour la Tâche 1
Projet: Contrôle qualité basé sur la vision par ordinateur

Ce script permet de calibrer la caméra pour corriger les distorsions et améliorer
la précision des mesures pour la détection des défauts.
"""

import cv2
import numpy as np
import os
import glob
import time

class CameraCalibration:
    def __init__(self, chessboard_size=(9, 6), square_size=24.0):
        """
        Initialise le module de calibration de caméra
        
        Args:
            chessboard_size (tuple): Nombre de coins internes sur l'échiquier (colonnes, lignes)
            square_size (float): Taille d'un carré de l'échiquier en mm
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        
        # Préparer les points de l'objet, comme (0,0,0), (1,0,0), (2,0,0) ...., (8,5,0)
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size
        
        # Tableaux pour stocker les points de l'objet et les points de l'image
        self.objpoints = []  # Points 3D dans l'espace réel
        self.imgpoints = []  # Points 2D dans le plan de l'image
        
        # Paramètres de calibration
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        
        # Métriques de qualité
        self.calibration_error = None
    
    def capture_calibration_images(self, camera, num_images=15, delay=2):
        """
        Capture des images de l'échiquier pour la calibration
        
        Args:
            camera: Instance de CameraManager ou cv2.VideoCapture
            num_images (int): Nombre d'images à capturer
            delay (int): Délai entre chaque capture en secondes
        
        Returns:
            list: Chemins des images capturées
        """
        print(f"Capture de {num_images} images pour la calibration...")
        print("Tenez l'échiquier devant la caméra dans différentes positions")
        print("Appuyez sur 'c' pour capturer, 'q' pour quitter")
        
        # Créer le dossier pour les images de calibration
        os.makedirs("calibration_images", exist_ok=True)
        
        # Liste pour stocker les chemins des images
        image_paths = []
        
        # Vérifier si la caméra est un gestionnaire ou un objet VideoCapture
        if hasattr(camera, 'camera'):
            cap = camera.camera
        else:
            cap = camera
        
        # Compteur d'images
        count = 0
        last_capture_time = time.time()
        
        while count < num_images:
            # Lire une frame
            ret, frame = cap.read()
            if not ret:
                print("Erreur lors de la capture d'image")
                break
            
            # Afficher le nombre d'images restantes
            text = f"Images: {count}/{num_images} | Appuyez sur 'c' pour capturer"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Afficher un indicateur de prêt si assez de temps s'est écoulé
            current_time = time.time()
            if current_time - last_capture_time >= delay:
                cv2.putText(frame, "PRÊT!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Afficher l'image
            cv2.imshow('Calibration de caméra', frame)
            
            # Gérer les touches
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Capture interrompue")
                break
            elif key == ord('c') and current_time - last_capture_time >= delay:
                # Sauvegarder l'image
                image_path = f"calibration_images/calib_{count:02d}.jpg"
                cv2.imwrite(image_path, frame)
                image_paths.append(image_path)
                print(f"Image {count+1}/{num_images} capturée: {image_path}")
                
                # Mettre à jour le compteur et le temps
                count += 1
                last_capture_time = current_time
        
        cv2.destroyWindow('Calibration de caméra')
        print(f"{count} images capturées pour la calibration")
        return image_paths
    
    def find_chessboard_corners(self, image_paths=None):
        """
        Détecte les coins de l'échiquier dans les images
        
        Args:
            image_paths (list): Liste des chemins d'images. Si None, utilise les images dans 'calibration_images/'
        
        Returns:
            bool: True si suffisamment de coins ont été trouvés, False sinon
        """
        # Si aucun chemin n'est fourni, utiliser tous les fichiers jpg du dossier
        if image_paths is None:
            image_paths = glob.glob('calibration_images/*.jpg')
        
        if not image_paths:
            print("Aucune image de calibration trouvée")
            return False
        
        print(f"Recherche des coins de l'échiquier dans {len(image_paths)} images...")
        
        # Réinitialiser les points
        self.objpoints = []
        self.imgpoints = []
        
        # Critères de l'algorithme de sous-pixel
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Nombre d'images réussies
        successful_images = 0
        
        for image_path in image_paths:
            # Charger l'image
            img = cv2.imread(image_path)
            if img is None:
                print(f"Impossible de charger l'image: {image_path}")
                continue
                
            # Convertir en niveaux de gris
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Trouver les coins de l'échiquier
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
            
            # Si trouvé, ajouter les points
            if ret:
                self.objpoints.append(self.objp)
                
                # Affiner la position des coins
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                self.imgpoints.append(corners2)
                
                # Dessiner et afficher les coins
                cv2.drawChessboardCorners(img, self.chessboard_size, corners2, ret)
                
                # Sauvegarder l'image avec les coins
                output_path = image_path.replace('.jpg', '_corners.jpg')
                cv2.imwrite(output_path, img)
                
                successful_images += 1
                print(f"Coins trouvés dans {image_path}")
            else:
                print(f"Coins non trouvés dans {image_path}")
        
        print(f"Coins trouvés dans {successful_images}/{len(image_paths)} images")
        
        return successful_images >= 10  # Au moins 10 images pour une bonne calibration
    
    def calibrate(self):
        """
        Calibre la caméra à partir des points trouvés
        
        Returns:
            bool: True si la calibration a réussi, False sinon
        """
        if not self.objpoints or not self.imgpoints:
            print("Pas assez de points pour la calibration")
            return False
        
        print("Calibration de la caméra en cours...")
        
        # Charger la première image pour obtenir les dimensions
        img = cv2.imread(glob.glob('calibration_images/*.jpg')[0])
        h, w = img.shape[:2]
        
        # Calibrer la caméra
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, (w, h), None, None)
        
        if not ret:
            print("Échec de la calibration")
            return False
        
        # Stocker les résultats
        self.camera_matrix = mtx
        self.dist_coeffs = dist
        self.rvecs = rvecs
        self.tvecs = tvecs
        
        # Calculer l'erreur de reprojection
        mean_error = 0
        for i in range(len(self.objpoints)):
            imgpoints2, _ = cv2.projectPoints(self.objpoints[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        
        self.calibration_error = mean_error / len(self.objpoints)
        print(f"Calibration terminée avec une erreur moyenne de reprojection: {self.calibration_error}")
        
        # Sauvegarder les paramètres de calibration
        self.save_calibration()
        
        return True
    
    def save_calibration(self, filename="camera_calibration.npz"):
        """
        Sauvegarde les paramètres de calibration dans un fichier
        
        Args:
            filename (str): Nom du fichier de sauvegarde
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Aucune donnée de calibration à sauvegarder")
            return
        
        np.savez(filename, 
                 camera_matrix=self.camera_matrix,
                 dist_coeffs=self.dist_coeffs,
                 rvecs=self.rvecs,
                 tvecs=self.tvecs,
                 calibration_error=self.calibration_error)
        
        print(f"Paramètres de calibration sauvegardés dans {filename}")
    
    def load_calibration(self, filename="camera_calibration.npz"):
        """
        Charge les paramètres de calibration depuis un fichier
        
        Args:
            filename (str): Nom du fichier de calibration
            
        Returns:
            bool: True si le chargement a réussi, False sinon
        """
        try:
            data = np.load(filename)
            self.camera_matrix = data['camera_matrix']
            self.dist_coeffs = data['dist_coeffs']
            self.rvecs = data['rvecs']
            self.tvecs = data['tvecs']
            self.calibration_error = data['calibration_error']
            
            print(f"Paramètres de calibration chargés depuis {filename}")
            print(f"Erreur de calibration: {self.calibration_error}")
            return True
            
        except Exception as e:
            print(f"Erreur lors du chargement de la calibration: {str(e)}")
            return False
    
    def undistort_image(self, img):
        """
        Corrige la distorsion d'une image
        
        Args:
            img: Image à corriger
            
        Returns:
            Image corrigée ou None en cas d'erreur
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Aucun paramètre de calibration disponible")
            return None
        
        h, w = img.shape[:2]
        
        # Optimiser la matrice de la caméra
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h))
        
        # Corriger la distorsion
        dst = cv2.undistort(img, self.camera_matrix, self.dist_coeffs, None, newcameramtx)
        
        # Découper la région d'intérêt
        x, y, w, h = roi
        if x > 0 and y > 0 and w > 0 and h > 0:
            dst = dst[y:y+h, x:x+w]
        
        return dst
    
    def generate_calibration_report(self, output_file="calibration_report.txt"):
        """
        Génère un rapport de calibration
        
        Args:
            output_file (str): Nom du fichier de sortie
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Aucune donnée de calibration disponible pour le rapport")
            return
        
        with open(output_file, 'w') as f:
            f.write("=== RAPPORT DE CALIBRATION DE CAMÉRA ===\n\n")
            f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Taille de l'échiquier: {self.chessboard_size[0]}x{self.chessboard_size[1]} coins\n")
            f.write(f"Taille des carrés: {self.square_size} mm\n\n")
            
            f.write("--- PARAMÈTRES DE CALIBRATION ---\n\n")
            f.write("Matrice de la caméra:\n")
            f.write(str(self.camera_matrix))
            f.write("\n\nCoefficients de distorsion:\n")
            f.write(str(self.dist_coeffs))
            f.write("\n\n")
            
            f.write("--- QUALITÉ DE LA CALIBRATION ---\n\n")
            f.write(f"Nombre d'images utilisées: {len(self.objpoints)}\n")
            f.write(f"Erreur de reprojection moyenne: {self.calibration_error}\n\n")
            
            if self.calibration_error < 0.5:
                f.write("Qualité de calibration: Excellente\n")
            elif self.calibration_error < 1.0:
                f.write("Qualité de calibration: Bonne\n")
            elif self.calibration_error < 1.5:
                f.write("Qualité de calibration: Acceptable\n")
            else:
                f.write("Qualité de calibration: Médiocre - Considérer une recalibration\n")
        
        print(f"Rapport de calibration généré: {output_file}")


def main():
    """Fonction principale pour tester la calibration"""
    from camera_setup import CameraManager
    
    print("=== CALIBRATION DE LA CAMÉRA ===")
    
    # Créer une instance du gestionnaire de caméra
    camera = CameraManager()
    if not camera.initialize_camera():
        print("Erreur d'initialisation de la caméra")
        return
    
    # Créer une instance de calibration
    calibration = CameraCalibration()
    
    # Menu
    print("\nOptions:")
    print("1. Capturer des images de calibration")
    print("2. Trouver les coins dans les images existantes")
    print("3. Calibrer la caméra")
    print("4. Tester la correction de distorsion")
    print("5. Charger une calibration existante")
    print("6. Quitter")
    
    choice = input("Entrez votre choix (1-6): ")
    
    if choice == '1':
        calibration.capture_calibration_images(camera)
    elif choice == '2':
        calibration.find_chessboard_corners()
    elif choice == '3':
        if calibration.find_chessboard_corners():
            calibration.calibrate()
            calibration.generate_calibration_report()
    elif choice == '4':
        if not calibration.load_calibration():
            print("Veuillez d'abord calibrer la caméra ou charger une calibration")
            return
        
        print("Test de la correction de distorsion. Appuyez sur 'q' pour quitter, 's' pour sauvegarder")
        while True:
            ret, frame = camera.camera.read()
            if not ret:
                break
                
            # Corriger la distorsion
            undistorted = calibration.undistort_image(frame)
            
            # Afficher les images
            cv2.imshow('Original', frame)
            cv2.imshow('Sans distorsion', undistorted)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite('original.jpg', frame)
                cv2.imwrite('undistorted.jpg', undistorted)
                print("Images sauvegardées")
        
        cv2.destroyAllWindows()
    elif choice == '5':
        calibration.load_calibration()
    elif choice == '6':
        print("Programme terminé")
    else:
        print("Option non valide")
    
    # Libérer les ressources
    camera.release()


if __name__ == "__main__":
    main()