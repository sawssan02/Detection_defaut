"""
Interface temps réel de détection des défauts - Tâche 2
Projet: Contrôle qualité basé sur la vision par ordinateur pour la détection des défauts de bouteilles

Ce script permet de:
1. Combiner le code de la Tâche 1 (capture) avec la Tâche 2 (prétraitement)
2. Créer une interface utilisateur simple pour visualiser le prétraitement en temps réel
3. Tester le système de détection de défauts sur des bouteilles
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime
import sys

# Importer les modules des autres tâches
# Assurez-vous que ces fichiers sont dans le même répertoire
try:
    from camera_setup import CameraManager
    from image_preprocessing import ImagePreprocessor
except ImportError:
    print("Erreur: Impossible d'importer les modules nécessaires.")
    print("Assurez-vous que camera_setup.py et image_preprocessing.py sont dans le même répertoire.")
    sys.exit(1)

class DefectDetectionInterface:
    def __init__(self):
        """Initialise l'interface de détection des défauts"""
        self.camera = None
        self.preprocessor = None
        self.window_name = "Détection de défauts de bouteilles"
        self.view_mode = 0  # 0: Vue principale, 1: Vue grille, 2: Vue défauts uniquement
        self.save_dir = "detection_results"
        self.running = False
        self.last_saved_time = 0
        self.detection_count = 0
        self.defect_count = 0
        
        # Créer le dossier de sortie
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
    
    def initialize(self, camera_id=0, resolution=(640, 480)):
        """Initialise la caméra et le préprocesseur"""
        try:
            # Initialiser la caméra
            self.camera = CameraManager(camera_id=camera_id, resolution=resolution)
            if not self.camera.initialize_camera():
                raise Exception("Erreur d'initialisation de la caméra")
            
            # Initialiser le préprocesseur
            self.preprocessor = ImagePreprocessor()
            
            return True
            
        except Exception as e:
            print(f"Erreur d'initialisation: {str(e)}")
            return False
    
    def create_visualization(self, results, show_fps=True, fps_value=0):
        """
        Crée une visualisation des résultats selon le mode de vue
        
        Args:
            results: Résultats du prétraitement
            show_fps: Afficher les FPS
            fps_value: Valeur des FPS à afficher
            
        Returns:
            Image pour l'affichage
        """
        h, w = results["original"].shape[:2]
        
        if self.view_mode == 0:
            # Vue principale: original avec défauts surlignés
            vis = results["defect_visualization"].copy()
            
            # Ajouter un rectangle en bas pour les informations
            info_height = 60
            info_panel = np.zeros((info_height, w, 3), dtype=np.uint8)
            vis = np.vstack([vis, info_panel])
            
            # Ajouter les informations
            defect_count = len(results["defect_regions"])
            cv2.putText(vis, f"Défauts: {defect_count}", (10, h + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if show_fps:
                cv2.putText(vis, f"FPS: {fps_value:.1f}", (w - 120, h + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Ajouter les instructions
            cv2.putText(vis, "v: changer vue | s: sauvegarder | q: quitter", (10, h + 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
        elif self.view_mode == 1:
            # Vue grille: plusieurs étapes du prétraitement
            # Redimensionner les images pour l'affichage en grille
            target_height = h // 2
            target_width = w // 3
            
            # Sélectionner les images pour la grille
            grid_images = [
                ("Original", cv2.resize(results["original"], (target_width, target_height))),
                ("Niveaux de gris", cv2.resize(cv2.cvtColor(results["gray"], cv2.COLOR_GRAY2BGR), (target_width, target_height))),
                ("Flou", cv2.resize(cv2.cvtColor(results["blurred"], cv2.COLOR_GRAY2BGR), (target_width, target_height))),
                ("Contraste", cv2.resize(cv2.cvtColor(results["enhanced"], cv2.COLOR_GRAY2BGR), (target_width, target_height))),
                ("Bords", cv2.resize(cv2.cvtColor(results["edges"], cv2.COLOR_GRAY2BGR), (target_width, target_height))),
                ("Défauts", cv2.resize(results["defect_visualization"], (target_width, target_height)))
            ]
            
            # Créer la grille
            top_row = np.hstack([img for _, img in grid_images[:3]])
            bottom_row = np.hstack([img for _, img in grid_images[3:]])
            grid = np.vstack([top_row, bottom_row])
            
            # Ajouter les titres
            for i, (title, _) in enumerate(grid_images[:3]):
                cv2.putText(grid, title, (i * target_width + 5, 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            for i, (title, _) in enumerate(grid_images[3:]):
                cv2.putText(grid, title, (i * target_width + 5, target_height + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Ajouter un rectangle en bas pour les informations
            info_height = 60
            info_panel = np.zeros((info_height, w, 3), dtype=np.uint8)
            vis = np.vstack([grid, info_panel])
            
            # Ajouter les informations
            defect_count = len(results["defect_regions"])
            cv2.putText(vis, f"Défauts: {defect_count}", (10, grid.shape[0] + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if show_fps:
                cv2.putText(vis, f"FPS: {fps_value:.1f}", (w - 120, grid.shape[0] + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Ajouter les instructions
            cv2.putText(vis, "v: changer vue | s: sauvegarder | q: quitter", (10, grid.shape[0] + 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
        else:  # view_mode == 2
            # Vue défauts uniquement: focus sur les régions avec défauts potentiels
            vis = results["original"].copy()
            
            # Dessiner les défauts avec zoom
            defect_regions = results["defect_regions"]
            if defect_regions:
                # Trier les défauts par score
                defect_regions = sorted(defect_regions, key=lambda x: x["defect_score"], reverse=True)
                
                # Sélectionner les 3 défauts les plus probables (ou moins s'il y en a moins)
                top_defects = defect_regions[:min(3, len(defect_regions))]
                
                # Dessiner des rectangles verts autour des défauts
                for defect in top_defects:
                    x, y, w_rect, h_rect = defect["bounding_box"]
                    score = defect["defect_score"]
                    
                    # Couleur basée sur le score (rouge pour les scores élevés)
                    color_b = 0
                    color_g = int(255 * (1 - score))
                    color_r = int(255 * score)
                    
                    # Dessiner le rectangle
                    cv2.rectangle(vis, (x, y), (x + w_rect, y + h_rect), (color_b, color_g, color_r), 2)
                    
                    # Ajouter le score
                    cv2.putText(vis, f"{score:.2f}", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (color_b, color_g, color_r), 2)
                
                # Créer une vue détaillée des défauts
                if top_defects:
                    # Créer une zone pour les vignettes de défauts
                    detail_height = 150
                    detail_panel = np.zeros((detail_height, w, 3), dtype=np.uint8)
                    
                    # Dessiner les vignettes
                    max_width = w // min(3, len(top_defects))
                    for i, defect in enumerate(top_defects):
                        x, y, w_rect, h_rect = defect["bounding_box"]
                        
                        # Agrandir légèrement la zone
                        x_pad = max(0, x - 10)
                        y_pad = max(0, y - 10)
                        w_pad = min(vis.shape[1] - x_pad, w_rect + 20)
                        h_pad = min(vis.shape[0] - y_pad, h_rect + 20)
                        
                        # Extraire la région
                        roi = vis[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad].copy()
                        
                        # Redimensionner pour l'affichage
                        aspect_ratio = h_pad / w_pad
                        thumbnail_width = min(max_width - 20, w_pad)
                        thumbnail_height = int(thumbnail_width * aspect_ratio)
                        
                        if thumbnail_height > detail_height - 40:
                            thumbnail_height = detail_height - 40
                            thumbnail_width = int(thumbnail_height / aspect_ratio)
                        
                        if roi.size > 0:  # Vérifier que la ROI n'est pas vide
                            thumbnail = cv2.resize(roi, (thumbnail_width, thumbnail_height))
                            
                            # Position dans le panneau de détail
                            pos_x = i * max_width + (max_width - thumbnail_width) // 2
                            pos_y = (detail_height - thumbnail_height) // 2
                            
                            # Insérer la vignette
                            detail_panel[pos_y:pos_y+thumbnail_height, pos_x:pos_x+thumbnail_width] = thumbnail
                            
                            # Ajouter une étiquette
                            cv2.putText(detail_panel, f"Défaut #{i+1}", (pos_x, pos_y - 5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Ajouter le panneau de détail
                    vis = np.vstack([vis, detail_panel])
            
            # Ajouter un rectangle en bas pour les informations
            info_height = 60
            info_panel = np.zeros((info_height, w, 3), dtype=np.uint8)
            vis = np.vstack([vis, info_panel])
            
            # Hauteur totale de l'image
            total_height = vis.shape[0]
            
            # Ajouter les informations
            defect_count = len(results["defect_regions"])
            cv2.putText(vis, f"Défauts: {defect_count}", (10, total_height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if show_fps:
                cv2.putText(vis, f"FPS: {fps_value:.1f}", (w - 120, total_height - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Ajouter les instructions
            cv2.putText(vis, "v: changer vue | s: sauvegarder | q: quitter", (10, total_height - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return vis
    
    def save_results(self, results, with_defects=False):
        """
        Sauvegarde les résultats actuels
        
        Args:
            results: Résultats du prétraitement
            with_defects: Indique si l'image contient des défauts
        """
        # Générer un nom de fichier avec horodatage
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Préfixe selon la présence de défauts
        prefix = "defect" if with_defects else "normal"
        base_filename = f"{prefix}_{timestamp}"
        
        # Sauvegarder les résultats
        saved_files = self.preprocessor.save_preprocessing_results(
            results, 
            base_filename=base_filename
        )
        
        print(f"Résultats sauvegardés: {base_filename}")
        
        return saved_files
    
    def run(self, params=None):
        """
        Exécute l'interface de détection en temps réel
        
        Args:
            params: Paramètres optionnels pour le prétraitement
        """
        if self.camera is None or self.preprocessor is None:
            print("Erreur: L'interface n'est pas initialisée")
            return False
        
        # Créer une fenêtre
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        
        # Variables pour le calcul des FPS
        frame_count = 0
        fps = 0
        fps_start_time = time.time()
        
        # Démarrer la boucle principale
        self.running = True
        print("Détection de défauts en cours...")
        print("Appuyez sur 'v' pour changer de vue, 's' pour sauvegarder, 'q' pour quitter")
        
        while self.running:
            # Capturer une image
            frame = self.camera.capture_single_frame()
            
            if frame is None:
                print("Erreur lors de la capture d'image")
                break
            
            # Prétraiter l'image
            start_time = time.time()
            results = self.preprocessor.preprocess_image(frame, params)
            processing_time = time.time() - start_time
            
            # Calculer les FPS
            frame_count += 1
            elapsed_time = time.time() - fps_start_time
            if elapsed_time >= 1.0:
                fps = frame_count / elapsed_time
                frame_count = 0
                fps_start_time = time.time()
            
            # Créer la visualisation
            vis = self.create_visualization(results, show_fps=True, fps_value=fps)
            
            # Afficher la visualisation
            cv2.imshow(self.window_name, vis)
            
            # Mettre à jour les compteurs
            self.detection_count += 1
            defect_count = len(results["defect_regions"])
            if defect_count > 0:
                self.defect_count += 1
            
            # Sauvegarder automatiquement si des défauts sont détectés
            current_time = time.time()
            if defect_count > 0 and (current_time - self.last_saved_time) > 2.0:  # Limiter à une sauvegarde toutes les 2 secondes
                self.save_results(results, with_defects=True)
                self.last_saved_time = current_time
            
            # Gestion des touches
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                self.running = False
            elif key == ord('v'):
                # Changer de mode de vue (0, 1, 2)
                self.view_mode = (self.view_mode + 1) % 3
                print(f"Mode de vue changé: {self.view_mode}")
            elif key == ord('s'):
                # Sauvegarder les résultats actuels
                self.save_results(results, with_defects=(defect_count > 0))
            
            # Afficher les statistiques périodiquement
            if self.detection_count % 100 == 0:
                defect_rate = (self.defect_count / self.detection_count) * 100 if self.detection_count > 0 else 0
                print(f"Statistiques: {self.detection_count} images traitées, {self.defect_count} défauts détectés ({defect_rate:.1f}%)")
        
        # Fermer les fenêtres
        cv2.destroyAllWindows()
        
        return True
    
    def release(self):
        """Libère les ressources"""
        if self.camera is not None:
            self.camera.release()
        
        print("Interface de détection arrêtée.")


def main():
    """Fonction principale pour exécuter l'interface de détection"""
    print("=== INTERFACE DE DÉTECTION DE DÉFAUTS DE BOUTEILLES ===")
    print("Intégration des Tâches 1 et 2")
    
    # Créer l'interface
    interface = DefectDetectionInterface()
    
    # Menu des options
    print("\nOptions disponibles:")
    print("1. Lancer la détection en temps réel")
    print("2. Configurer les paramètres de détection")
    print("3. Quitter")
    
    choice = input("\nEntrez votre choix (1-3): ")
    
    if choice == '1':
        # Initialiser l'interface
        if not interface.initialize():
            print("Impossible d'initialiser l'interface")
            return
        
        # Exécuter l'interface
        interface.run()
        
        # Libérer les ressources
        interface.release()
        
    elif choice == '2':
        # Initialiser l'interface
        if not interface.initialize():
            print("Impossible d'initialiser l'interface")
            return
        
        # Demander les paramètres
        print("\nConfiguration des paramètres de détection:")
        
        # Méthode de flou
        print("Méthode de flou:")
        print("1. Gaussien")
        print("2. Bilatéral")
        blur_choice = input("Votre choix (1-2, défaut: 1): ")
        blur_method = "bilateral" if blur_choice == "2" else "gaussian"
        
        # Méthode d'amélioration du contraste
        print("\nMéthode d'amélioration du contraste:")
        print("1. CLAHE (Contrast Limited Adaptive Histogram Equalization)")
        print("2. Égalisation d'histogramme standard")
        print("3. Étirement d'histogramme")
        contrast_choice = input("Votre choix (1-3, défaut: 1): ")
        
        if contrast_choice == "2":
            contrast_method = "equalization"
        elif contrast_choice == "3":
            contrast_method = "stretching"
        else:
            contrast_method = "clahe"
        
        # Méthode de détection des bords
        print("\nMéthode de détection des bords:")
        print("1. Canny")
        print("2. Sobel")
        print("3. Laplacian")
        edge_choice = input("Votre choix (1-3, défaut: 1): ")
        
        if edge_choice == "2":
            edge_method = "sobel"
        elif edge_choice == "3":
            edge_method = "laplacian"
        else:
            edge_method = "canny"
        
        # Opération morphologique
        print("\nOpération morphologique:")
        print("1. Fermeture (close)")
        print("2. Ouverture (open)")
        print("3. Dilatation (dilate)")
        print("4. Érosion (erode)")
        morph_choice = input("Votre choix (1-4, défaut: 1): ")
        
        if morph_choice == "2":
            morph_operation = "open"
        elif morph_choice == "3":
            morph_operation = "dilate"
        elif morph_choice == "4":
            morph_operation = "erode"
        else:
            morph_operation = "close"
        
        # Taille minimale des contours
        min_area = input("\nTaille minimale des contours (défaut: 100): ")
        try:
            min_area = int(min_area)
        except:
            min_area = 100
        
        # Créer le dictionnaire de paramètres
        params = {
            "blur_method": blur_method,
            "contrast_method": contrast_method,
            "edge_method": edge_method,
            "morph_operation": morph_operation,
            "min_contour_area": min_area
        }
        
        print("\nParamètres configurés:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        
        # Exécuter l'interface avec les paramètres
        interface.run(params=params)
        
        # Libérer les ressources
        interface.release()
        
    elif choice == '3':
        print("Programme terminé.")
        
    else:
        print("Option non valide.")


if __name__ == "__main__":
    main()