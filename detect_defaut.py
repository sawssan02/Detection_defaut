"""
Comparaison d'images pour détection de défauts - Tâche 3
Projet: Contrôle qualité basé sur la vision par ordinateur pour la détection des défauts de bouteilles

Ce script permet de:
1. Capturer ou charger une image de référence (bouteille parfaite)
2. Comparer les nouvelles images avec cette référence pour détecter des défauts
3. Exécuter la détection en temps réel
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime
from enum import Enum

# Importer les modules des tâches précédentes (si disponibles)
try:
    from camera_setup import CameraManager
except ImportError:
    print("Module camera_setup non trouvé. Utilisation des fonctions de base OpenCV.")
    CameraManager = None

class DefectType(Enum):
    """Types de défauts possibles sur les bouteilles"""
    UNKNOWN = 0
    SCRATCH = 1  # Rayure
    CRACK = 2    # Fissure
    BUBBLE = 3   # Bulle d'air
    DEFORMATION = 4  # Déformation
    CONTAMINATION = 5  # Contamination/tache
    COLOR_DEFECT = 6  # Défaut de couleur

class ReferenceComparator:
    """Classe pour comparer des images avec une référence"""
    
    def __init__(self):
        """Initialise le comparateur"""
        self.reference_image = None
        self.reference_gray = None
        self.output_dir = "defect_results"
        
        # Paramètres
        self.subtraction_threshold = 30
        self.min_defect_area = 100
        self.max_defect_area = 10000
        
        # Créer le dossier de sortie
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def load_reference_image(self, image_path):
        """Charge une image de référence depuis un fichier"""
        try:
            self.reference_image = cv2.imread(image_path)
            if self.reference_image is None:
                print(f"Erreur: Impossible de charger l'image: {image_path}")
                return False
            
            # Prétraiter l'image de référence
            self.reference_gray = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2GRAY)
            self.reference_gray = cv2.GaussianBlur(self.reference_gray, (5, 5), 0)
            
            print(f"Image de référence chargée: {image_path}")
            return True
        
        except Exception as e:
            print(f"Erreur lors du chargement de l'image: {str(e)}")
            return False
    
    def capture_reference_image(self, camera):
        """Capture une image de référence depuis la caméra"""
        try:
            print("Préparation pour capturer une image de référence...")
            print("Assurez-vous qu'une bouteille sans défaut est bien positionnée")
            input("Appuyez sur Entrée pour capturer...")
            
            # Capturer l'image
            if isinstance(camera, cv2.VideoCapture):
                ret, frame = camera.read()
                if not ret:
                    print("Erreur lors de la capture")
                    return False
            else:
                # Pour CameraManager
                frame = camera.capture_single_frame()
                if frame is None:
                    print("Erreur lors de la capture")
                    return False
            
            # Utiliser l'image capturée comme référence
            self.reference_image = frame.copy()
            self.reference_gray = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2GRAY)
            self.reference_gray = cv2.GaussianBlur(self.reference_gray, (5, 5), 0)
            
            # Sauvegarder l'image de référence
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ref_path = f"{self.output_dir}/reference_{timestamp}.jpg"
            cv2.imwrite(ref_path, self.reference_image)
            
            print(f"Image de référence capturée et sauvegardée: {ref_path}")
            return True
            
        except Exception as e:
            print(f"Erreur lors de la capture: {str(e)}")
            return False
    
    def compare_with_reference(self, image, threshold=None):
        """
        Compare une image avec la référence pour détecter des défauts
        
        Args:
            image: Image à comparer
            threshold: Seuil de différence (None pour utiliser la valeur par défaut)
            
        Returns:
            dict: Résultats de la détection
        """
        if self.reference_image is None or self.reference_gray is None:
            print("Erreur: Aucune image de référence disponible")
            return {"defects": [], "defect_image": image.copy()}
        
        if threshold is None:
            threshold = self.subtraction_threshold
        
        # Vérifier que les dimensions correspondent
        if image.shape != self.reference_image.shape:
            image = cv2.resize(image, (self.reference_image.shape[1], self.reference_image.shape[0]))
        
        # Convertir en niveaux de gris
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Calculer la différence absolue
        diff = cv2.absdiff(gray, self.reference_gray)
        
        # Appliquer un seuillage pour isoler les différences significatives
        _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        # Opérations morphologiques pour éliminer le bruit
        kernel = np.ones((5, 5), np.uint8)
        thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel)
        thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)
        
        # Trouver les contours des défauts
        contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filtrer les contours par taille
        defects = []
        defect_image = image.copy()
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            
            # Ignorer les contours trop petits ou trop grands
            if area < self.min_defect_area or (self.max_defect_area > 0 and area > self.max_defect_area):
                continue
            
            # Calculer les caractéristiques du défaut
            x, y, w, h = cv2.boundingRect(contour)
            
            # Extraire la région d'intérêt (ROI)
            roi = gray[y:y+h, x:x+w]
            
            # Déterminer le type de défaut
            defect_type = self._classify_defect(contour, roi, area)
            
            # Calculer un score de confiance basé sur la différence
            diff_roi = diff[y:y+h, x:x+w]
            mean_diff = np.mean(diff_roi)
            confidence = min(mean_diff / threshold, 1.0)
            
            # Créer un dictionnaire pour ce défaut
            defect = {
                "id": i,
                "contour": contour,
                "area": area,
                "bounding_box": (x, y, w, h),
                "type": defect_type,
                "confidence": confidence
            }
            
            defects.append(defect)
            
            # Dessiner le contour et l'information sur l'image
            color = self._get_color_for_defect_type(defect_type)
            cv2.drawContours(defect_image, [contour], -1, color, 2)
            cv2.rectangle(defect_image, (x, y), (x+w, y+h), color, 1)
            cv2.putText(defect_image, f"{defect_type.name}: {confidence:.2f}", 
                       (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Créer une image colorée pour visualiser les différences
        diff_color = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
        
        return {
            "defects": defects,
            "defect_image": defect_image,
            "diff_image": diff_color,
            "thresholded": thresholded,
            "diff": diff
        }
    
    def evaluate_quality(self, detection_results):
        """
        Évalue la qualité globale de la bouteille à partir des résultats de détection
        
        Args:
            detection_results: Résultats de la détection de défauts
            
        Returns:
            dict: Évaluation de la qualité
        """
        defects = detection_results.get("defects", [])
        
        # Si aucun défaut n'est détecté, la qualité est parfaite
        if not defects:
            return {
                "quality_score": 1.0,
                "defect_count": 0,
                "decision": "PASS",
                "description": "Aucun défaut détecté"
            }
        
        # Compter les défauts par type
        defect_types = {}
        for defect in defects:
            defect_type = defect["type"]
            if defect_type.name not in defect_types:
                defect_types[defect_type.name] = 1
            else:
                defect_types[defect_type.name] += 1
        
        # Calculer un score de qualité global (0-1)
        # Plus le score est proche de 1, plus la qualité est bonne
        total_confidence = sum(defect["confidence"] for defect in defects)
        quality_score = max(0, 1 - (total_confidence / len(defects) / 2))
        
        # Décider si la bouteille passe le contrôle qualité
        # Seuil arbitraire: qualité > 0.7 et pas de défauts critiques
        decision = "PASS"
        description = "Qualité acceptable"
        
        if quality_score < 0.7:
            decision = "FAIL"
            description = "Qualité insuffisante"
        
        # Vérifier les défauts critiques
        has_critical_defect = False
        for defect in defects:
            if (defect["type"] == DefectType.CRACK and defect["confidence"] > 0.7) or \
               (defect["type"] == DefectType.DEFORMATION and defect["confidence"] > 0.8):
                has_critical_defect = True
                break
        
        if has_critical_defect:
            decision = "FAIL"
            description = "Défaut critique détecté"
        
        return {
            "quality_score": quality_score,
            "defect_count": len(defects),
            "defect_types": defect_types,
            "decision": decision,
            "description": description
        }
    
    def process_live_feed(self, camera_source, threshold=None):
        """
        Traite le flux vidéo en direct pour détecter les défauts
        
        Args:
            camera_source: Source vidéo (cv2.VideoCapture ou CameraManager)
            threshold: Seuil pour la détection
            
        Returns:
            bool: True si le traitement s'est terminé normalement
        """
        # Vérifier si nous avons une image de référence
        if self.reference_image is None:
            print("Erreur: Aucune image de référence disponible")
            print("Capturez d'abord une image de référence")
            return False
        
        # Configurer la caméra
        if isinstance(camera_source, cv2.VideoCapture):
            cap = camera_source
        else:
            # Pour CameraManager
            cap = camera_source.camera
        
        if not cap.isOpened():
            print("Erreur: La caméra n'est pas disponible")
            return False
        
        # Créer une fenêtre pour l'affichage
        window_name = "Détection de défauts en temps réel"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # Variables pour le calcul des FPS
        frame_count = 0
        fps = 0
        fps_start_time = time.time()
        
        # Statistiques
        total_bottles = 0
        defective_bottles = 0
        last_save_time = 0
        
        print("Traitement du flux vidéo en direct...")
        print("Appuyez sur 'q' pour quitter, 's' pour sauvegarder, 'r' pour nouvelle référence")
        
        while True:
            # Capturer une image
            if isinstance(camera_source, cv2.VideoCapture):
                ret, frame = cap.read()
                if not ret:
                    print("Erreur lors de la capture d'image")
                    break
            else:
                # Pour CameraManager
                frame = camera_source.capture_single_frame()
                if frame is None:
                    print("Erreur lors de la capture d'image")
                    break
            
            # Détecter les défauts
            detection_results = self.compare_with_reference(frame, threshold)
            
            # Évaluer la qualité
            quality = self.evaluate_quality(detection_results)
            
            # Créer une image d'affichage
            display_image = detection_results["defect_image"].copy()
            
            # Ajouter un panneau d'information en bas
            h, w = display_image.shape[:2]
            info_height = 60
            info_panel = np.zeros((info_height, w, 3), dtype=np.uint8)
            display_image = np.vstack([display_image, info_panel])
            
            # Afficher les statistiques
            defect_count = len(detection_results["defects"])
            cv2.putText(display_image, f"Défauts: {defect_count}", (10, h + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_image, f"Qualité: {quality['quality_score']:.2f}", (10, h + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Afficher la décision (PASS/FAIL) avec couleur
            decision_color = (0, 255, 0) if quality['decision'] == "PASS" else (0, 0, 255)
            cv2.putText(display_image, f"Décision: {quality['decision']}", (w - 200, h + 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, decision_color, 2)
            
            # Calculer et afficher les FPS
            frame_count += 1
            elapsed_time = time.time() - fps_start_time
            if elapsed_time >= 1.0:
                fps = frame_count / elapsed_time
                frame_count = 0
                fps_start_time = time.time()
            
            cv2.putText(display_image, f"FPS: {fps:.1f}", (w - 120, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Afficher l'image
            cv2.imshow(window_name, display_image)
            
            # Afficher la différence dans une fenêtre séparée
            cv2.imshow("Différence", detection_results["diff_image"])
            
            # Mettre à jour les statistiques
            total_bottles += 1
            if quality['decision'] == "FAIL":
                defective_bottles += 1
            
            # Sauvegarder automatiquement les défauts
            current_time = time.time()
            if quality['decision'] == "FAIL" and (current_time - last_save_time) > 3.0:
                # Sauvegarder l'image avec défauts
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                defect_path = f"{self.output_dir}/defect_{timestamp}.jpg"
                cv2.imwrite(defect_path, frame)
                
                # Sauvegarder l'image avec visualisation des défauts
                viz_path = f"{self.output_dir}/defect_{timestamp}_viz.jpg"
                cv2.imwrite(viz_path, detection_results["defect_image"])
                
                print(f"Défaut détecté et sauvegardé: {defect_path}")
                last_save_time = current_time
            
            # Gestion des touches
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Sauvegarder manuellement
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                manual_path = f"{self.output_dir}/manual_{timestamp}.jpg"
                cv2.imwrite(manual_path, frame)
                
                viz_path = f"{self.output_dir}/manual_{timestamp}_viz.jpg"
                cv2.imwrite(viz_path, detection_results["defect_image"])
                
                print(f"Images sauvegardées manuellement: {manual_path}")
            elif key == ord('r'):
                # Capturer une nouvelle image de référence
                success = self.capture_reference_image(camera_source)
                if success:
                    print("Nouvelle image de référence capturée")
        
        # Afficher les statistiques finales
        defect_rate = (defective_bottles / total_bottles) * 100 if total_bottles > 0 else 0
        print(f"\nStatistiques finales:")
        print(f"Total de bouteilles analysées: {total_bottles}")
        print(f"Bouteilles défectueuses: {defective_bottles} ({defect_rate:.1f}%)")
        
        # Fermer les fenêtres
        cv2.destroyAllWindows()
        
        return True
    
    def _classify_defect(self, contour, roi, area):
        """Classifie le type de défaut en fonction de ses caractéristiques"""
        # Extraire des caractéristiques de forme
        perimeter = cv2.arcLength(contour, True)
        compactness = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
        
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 0
        
        # Extraire des caractéristiques d'intensité
        if roi is not None and roi.size > 0:
            mean_intensity = np.mean(roi)
            std_intensity = np.std(roi)
        else:
            mean_intensity = 0
            std_intensity = 0
        
        # Classification heuristique basée sur les caractéristiques
        
        # Rayures (généralement longues et fines)
        if aspect_ratio > 4 or aspect_ratio < 0.25:
            return DefectType.SCRATCH
        
        # Fissures (formes irrégulières, compacité faible)
        if compactness < 0.3 and perimeter > 100:
            return DefectType.CRACK
        
        # Bulles (formes circulaires, compacité élevée)
        if compactness > 0.7:
            return DefectType.BUBBLE
        
        # Déformations (grandes zones)
        if area > 2000:
            return DefectType.DEFORMATION
        
        # Contamination (forte variation d'intensité)
        if std_intensity > 50:
            return DefectType.CONTAMINATION
        
        # Défauts de couleur (intensité moyenne différente)
        if mean_intensity < 50 or mean_intensity > 200:
            return DefectType.COLOR_DEFECT
        
        # Par défaut, type inconnu
        return DefectType.UNKNOWN
    
    def _get_color_for_defect_type(self, defect_type):
        """Retourne une couleur (BGR) pour le type de défaut"""
        if defect_type == DefectType.UNKNOWN:
            return (180, 180, 180)  # Gris
        elif defect_type == DefectType.SCRATCH:
            return (255, 128, 0)    # Bleu clair
        elif defect_type == DefectType.CRACK:
            return (0, 0, 255)      # Rouge
        elif defect_type == DefectType.BUBBLE:
            return (0, 255, 255)    # Jaune
        elif defect_type == DefectType.DEFORMATION:
            return (128, 0, 255)    # Violet
        elif defect_type == DefectType.CONTAMINATION:
            return (0, 128, 255)    # Orange
        elif defect_type == DefectType.COLOR_DEFECT:
            return (0, 255, 0)      # Vert
        else:
            return (200, 200, 200)  # Gris clair

def main():
    """Fonction principale"""
    print("=== DÉTECTION DE DÉFAUTS PAR COMPARAISON D'IMAGES ===")
    
    # Créer le comparateur
    comparator = ReferenceComparator()
    
    # Menu
    while True:
        print("\nOptions:")
        print("1. Charger une image de référence à partir d'un fichier")
        print("2. Capturer une image de référence depuis la caméra")
        print("3. Comparer une image avec la référence")
        print("4. Démarrer la détection en temps réel")
        print("5. Quitter")
        
        choice = input("\nEntrez votre choix (1-5): ")
        
        if choice == '1':
            # Charger une image de référence
            image_path = input("Entrez le chemin de l'image de référence: ")
            comparator.load_reference_image(image_path)
            
        elif choice == '2':
            # Capturer une image de référence
            try:
                # Essayer d'utiliser CameraManager si disponible
                if CameraManager is not None:
                    camera = CameraManager()
                    camera.initialize_camera()
                    comparator.capture_reference_image(camera)
                    camera.release()
                else:
                    # Sinon, utiliser OpenCV directement
                    cap = cv2.VideoCapture(0)
                    comparator.capture_reference_image(cap)
                    cap.release()
                    
            except Exception as e:
                print(f"Erreur: {str(e)}")
                print("Essai avec l'interface OpenCV de base...")
                
                # Fallback sur OpenCV de base
                cap = cv2.VideoCapture(0)
                comparator.capture_reference_image(cap)
                cap.release()
            
        elif choice == '3':
            # Comparer une image avec la référence
            if comparator.reference_image is None:
                print("Erreur: Aucune image de référence disponible")
                continue
                
            image_path = input("Entrez le chemin de l'image à comparer: ")
            
            try:
                image = cv2.imread(image_path)
                if image is None:
                    print(f"Erreur: Impossible de charger l'image: {image_path}")
                    continue
                
                # Comparer l'image avec la référence
                results = comparator.compare_with_reference(image)
                
                # Évaluer la qualité
                quality = comparator.evaluate_quality(results)
                
                # Afficher les résultats
                print("\nRésultats de la comparaison:")
                print(f"Nombre de défauts détectés: {len(results['defects'])}")
                print(f"Score de qualité: {quality['quality_score']:.3f}")
                print(f"Décision: {quality['decision']}")
                print(f"Description: {quality['description']}")
                
                # Afficher les défauts par type
                if results["defects"]:
                    print("\nTypes de défauts détectés:")
                    for defect_type, count in quality.get("defect_types", {}).items():
                        print(f"  {defect_type}: {count}")
                
                # Afficher les images
                cv2.imshow("Image originale", image)
                cv2.imshow("Défauts détectés", results["defect_image"])
                cv2.imshow("Différence", results["diff_image"])
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                
                # Proposition de sauvegarde
                save = input("Sauvegarder les résultats? (o/n): ")
                if save.lower() == 'o':
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    # Sauvegarder l'image avec les défauts
                    viz_path = f"{comparator.output_dir}/comparison_{timestamp}_defects.jpg"
                    cv2.imwrite(viz_path, results["defect_image"])
                    # Sauvegarder l'image de différence
                    diff_path = f"{comparator.output_dir}/comparison_{timestamp}_diff.jpg"
                    cv2.imwrite(diff_path, results["diff_image"])
                    print(f"Résultats sauvegardés: {viz_path}")
                
            except Exception as e:
                print(f"Erreur: {str(e)}")
            
        elif choice == '4':
            # Démarrer la détection en temps réel
            if comparator.reference_image is None:
                print("Erreur: Aucune image de référence disponible")
                print("Veuillez d'abord charger ou capturer une image de référence")
                continue
                
            try:
                # Essayer d'utiliser CameraManager si disponible
                if CameraManager is not None:
                    camera = CameraManager()
                    camera.initialize_camera()
                    comparator.process_live_feed(camera)
                    camera.release()
                else:
                    # Sinon, utiliser OpenCV directement
                    cap = cv2.VideoCapture(0)
                    comparator.process_live_feed(cap)
                    cap.release()
                    
            except Exception as e:
                print(f"Erreur: {str(e)}")
                print("Essai avec l'interface OpenCV de base...")
                
                # Fallback sur OpenCV de base
                cap = cv2.VideoCapture(0)
                comparator.process_live_feed(cap)
                cap.release()
            
        elif choice == '5':
            print("Programme terminé.")
            break
            
        else:
            print("Option non valide. Veuillez réessayer.")

if __name__ == "__main__":
    main()