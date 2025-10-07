"""
Prétraitement des images et extraction des caractéristiques - Tâche 2
Projet: Contrôle qualité basé sur la vision par ordinateur pour la détection des défauts de bouteilles

Ce script permet de:
1. Convertir les images en niveaux de gris
2. Appliquer des techniques de filtrage (flou, histogramme, etc.)
3. Appliquer des algorithmes pour détecter les contours, les bords ou les différences
4. Extraire des caractéristiques pertinentes pour détecter les défauts
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt

class ImagePreprocessor:
    def __init__(self):
        """Initialise le préprocesseur d'images"""
        # Paramètres par défaut pour les différents algorithmes
        self.blur_kernel_size = (5, 5)
        self.canny_threshold1 = 50
        self.canny_threshold2 = 150
        self.clahe_clip_limit = 2.0
        self.clahe_grid_size = (8, 8)
        
        # Créer le dossier pour les images traitées
        self.output_dir = "processed_images"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def grayscale_conversion(self, image):
        """
        Convertit l'image en niveaux de gris
        
        Args:
            image: Image BGR d'entrée
            
        Returns:
            Image en niveaux de gris
        """
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    def apply_gaussian_blur(self, image, kernel_size=None):
        """
        Applique un flou gaussien pour réduire le bruit
        
        Args:
            image: Image d'entrée
            kernel_size: Taille du noyau (tuple)
            
        Returns:
            Image floutée
        """
        if kernel_size is None:
            kernel_size = self.blur_kernel_size
            
        return cv2.GaussianBlur(image, kernel_size, 0)
    
    def apply_bilateral_filter(self, image, d=9, sigma_color=75, sigma_space=75):
        """
        Applique un filtre bilatéral pour réduire le bruit tout en préservant les bords
        
        Args:
            image: Image d'entrée
            d: Diamètre de chaque pixel voisin
            sigma_color: Filtre sigma dans l'espace colorimétrique
            sigma_space: Filtre sigma dans l'espace coordonné
            
        Returns:
            Image filtrée
        """
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    def enhance_contrast(self, image, method="clahe"):
        """
        Améliore le contraste de l'image
        
        Args:
            image: Image en niveaux de gris
            method: Méthode d'amélioration ("clahe", "equalization", "stretching")
            
        Returns:
            Image avec contraste amélioré
        """
        if method == "clahe":
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit, 
                tileGridSize=self.clahe_grid_size
            )
            return clahe.apply(image)
        
        elif method == "equalization":
            # Égalisation d'histogramme standard
            return cv2.equalizeHist(image)
            
        elif method == "stretching":
            # Étirement d'histogramme (normalisation)
            min_val = np.min(image)
            max_val = np.max(image)
            if max_val > min_val:
                normalized = 255 * ((image - min_val) / (max_val - min_val))
                return normalized.astype(np.uint8)
            return image
            
        else:
            return image
    
    def detect_edges(self, image, method="canny", threshold1=None, threshold2=None):
        """
        Détecte les bords dans l'image
        
        Args:
            image: Image en niveaux de gris
            method: Méthode de détection ("canny", "sobel", "laplacian")
            threshold1, threshold2: Seuils pour Canny
            
        Returns:
            Image des bords détectés
        """
        if threshold1 is None:
            threshold1 = self.canny_threshold1
        if threshold2 is None:
            threshold2 = self.canny_threshold2
            
        if method == "canny":
            return cv2.Canny(image, threshold1, threshold2)
            
        elif method == "sobel":
            # Gradients Sobel en X et Y
            sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            
            # Magnitude du gradient
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            
            # Normaliser entre 0 et 255
            magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            
            # Appliquer un seuil
            _, binary = cv2.threshold(magnitude, threshold1, 255, cv2.THRESH_BINARY)
            return binary
            
        elif method == "laplacian":
            laplacian = cv2.Laplacian(image, cv2.CV_64F)
            
            # Convertir en valeur absolue et normaliser
            laplacian = np.uint8(np.absolute(laplacian))
            
            # Appliquer un seuil
            _, binary = cv2.threshold(laplacian, threshold1, 255, cv2.THRESH_BINARY)
            return binary
            
        else:
            return cv2.Canny(image, threshold1, threshold2)
    
    def apply_morphological_operations(self, image, operation="close", kernel_size=5):
        """
        Applique des opérations morphologiques pour améliorer les contours
        
        Args:
            image: Image binaire d'entrée
            operation: Type d'opération ("open", "close", "dilate", "erode")
            kernel_size: Taille du noyau
            
        Returns:
            Image après application des opérations morphologiques
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        if operation == "open":
            # Ouverture: érosion suivie d'une dilatation (élimine les petits objets)
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            
        elif operation == "close":
            # Fermeture: dilatation suivie d'une érosion (remplit les petits trous)
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
            
        elif operation == "dilate":
            # Dilatation: agrandit les zones blanches
            return cv2.dilate(image, kernel, iterations=1)
            
        elif operation == "erode":
            # Érosion: réduit les zones blanches
            return cv2.erode(image, kernel, iterations=1)
            
        else:
            return image
    
    def find_contours(self, edge_image, min_area=100, max_area=None):
        """
        Trouve et filtre les contours dans l'image des bords
        
        Args:
            edge_image: Image des bords (binaire)
            min_area: Aire minimale des contours à conserver
            max_area: Aire maximale des contours à conserver
            
        Returns:
            contours: Liste des contours filtrés
            hierarchy: Hiérarchie des contours
        """
        # Trouver les contours
        contours, hierarchy = cv2.findContours(edge_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filtrer les contours par taille
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area and (max_area is None or area <= max_area):
                filtered_contours.append(contour)
        
        return filtered_contours, hierarchy
    
    def extract_shape_features(self, contour):
        """
        Extrait des caractéristiques liées à la forme d'un contour
        
        Args:
            contour: Un contour
            
        Returns:
            dict: Dictionnaire des caractéristiques de forme
        """
        features = {}
        
        # Aire
        area = cv2.contourArea(contour)
        features["area"] = area
        
        # Périmètre
        perimeter = cv2.arcLength(contour, True)
        features["perimeter"] = perimeter
        
        # Compacité (circularité) = 4*pi*area / perimeter^2
        if perimeter > 0:
            compactness = (4 * np.pi * area) / (perimeter * perimeter)
            features["compactness"] = compactness
        else:
            features["compactness"] = 0
        
        # Rectangle englobant
        x, y, w, h = cv2.boundingRect(contour)
        features["bounding_rect"] = (x, y, w, h)
        features["aspect_ratio"] = w / h if h > 0 else 0
        
        # Cercle minimum englobant
        (x, y), radius = cv2.minEnclosingCircle(contour)
        features["min_circle"] = ((x, y), radius)
        
        # Rapport de forme = min(hauteur, largeur) / max(hauteur, largeur)
        features["form_factor"] = min(w, h) / max(w, h) if max(w, h) > 0 else 0
        
        # Excentricité (à partir des moments)
        moments = cv2.moments(contour)
        if moments['m00'] != 0:
            features["center_x"] = moments['m10'] / moments['m00']
            features["center_y"] = moments['m01'] / moments['m00']
        else:
            features["center_x"] = 0
            features["center_y"] = 0
        
        # Orientation principale
        if area > 0:
            try:
                (_, _), (MA, ma), angle = cv2.fitEllipse(contour)
                features["major_axis"] = MA
                features["minor_axis"] = ma
                features["orientation"] = angle
                features["eccentricity"] = np.sqrt(1 - ((ma * ma) / (MA * MA))) if MA > 0 else 0
            except:
                features["major_axis"] = 0
                features["minor_axis"] = 0
                features["orientation"] = 0
                features["eccentricity"] = 0
        
        return features
    
    def extract_intensity_features(self, image, contour):
        """
        Extrait des caractéristiques d'intensité à l'intérieur d'un contour
        
        Args:
            image: Image originale en niveaux de gris
            contour: Contour délimitant la région d'intérêt
            
        Returns:
            dict: Dictionnaire des caractéristiques d'intensité
        """
        features = {}
        
        # Créer un masque pour la région d'intérêt
        mask = np.zeros(image.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)
        
        # Appliquer le masque
        roi = cv2.bitwise_and(image, image, mask=mask)
        
        # Extraire uniquement les pixels non nuls (à l'intérieur du contour)
        roi_pixels = roi[mask == 255]
        
        if len(roi_pixels) > 0:
            # Statistiques d'intensité
            features["mean"] = np.mean(roi_pixels)
            features["std_dev"] = np.std(roi_pixels)
            features["min"] = np.min(roi_pixels)
            features["max"] = np.max(roi_pixels)
            
            # Calculer l'histogramme
            hist = cv2.calcHist([roi_pixels], [0], None, [256], [0, 256])
            hist = hist.flatten() / len(roi_pixels)  # Normaliser
            
            # Caractéristiques basées sur l'histogramme
            features["median"] = np.median(roi_pixels)
            features["mode"] = np.argmax(hist)
            features["skewness"] = np.sum(((roi_pixels - features["mean"]) / features["std_dev"])**3) / len(roi_pixels) if features["std_dev"] > 0 else 0
            features["kurtosis"] = np.sum(((roi_pixels - features["mean"]) / features["std_dev"])**4) / len(roi_pixels) if features["std_dev"] > 0 else 0
            
            # Entropie
            histogram = hist[hist > 0]  # Éviter log(0)
            features["entropy"] = -np.sum(histogram * np.log2(histogram))
        else:
            # Valeurs par défaut si le contour est vide
            features["mean"] = 0
            features["std_dev"] = 0
            features["min"] = 0
            features["max"] = 0
            features["median"] = 0
            features["mode"] = 0
            features["skewness"] = 0
            features["kurtosis"] = 0
            features["entropy"] = 0
        
        return features
    
    def extract_texture_features(self, image, contour):
        """
        Extrait des caractéristiques de texture à l'intérieur d'un contour
        
        Args:
            image: Image originale en niveaux de gris
            contour: Contour délimitant la région d'intérêt
            
        Returns:
            dict: Dictionnaire des caractéristiques de texture
        """
        features = {}
        
        # Créer un masque pour la région d'intérêt
        mask = np.zeros(image.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)
        
        # Déterminer le rectangle englobant
        x, y, w, h = cv2.boundingRect(contour)
        
        # Vérifier si le contour est suffisamment grand
        if w < 3 or h < 3:
            # Contour trop petit pour les calculs de texture
            features["contrast"] = 0
            features["correlation"] = 0
            features["energy"] = 0
            features["homogeneity"] = 0
            features["dissimilarity"] = 0
            return features
        
        # Région d'intérêt (ROI) dans l'image
        roi = image[y:y+h, x:x+w]
        roi_mask = mask[y:y+h, x:x+w]
        
        # Appliquer le masque
        masked_roi = cv2.bitwise_and(roi, roi, mask=roi_mask)
        
        # Calculer les caractéristiques de texture GLCM (Gray-Level Co-occurrence Matrix)
        # Pour une approche simplifiée, utilisons des descripteurs statistiques
        
        # Gradient (Sobel)
        sobelx = cv2.Sobel(masked_roi, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(masked_roi, cv2.CV_64F, 0, 1, ksize=3)
        
        # Magnitude du gradient
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        # Appliquer le masque au gradient
        gradient_magnitude = gradient_magnitude * (roi_mask > 0)
        
        # Caractéristiques basées sur le gradient
        non_zero_pixels = roi_mask > 0
        non_zero_count = np.sum(non_zero_pixels)
        
        if non_zero_count > 0:
            features["gradient_mean"] = np.sum(gradient_magnitude) / non_zero_count
            
            # Variabilité du gradient (approximation de la texture)
            if features["gradient_mean"] > 0:
                gradient_variance = np.sum((gradient_magnitude - features["gradient_mean"])**2 * (roi_mask > 0)) / non_zero_count
                features["gradient_std"] = np.sqrt(gradient_variance)
            else:
                features["gradient_std"] = 0
            
            # Approximation des caractéristiques GLCM
            features["contrast"] = np.sum(gradient_magnitude**2 * (roi_mask > 0)) / non_zero_count
            features["homogeneity"] = np.sum(1 / (1 + gradient_magnitude) * (roi_mask > 0)) / non_zero_count
            features["energy"] = np.sum((masked_roi / 255)**2 * (roi_mask > 0)) / non_zero_count if np.max(masked_roi) > 0 else 0
            
            # Dissimilarité (approximation)
            features["dissimilarity"] = np.sum(gradient_magnitude * (roi_mask > 0)) / non_zero_count
            
            # Corrélation (approximation)
            if features["gradient_std"] > 0:
                dx_mean = np.sum(sobelx * (roi_mask > 0)) / non_zero_count
                dy_mean = np.sum(sobely * (roi_mask > 0)) / non_zero_count
                dx_std = np.sqrt(np.sum((sobelx - dx_mean)**2 * (roi_mask > 0)) / non_zero_count)
                dy_std = np.sqrt(np.sum((sobely - dy_mean)**2 * (roi_mask > 0)) / non_zero_count)
                
                if dx_std > 0 and dy_std > 0:
                    correlation = np.sum(((sobelx - dx_mean) * (sobely - dy_mean) * (roi_mask > 0)) / (dx_std * dy_std)) / non_zero_count
                    features["correlation"] = correlation
                else:
                    features["correlation"] = 0
            else:
                features["correlation"] = 0
        else:
            features["gradient_mean"] = 0
            features["gradient_std"] = 0
            features["contrast"] = 0
            features["homogeneity"] = 0
            features["energy"] = 0
            features["dissimilarity"] = 0
            features["correlation"] = 0
        
        return features
    
    def calculate_defect_likelihood(self, shape_features, intensity_features, texture_features):
        """
        Calcule une estimation de la probabilité de défaut basée sur les caractéristiques extraites
        Cette fonction est une heuristique de base et devrait être remplacée par un modèle entraîné.
        
        Args:
            shape_features: Caractéristiques de forme
            intensity_features: Caractéristiques d'intensité
            texture_features: Caractéristiques de texture
            
        Returns:
            float: Score entre 0 et 1 indiquant la probabilité de défaut
        """
        score = 0.0
        weight_sum = 0.0
        
        # Facteurs basés sur la forme
        if "compactness" in shape_features:
            # Les défauts ont souvent une compacité faible (formes irrégulières)
            circularity_factor = 1.0 - shape_features["compactness"]
            score += 0.3 * circularity_factor
            weight_sum += 0.3
        
        if "form_factor" in shape_features:
            # Les défauts ont souvent un rapport de forme éloigné de 1
            form_factor = abs(1.0 - shape_features["form_factor"])
            score += 0.2 * form_factor
            weight_sum += 0.2
        
        # Facteurs basés sur l'intensité
        if "std_dev" in intensity_features and "mean" in intensity_features:
            # Les défauts peuvent avoir une plus grande variation d'intensité
            if intensity_features["mean"] > 0:
                std_ratio = intensity_features["std_dev"] / intensity_features["mean"]
                score += 0.2 * min(std_ratio, 1.0)
                weight_sum += 0.2
        
        # Facteurs basés sur la texture
        if "contrast" in texture_features:
            # Les défauts ont souvent un contraste élevé
            contrast_factor = min(texture_features["contrast"] / 100.0, 1.0)
            score += 0.15 * contrast_factor
            weight_sum += 0.15
        
        if "homogeneity" in texture_features:
            # Les défauts ont souvent une homogénéité faible
            homogeneity_factor = 1.0 - texture_features["homogeneity"]
            score += 0.15 * homogeneity_factor
            weight_sum += 0.15
        
        # Normaliser le score
        if weight_sum > 0:
            score = score / weight_sum
        
        return score
    
    def preprocess_image(self, image, params=None):
        """
        Prétraite l'image pour extraire les caractéristiques
        
        Args:
            image: Image d'entrée (BGR)
            params: Dictionnaire de paramètres optionnels
            
        Returns:
            dict: Résultats du prétraitement, incluant les images à différentes étapes et les caractéristiques
        """
        if params is None:
            params = {}
        
        # Dictionnaire pour stocker les résultats
        results = {
            "original": image.copy(),
            "features": [],
            "defect_regions": []
        }
        
        # 1. Conversion en niveaux de gris
        gray = self.grayscale_conversion(image)
        results["gray"] = gray
        
        # 2. Application du flou pour réduire le bruit
        blur_method = params.get("blur_method", "gaussian")
        if blur_method == "bilateral":
            blurred = self.apply_bilateral_filter(gray)
        else:
            blurred = self.apply_gaussian_blur(gray)
        results["blurred"] = blurred
        
        # 3. Amélioration du contraste
        contrast_method = params.get("contrast_method", "clahe")
        enhanced = self.enhance_contrast(blurred, method=contrast_method)
        results["enhanced"] = enhanced
        
        # 4. Détection des bords
        edge_method = params.get("edge_method", "canny")
        edges = self.detect_edges(enhanced, method=edge_method)
        results["edges"] = edges
        
        # 5. Application d'opérations morphologiques
        morph_operation = params.get("morph_operation", "close")
        morph_kernel_size = params.get("morph_kernel_size", 5)
        morphed = self.apply_morphological_operations(
            edges, 
            operation=morph_operation,
            kernel_size=morph_kernel_size
        )
        results["morphed"] = morphed
        
        # 6. Trouver les contours
        min_contour_area = params.get("min_contour_area", 100)
        max_contour_area = params.get("max_contour_area", None)
        contours, _ = self.find_contours(
            morphed, 
            min_area=min_contour_area,
            max_area=max_contour_area
        )
        
        # Image avec les contours dessinés
        contour_image = image.copy()
        cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
        results["contours"] = contour_image
        
        # 7. Extraction des caractéristiques
        for i, contour in enumerate(contours):
            # Caractéristiques de forme
            shape_features = self.extract_shape_features(contour)
            
            # Caractéristiques d'intensité
            intensity_features = self.extract_intensity_features(gray, contour)
            
            # Caractéristiques de texture
            texture_features = self.extract_texture_features(gray, contour)
            
            # Calculer la probabilité de défaut
            defect_score = self.calculate_defect_likelihood(
                shape_features, 
                intensity_features, 
                texture_features
            )
            
            # Combiner toutes les caractéristiques
            all_features = {
                "contour_id": i,
                "shape": shape_features,
                "intensity": intensity_features,
                "texture": texture_features,
                "defect_score": defect_score
            }
            
            results["features"].append(all_features)
            
            # Enregistrer les régions avec un score de défaut élevé
            if defect_score > 0.5:  # Seuil arbitraire
                x, y, w, h = shape_features["bounding_rect"]
                results["defect_regions"].append({
                    "contour_id": i,
                    "bounding_box": (x, y, w, h),
                    "defect_score": defect_score
                })
        
        # Image avec mise en évidence des défauts potentiels
        defect_image = image.copy()
        for defect in results["defect_regions"]:
            contour_id = defect["contour_id"]
            score = defect["defect_score"]
            
            # Colorier le contour en fonction du score (vert à rouge)
            r = int(255 * score)
            g = int(255 * (1 - score))
            b = 0
            cv2.drawContours(defect_image, [contours[contour_id]], 0, (b, g, r), 2)
            
            # Afficher le score
            x, y, w, h = defect["bounding_box"]
            cv2.putText(
                defect_image, 
                f"{score:.2f}", 
                (x, y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (b, g, r), 
                2
            )
        
        results["defect_visualization"] = defect_image
        
        return results
    
    def save_preprocessing_results(self, results, base_filename=None):
        """
        Sauvegarde les résultats du prétraitement
        
        Args:
            results: Dictionnaire des résultats du prétraitement
            base_filename: Nom de base pour les fichiers (sans extension)
            
        Returns:
            dict: Chemins des fichiers sauvegardés
        """
        if base_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"preprocess_{timestamp}"
        
        # Créer le dossier si nécessaire
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # Dictionnaire pour stocker les chemins des fichiers
        saved_files = {}
        
        # Sauvegarder les images
        image_keys = ["original", "gray", "blurred", "enhanced", 
                      "edges", "morphed", "contours", "defect_visualization"]
        
        for key in image_keys:
            if key in results:
                filepath = f"{self.output_dir}/{base_filename}_{key}.jpg"
                cv2.imwrite(filepath, results[key])
                saved_files[key] = filepath
        
        # Sauvegarder les caractéristiques extraites dans un fichier texte
        if "features" in results:
            features_path = f"{self.output_dir}/{base_filename}_features.txt"
            with open(features_path, 'w') as f:
                f.write("=== CARACTÉRISTIQUES EXTRAITES ===\n\n")
                
                for i, feature_set in enumerate(results["features"]):
                    f.write(f"Contour #{i} (Score de défaut: {feature_set['defect_score']:.3f})\n")
                    f.write("-" * 50 + "\n")
                    
                    # Caractéristiques de forme
                    f.write("Caractéristiques de forme:\n")
                    shape_features = feature_set["shape"]
                    for k, v in shape_features.items():
                        if k not in ["bounding_rect", "min_circle"]:
                            f.write(f"  {k}: {v}\n")
                    
                    # Caractéristiques d'intensité
                    f.write("\nCaractéristiques d'intensité:\n")
                    intensity_features = feature_set["intensity"]
                    for k, v in intensity_features.items():
                        f.write(f"  {k}: {v}\n")
                    
                    # Caractéristiques de texture
                    f.write("\nCaractéristiques de texture:\n")
                    texture_features = feature_set["texture"]
                    for k, v in texture_features.items():
                        f.write(f"  {k}: {v}\n")
                    
                    f.write("\n\n")
                
                # Résumé des régions de défauts
                if "defect_regions" in results:
                    f.write("\n=== RÉGIONS DE DÉFAUTS POTENTIELS ===\n\n")
                    for i, defect in enumerate(results["defect_regions"]):
                        f.write(f"Défaut #{i}:\n")
                        f.write(f"  Score: {defect['defect_score']:.3f}\n")
                        f.write(f"  Position: {defect['bounding_box']}\n")
                        f.write("\n")
            
            saved_files["features"] = features_path
        
        # Créer une visualisation complète du pipeline
        if all(k in results for k in ["original", "gray", "blurred", "enhanced", "edges", "defect_visualization"]):
            # Redimensionner les images pour l'affichage
            height, width = results["original"].shape[:2]
            target_height = 300
            scale = target_height / height
            target_width = int(width * scale)
            
            # Redimensionner les images
            images = []
            for key in ["original", "gray", "blurred", "enhanced", "edges", "defect_visualization"]:
                img = results[key].copy()
                if key == "gray" or key == "blurred" or key == "enhanced" or key == "edges":
                    # Convertir en BGR pour l'affichage
                    if len(img.shape) == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                
                img = cv2.resize(img, (target_width, target_height))
                images.append(img)
            
            # Créer la visualisation en grille
            top_row = np.hstack(images[:3])  # original, gray, blurred
            bottom_row = np.hstack(images[3:])  # enhanced, edges, defect_visualization
            
            # Ajouter les titres
            titles_top = ["Original", "Niveaux de gris", "Flou appliqué"]
            titles_bottom = ["Contraste amélioré", "Détection de bords", "Défauts potentiels"]
            
            # Fonction pour ajouter un titre
            def add_title(img, title):
                h, w = img.shape[:2]
                title_img = np.ones((30, w, 3), dtype=np.uint8) * 255
                cv2.putText(title_img, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                return np.vstack([title_img, img])
            
            # Ajouter les titres
            for i in range(3):
                start_col = i * target_width
                end_col = (i + 1) * target_width
                cv2.putText(top_row, titles_top[i], (start_col + 10, 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(bottom_row, titles_bottom[i], (start_col + 10, 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Combiner les rangées
            grid_visualization = np.vstack([top_row, bottom_row])
            
            # Sauvegarder la visualisation
            viz_path = f"{self.output_dir}/{base_filename}_pipeline.jpg"
            cv2.imwrite(viz_path, grid_visualization)
            saved_files["pipeline"] = viz_path
        
        return saved_files
    
    def visualize_preprocessing_steps(self, results):
        """
        Crée une visualisation interactive des étapes de prétraitement
        
        Args:
            results: Dictionnaire des résultats du prétraitement
        """
        # Vérifier si matplotlib est disponible
        try:
            import matplotlib.pyplot as plt
            
            # Convertir les images BGR en RGB pour matplotlib
            def bgr_to_rgb(img):
                if len(img.shape) == 3 and img.shape[2] == 3:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img
            
            # Créer la figure
            plt.figure(figsize=(15, 10))
            
            # Ajouter les images
            image_keys = ["original", "gray", "blurred", "enhanced", 
                         "edges", "morphed", "contours", "defect_visualization"]
            
            titles = {
                "original": "Image originale",
                "gray": "Niveaux de gris",
                "blurred": "Image floutée",
                "enhanced": "Contraste amélioré",
                "edges": "Détection de bords",
                "morphed": "Opérations morphologiques",
                "contours": "Contours détectés",
                "defect_visualization": "Défauts potentiels"
            }
            
            valid_keys = [k for k in image_keys if k in results]
            n = len(valid_keys)
            
            if n == 0:
                print("Aucune image à afficher")
                return
            
            # Calculer la disposition de la grille
            cols = min(4, n)
            rows = (n + cols - 1) // cols
            
            for i, key in enumerate(valid_keys):
                plt.subplot(rows, cols, i + 1)
                
                img = results[key]
                if key != "gray" and key != "blurred" and key != "enhanced" and key != "edges" and key != "morphed":
                    img = bgr_to_rgb(img)
                
                if len(img.shape) == 2:
                    plt.imshow(img, cmap='gray')
                else:
                    plt.imshow(img)
                
                plt.title(titles.get(key, key))
                plt.axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("matplotlib n'est pas disponible. Impossible de créer la visualisation interactive.")
    
    def process_real_time_stream(self, camera_source, preview=True, save_results=False):
        """
        Traite un flux vidéo en temps réel
        
        Args:
            camera_source: Source de la caméra (objet cv2.VideoCapture ou CameraManager)
            preview: Afficher les images en temps réel
            save_results: Sauvegarder les résultats pour les images avec défauts
            
        Returns:
            bool: True si le traitement s'est terminé normalement, False sinon
        """
        # Vérifier si camera_source est un objet CameraManager
        if hasattr(camera_source, 'camera'):
            cap = camera_source.camera
        else:
            cap = camera_source
        
        if not cap.isOpened():
            print("Erreur: La caméra n'est pas ouverte")
            return False
        
        print("Traitement du flux vidéo en temps réel...")
        print("Appuyez sur 'q' pour quitter, 's' pour sauvegarder les résultats actuels")
        
        frame_count = 0
        start_time = time.time()
        saved_count = 0
        
        while True:
            # Capturer une image
            ret, frame = cap.read()
            if not ret:
                print("Erreur lors de la capture d'image")
                break
            
            # Prétraiter l'image
            results = self.preprocess_image(frame)
            
            # Afficher les résultats
            if preview:
                # Afficher l'image originale avec les défauts
                cv2.imshow("Détection de défauts en temps réel", results["defect_visualization"])
                
                # Afficher d'autres vues si nécessaire
                # cv2.imshow("Traitement intermédiaire", results["edges"])
                
                # Calculer et afficher les FPS
                frame_count += 1
                elapsed_time = time.time() - start_time
                if elapsed_time >= 1:
                    fps = frame_count / elapsed_time
                    print(f"FPS: {fps:.2f}")
                    frame_count = 0
                    start_time = time.time()
            
            # Sauvegarder les résultats si demandé ou si des défauts sont détectés
            if (save_results and len(results["defect_regions"]) > 0) or (save_results and frame_count % 30 == 0):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.save_preprocessing_results(results, base_filename=f"realtime_{timestamp}")
                saved_count += 1
                print(f"Résultats sauvegardés ({saved_count})")
            
            # Gestion des touches
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.save_preprocessing_results(results, base_filename=f"manual_{timestamp}")
                print(f"Résultats sauvegardés manuellement")
        
        # Libérer les ressources
        if preview:
            cv2.destroyAllWindows()
        
        return True


def main():
    """
    Fonction principale pour tester le prétraitement d'images
    """
    print("=== PRÉTRAITEMENT D'IMAGES POUR LA DÉTECTION DE DÉFAUTS DE BOUTEILLES ===")
    print("Tâche 2: Prétraitement des images et extraction des caractéristiques")
    
    # Créer une instance du préprocesseur
    preprocessor = ImagePreprocessor()
    
    try:
        # Menu des options
        print("\nOptions disponibles:")
        print("1. Tester le prétraitement sur une image")
        print("2. Tester le prétraitement en temps réel (caméra)")
        print("3. Tester différentes méthodes de prétraitement")
        print("4. Charger et prétraiter une image existante")
        print("5. Quitter")
        
        choice = input("\nEntrez votre choix (1-5): ")
        
        if choice == '1':
            # Importer le module pour la caméra
            from camera_setup import CameraManager
            
            # Initialiser la caméra
            camera = CameraManager()
            if not camera.initialize_camera():
                print("Erreur d'initialisation de la caméra")
                return
            
            # Capturer une image
            print("Capture d'une image pour le prétraitement...")
            frame = camera.capture_single_frame()
            
            if frame is None:
                print("Erreur lors de la capture d'image")
                return
            
            # Prétraiter l'image
            print("Prétraitement de l'image...")
            results = preprocessor.preprocess_image(frame)
            
            # Sauvegarder les résultats
            saved_files = preprocessor.save_preprocessing_results(results)
            
            print(f"Résultats sauvegardés dans {preprocessor.output_dir}")
            
            # Visualiser les résultats
            preprocessor.visualize_preprocessing_steps(results)
            
            # Libérer les ressources
            camera.release()
            
        elif choice == '2':
            # Importer le module pour la caméra
            from camera_setup import CameraManager
            
            # Initialiser la caméra
            camera = CameraManager()
            if not camera.initialize_camera():
                print("Erreur d'initialisation de la caméra")
                return
            
            # Traiter le flux vidéo en temps réel
            preprocessor.process_real_time_stream(camera, preview=True, save_results=True)
            
            # Libérer les ressources
            camera.release()
            
        elif choice == '3':
            # Importer le module pour la caméra
            from camera_setup import CameraManager
            
            # Initialiser la caméra
            camera = CameraManager()
            if not camera.initialize_camera():
                print("Erreur d'initialisation de la caméra")
                return
            
            # Capturer une image
            print("Capture d'une image pour le test des méthodes...")
            frame = camera.capture_single_frame()
            
            if frame is None:
                print("Erreur lors de la capture d'image")
                return
            
            # Définir différentes combinaisons de paramètres
            parameter_sets = [
                {
                    "name": "Canny standard",
                    "blur_method": "gaussian",
                    "contrast_method": "clahe",
                    "edge_method": "canny",
                    "morph_operation": "close",
                },
                {
                    "name": "Sobel avec flou bilatéral",
                    "blur_method": "bilateral",
                    "contrast_method": "equalization",
                    "edge_method": "sobel",
                    "morph_operation": "close",
                },
                {
                    "name": "Laplacian avec égalisation",
                    "blur_method": "gaussian",
                    "contrast_method": "equalization",
                    "edge_method": "laplacian",
                    "morph_operation": "open",
                },
                {
                    "name": "Canny avec étirement",
                    "blur_method": "gaussian",
                    "contrast_method": "stretching",
                    "edge_method": "canny",
                    "morph_operation": "dilate",
                }
            ]
            
            # Tester chaque combinaison
            for params in parameter_sets:
                print(f"\nTest de la méthode: {params['name']}")
                
                # Extraire le nom et supprimer cette clé
                name = params.pop("name")
                
                # Prétraiter l'image
                results = preprocessor.preprocess_image(frame, params)
                
                # Sauvegarder les résultats
                saved_files = preprocessor.save_preprocessing_results(
                    results, 
                    base_filename=f"test_{name.replace(' ', '_').lower()}"
                )
                
                print(f"Résultats sauvegardés dans {preprocessor.output_dir}")
            
            # Libérer les ressources
            camera.release()
            
        elif choice == '4':
            # Demander le chemin de l'image
            image_path = input("Entrez le chemin de l'image à prétraiter: ")
            
            # Vérifier si le fichier existe
            if not os.path.exists(image_path):
                print(f"Erreur: Le fichier {image_path} n'existe pas")
                return
            
            # Charger l'image
            image = cv2.imread(image_path)
            
            if image is None:
                print("Erreur lors du chargement de l'image")
                return
            
            # Prétraiter l'image
            print("Prétraitement de l'image...")
            results = preprocessor.preprocess_image(image)
            
            # Sauvegarder les résultats
            base_filename = os.path.splitext(os.path.basename(image_path))[0]
            saved_files = preprocessor.save_preprocessing_results(results, base_filename=base_filename)
            
            print(f"Résultats sauvegardés dans {preprocessor.output_dir}")
            
            # Visualiser les résultats
            preprocessor.visualize_preprocessing_steps(results)
            
        elif choice == '5':
            print("Programme terminé.")
            
        else:
            print("Option non valide.")
            
    except Exception as e:
        print(f"Erreur: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
    